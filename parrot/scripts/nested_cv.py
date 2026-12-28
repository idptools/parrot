"""Opt-in repeated nested group CV for parrot-optimize, with a separate all-data refit."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from parrot import nested_cv as cv
from parrot import nardini, plm, prediction, reporting
from parrot import process_input_data as pid
from parrot.checkpoint import save_network
from parrot.encode_sequence import get_encoder
from parrot.metrics import performance_metrics
from parrot.reproducibility import set_random_seed
from parrot.scripts import arguments, common, network_info, training_artifacts, training_parser
from parrot.scripts.data_split import similarity_search
from parrot.tasks import Task
from parrot.tools import jaccard_groups, splitting
from parrot.training_control import TrainingOptions
from parrot.training_precision import resolve_amp


def json_value(value: Any) -> Any:
    """Portable strict JSON: undefined statistics are null, never nonstandard NaN/Infinity."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    """Write a value as strict JSON.

    Parameters
    ----------
    path : Path
        The file to write.
    value : Any
        What to write, converted by `json_value`.
    """
    path.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as a tab-separated table with a header line; without rows, write no file.

    Parameters
    ----------
    path : Path
        The file to write.
    rows : list[dict[str, Any]]
        The rows, by column name. A column that a row lacks is left empty.
    """
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def make_groups(data: list[pid.Sample], method: str, group_file: str | None, *, jaccard_k: int = 3,
                jaccard_threshold: float = .3) -> tuple[np.ndarray, str]:
    """Merge supplied groups, exact duplicates, and all detected similarity links transitively."""
    if method not in ('groups', 'random', 'kmer', 'mmseqs', 'jaccard') or Path(method).is_file():
        raise ValueError('Nested CV --split must be groups, random, kmer, mmseqs or jaccard; partition split-files '
                         'are not used because this mode evaluates and refits all input rows')
    if method == 'groups' and group_file is None:
        raise ValueError('--split groups requires --group-file (one label per input data row)')
    labels = [f'row:{index}' for index in range(len(data))]
    if group_file is not None:
        records = pid.read_tsv_raw(arguments.check_file_exists(group_file, 'Group file'))
        if len(records) != len(data) or any(len(record) != 1 for record in records):
            raise ValueError('The group file must contain exactly one nonempty group label per input data row '
                             '(excluding blank/comment lines)')
        labels = ['group:' + record[0] for record in records]
    components = None
    if method == 'jaccard':
        components = jaccard_groups.component_labels([row[1] for row in data], jaccard_k, jaccard_threshold)
        if group_file is None:
            labels = [f'jaccard:{root}' for root in components]
    items = [splitting.SplitItem(index, row[1], labels[index]) for index, row in enumerate(data)]
    splitting.merge_groups(items, splitting.identical_sequence_links(items))
    description = 'supplied groups plus exact duplicates' if group_file else 'exact duplicate sequences'
    if components is not None:
        splitting.merge_groups(items, [(items[index].group, items[int(root)].group)
                                        for index, root in enumerate(components)])
        description += (f'; connected components of binary {jaccard_k}-mer Jaccard >= {jaccard_threshold:g} '
                        '(distinct overlapping k-mers; no low-complexity masking)')
    if method in ('kmer', 'mmseqs'):
        search = similarity_search(method)
        matches = search([row[1] for row in data])
        splitting.merge_groups(items, [(items[match.query].group, items[match.target].group)
                                        for match in matches if match.linked])
        description += '; connected components of all detected links: ' + search.describe()
    return np.asarray([item.group for item in items]), description


def validate_options(args: argparse.Namespace, options: dict[str, Any]) -> None:
    """Refuse options that nested cross-validation cannot use, before any work is done.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments of ``parrot-optimize``.
    options : dict[str, Any]
        The training options made from them.

    Raises
    ------
    ValueError
        If an option does not apply to nested cross-validation.
    """
    if args.nested_cv < 2:
        raise ValueError('--nested-cv requires at least 2 outer folds')
    if args.cv_repeats < 1:
        raise ValueError('--cv-repeats must be at least 1')
    if args.datatype == 'matrix' or args.uncertainties:
        raise ValueError('Nested CV currently supports sequence/residue regression and classification '
                         'without --uncertainties; conditioned_mlp paired regression is supported')
    if args.resume is not None or args.checkpoint is not None or args.training_log or args.checkpoint_every is not None:
        raise ValueError('Nested CV writes separate fold artifacts; epoch checkpoint/resume and --training-log '
                         'are currently unsupported in this mode')
    if args.set_fractions is not None or args.save_splits:
        raise ValueError('Nested CV uses all rows and saves its own complete fold plan; '
                         '--set-fractions and --save-splits do not apply')
    if options.get('training_options', TrainingOptions()).recover_nonfinite:
        raise ValueError('Nested CV locked refits do not support --recover-nonfinite; clipping and finite checks work')


def setup(args: argparse.Namespace) -> tuple[list[pid.Sample], Task, Any, torch.device, Path, Path,
                                             torch.dtype | None]:
    """Prepare fixed encodings once. All learned preprocessing is fitted later within each training partition."""
    data_file = arguments.check_file_exists(args.input_file, 'Input file')
    common.check_network_name(args.output_network)
    model_path = Path(common.network_path(args.output_network)).absolute()
    if not model_path.parent.is_dir():
        raise ValueError('The output network directory must already exist')
    out = model_path.with_suffix('')
    out = out.parent / (out.name + '_nested_cv')
    if out.exists() or model_path.exists() or model_path.with_name(model_path.stem + '_info.txt').exists():
        raise ValueError('Nested CV output already exists; choose a new --output-network')
    task = Task(args.datatype, common.number_of_classes(args), uncertainties=args.uncertainties,
                regression_loss=args.regression_loss or 'auto',
                huber_delta=args.huber_delta if args.huber_delta is not None else 1.,
                target_names=getattr(args, 'target_names', None))
    encoder = get_encoder(args.encode, standardize=args.standardize_encoding, nardini_scrambles=args.nardini_scrambles,
                          mean_subtracted=args.embed_mean_subtraction, embedding_layer=args.embedding_layer)
    common.check_embedding_cache_applies(encoder, args.embedding_cache)
    common.check_embedding_context_arguments(args, encoder)
    common.check_mean_subtraction_applies(args, encoder)
    common.check_probabilistic_classification(args.probabilistic_classification, task)
    nardini.check_task(encoder, task)
    arguments.check_positive(args.epochs, 'Number of epochs')
    arguments.check_positive(args.batch, 'Batch size')
    data = pid.parse_file(data_file, task, exclude_seq_id=args.exclude_seq_id,
                          ignore_warnings=args.ignore_warnings or args.silent)
    if not data:
        raise ValueError('Nested CV needs a nonempty dataset')
    encoder.check_sequences([row[1] for row in data])
    device = common.select_device(args)
    amp_dtype = resolve_amp(args.amp, device)
    # Validate architecture/task compatibility before allocating PLM encodings.
    from parrot.architectures import build_network
    build_network(args.architecture, len(encoder), task, training_parser.hyperparameters_from_args(args))
    return data, task, encoder, device, model_path, out, amp_dtype


def run_nested_cv(args: argparse.Namespace, program: str, n_trials: int, options: dict[str, Any]) -> None:
    """Run ``parrot-optimize --nested-cv``, from reading the data to the final network.

    Each outer fold is searched, trained and tested on its own; a last search and
    fit then use every row. Results are written to ``<network>_nested_cv/``, whose
    manifest says whether the run completed.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments of ``parrot-optimize``.
    program : str
        The name of the command that was run, recorded in the info file.
    n_trials : int
        Hyperparameter configurations tried by each search.
    options : dict[str, Any]
        The training options made from the arguments.
    """
    validate_options(args, options)
    seed = int(args.seed if args.seed is not None else np.random.default_rng().integers(2**31))
    set_random_seed(seed)
    data, task, encoder, device, model_path, out, amp_dtype = setup(args)
    groups, grouping = make_groups(data, args.split, args.group_file,
        jaccard_k=args.jaccard_k if args.jaccard_k is not None else 3,
        jaccard_threshold=args.jaccard_threshold if args.jaccard_threshold is not None else .3)
    inner_count = args.cv_folds or 3
    plan, final_inner, final_seed = cv.nested_plan(groups, args.nested_cv, inner_count, args.cv_repeats, seed)
    fixed = training_parser.given_hyperparameters(args)
    out.mkdir()
    manifest = dict(artifact_type='parrot_repeated_nested_group_cv_v1', status='running', seed=seed,
                    architecture=args.architecture, task=task.to_config(), rows=len(data),
                    unique_sequences=len({row[1] for row in data}), independent_groups=len(set(groups)),
                    grouping=grouping, outer_folds=args.nested_cv, inner_folds=inner_count, repeats=args.cv_repeats,
                    input_file=str(Path(args.input_file).absolute()),
                    input_sha256=training_artifacts.file_checksum(args.input_file),
                    group_file_sha256=(training_artifacts.file_checksum(args.group_file)
                                       if args.group_file else None),
                    command_args=training_artifacts.normalized_arguments(args),
                    training_options=asdict(options.get('training_options', TrainingOptions())),
                    encoding=encoder.to_config(), environment=dict(torch=str(torch.__version__), numpy=np.__version__),
                    accuracy_role='outer-fold predictions only; every scored group excluded from model fitting '
                                  'and all inner hyperparameter/epoch/LR selection',
                    final_model_role='all-data refit; no independent accuracy score for this artifact',
                    fold_plan=[asdict(fold) for fold in plan],
                    final_inner_folds=final_inner, final_selection_seed=final_seed)
    write_json(out / 'manifest.json', manifest)
    write_table(out / 'groups.tsv', [dict(data_row=i + 1, ID=row[0], group=str(groups[i]))
                                    for i, row in enumerate(data)])
    if not args.silent:
        print(f'Repeated nested group CV: {len(data)} rows, {len(set(groups))} groups; '
              f'{args.cv_repeats} repeats x {args.nested_cv} outer folds x {inner_count} inner folds.')
        print('Outer held-out predictions estimate accuracy. A separate model will be fitted on all input rows.')
    try:
        sequences = [row[1] for row in data]
        context = common.place_in_context(args, encoder, [row[0] for row in data], sequences)
        if context is not None:
            common.write_context_table(context, str(out / 'encoding'), args.silent)
        common.prepare_encoding(encoder, sequences, args.embedding_cache,
                                str(model_path.parent / plm.TRAIN_CACHE_DIRECTORY), device, 'parrot-optimize',
                                args.silent)
        selection_kwargs = dict(data=data, encoder=encoder, task=task, architecture=args.architecture, fixed=fixed,
                                device=device, n_trials=n_trials, max_epochs=args.epochs, min_epochs=args.min_epochs,
                                reduction_factor=args.reduction_factor, batch_size=args.batch, batching=args.batching,
                                options=options, silent=args.silent)
        fit_kwargs = dict(data=data, encoder=encoder, task=task, architecture=args.architecture, device=device,
                          batch_size=args.batch, batching=args.batching, options=options)
        all_predictions: list[dict[str, Any]] = []
        fold_metrics: list[dict[str, Any]] = []
        repeat_metrics: list[dict[str, Any]] = []
        for repeat in range(1, args.cv_repeats + 1):
            outputs: list[np.ndarray] = [np.empty(0)] * len(data)
            covered = np.zeros(len(data), dtype=int)
            for fold in (item for item in plan if item.repeat == repeat):
                folder = out / f'repeat_{repeat}' / f'fold_{fold.fold}'
                folder.mkdir(parents=True)
                if not args.silent:
                    print(f'Repeat {repeat}, outer fold {fold.fold}: tuning on {len(fold.train)} rows; '
                          f'holding out {len(fold.test)} rows.')
                recipe, records = cv.select_recipe(folds=fold.inner, seed=fold.seed,
                                                    trials_path=str(folder / 'search_trials.tsv'), **selection_kwargs)
                write_json(folder / 'selection.json', dict(asdict(recipe), train_indices=fold.train,
                                                            test_indices=fold.test, selection_seed=fold.seed))
                write_table(folder / 'inner_training_history.tsv', records)
                model, history = cv.fit_locked(samples=fold.train, recipe=recipe, seed=fold.seed + 1, **fit_kwargs)
                save_network(str(folder / 'model.pt'), model, encoder,
                             metadata=dict(role='outer_fold_evaluation', repeat=repeat, fold=fold.fold,
                                           training_rows=len(fold.train), held_out_rows=len(fold.test)))
                write_table(folder / 'refit_training_history.tsv', history)
                held = pid.SequenceDataset(data, subset=fold.test, encoder=encoder)
                labeled = prediction.predict_labeled(model, held, task, device, batch_size=args.batch,
                                                      equal_protein_weighting=args.equal_protein_weighting)
                converted = [prediction.output_to_prediction(output, task, args.probabilistic_classification)
                             for output in labeled.outputs]
                scores = performance_metrics(labeled.true_values, converted, task, args.probabilistic_classification)
                fold_metrics.append(dict(repeat=repeat, fold=fold.fold, training_rows=len(fold.train),
                                         held_out_rows=len(fold.test), **scores))
                for index, raw, predicted in zip(fold.test, labeled.outputs, converted, strict=True):
                    outputs[index] = raw
                    covered[index] += 1
                    all_predictions.append(dict(repeat=repeat, fold=fold.fold, data_row=int(index) + 1,
                                                ID=data[index][0], sequence=data[index][1], group=str(groups[index]),
                                                true_values=json.dumps(json_value(data[index][2])),
                                                predicted_values=json.dumps(json_value(predicted))))
                write_table(out / 'oof_predictions.tsv', all_predictions)
                write_table(out / 'fold_metrics.tsv', fold_metrics)
                del model
            if not np.all(covered == 1):
                raise RuntimeError('Every input row must receive exactly one outer-fold prediction per repeat')
            labeled = prediction.LabeledPredictions([row[0] for row in data], sequences,
                                                     [np.asarray(row[2]) for row in data], outputs, float('nan'))
            metrics, _ = reporting.report_test_results(labeled, task, str(out / f'repeat_{repeat}' / 'oof'),
                                                        probabilistic=args.probabilistic_classification,
                                                        include_figs=args.include_figs, write_stats=not args.no_stats)
            repeat_metrics.append(dict(repeat=repeat, **metrics))
            write_table(out / 'repeat_metrics.tsv', repeat_metrics)
        summary = {}
        for metric in repeat_metrics[0]:
            if metric == 'repeat':
                continue
            values = np.asarray([row[metric] for row in repeat_metrics], dtype=float)
            known = values[np.isfinite(values)]
            summary[metric] = dict(mean=float(known.mean()) if len(known) else None,
                                   repeat_sd=float(known.std(ddof=1)) if len(known) > 1 else None,
                                   defined_repeats=len(known), per_repeat=values)
        write_json(out / 'accuracy_summary.json', dict(role='outer_fold_accuracy_estimate', metrics=summary,
                   aggregation='metrics computed on all out-of-fold rows within each repeat, then averaged over '
                               'repeats; repeat SD is descriptive, not an independent-sample confidence interval'))
        # Accuracy is written and locked before a fresh selection on all labels for production refitting.
        folder = out / 'final_refit'
        folder.mkdir()
        if not args.silent:
            print('Outer accuracy estimates saved. Selecting a final recipe by inner group CV on all rows.')
        recipe, records = cv.select_recipe(folds=final_inner, seed=final_seed,
                                            trials_path=str(folder / 'search_trials.tsv'), **selection_kwargs)
        write_json(folder / 'selection.json', dict(asdict(recipe), role='all_data_selection',
                                                   train_indices=np.arange(len(data)), seed=final_seed))
        write_table(folder / 'inner_training_history.tsv', records)
        model, history = cv.fit_locked(samples=np.arange(len(data)), recipe=recipe, seed=final_seed + 1, **fit_kwargs)
        write_table(folder / 'training_history.tsv', history)
        metadata = dict(role='all_data_refit_no_independent_test_score', training_rows=len(data),
                        accuracy_source=str(out / 'accuracy_summary.json'),
                        accuracy_source_sha256=training_artifacts.file_checksum(str(out / 'accuracy_summary.json')),
                        manifest=str(out / 'manifest.json'))
        save_network(str(model_path), model, encoder, metadata=metadata)
        info = model_path.with_name(model_path.stem + '_info.txt')
        provenance = '\n'.join(network_info.plain_provenance_lines(program, device, encoder,
                                                                   args.amp, amp_dtype))
        info.write_text(f'PARROT repeated nested group cross-validation\n\n{provenance}\n\n'
                        f'Final model: {model_path}\nTraining rows: {len(data)} (all input measurements)\n'
                        'Role: full-data refit; no independent test score for these fitted weights.\n'
                        f'Accuracy estimates: {out / "accuracy_summary.json"}\n'
                        'Accuracy comes only from outer-fold models: held-out groups were excluded from '
                        'training, hyperparameter selection, preprocessing and epoch/LR selection.\n'
                        f'Grouping: {grouping}\nSeed: {seed}\n'
                        f'Final recipe: {folder / "selection.json"}\n'
                        f'Manifest and complete fold plan: {out / "manifest.json"}\n', encoding='utf-8')
        manifest.update(status='complete', final_model=str(model_path),
                        final_model_sha256=training_artifacts.file_checksum(str(model_path)))
        write_json(out / 'manifest.json', manifest)
        if not args.silent:
            print(f'Final model: {model_path} (all {len(data)} rows; no independent score for these weights).')
            print(f'Outer-fold accuracy and predictions: {out}')
            for name, result in summary.items():
                print(f'  {name}: mean {result["mean"]}; repeat SD {result["repeat_sd"]}')
    except BaseException as error:  # including Ctrl-C, which would otherwise leave the study marked as running
        manifest.update(status='failed', failure=f'{type(error).__name__}: {error}')
        write_json(out / 'manifest.json', manifest)
        raise
