"""Architecture-specific staged fitting for ordinary train/optimize invocations."""
import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from parrot import conditioned_blending as blending
from parrot import conditioned_kernels as kernels
from parrot import figures, prediction, reporting, train_network
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.architectures.conditioned_mlp import ConditionedMLP
from parrot.checkpoint import save_network
from parrot.reproducibility import set_random_seed
from parrot.scripts import common, training_parser
from parrot.scripts.nested_cv import write_json, write_table


def run(args: argparse.Namespace, program: str, options: dict[str, Any], n_trials: int | None = None) -> None:
    if args.checkpoint is not None or args.resume is not None or args.checkpoint_every is not None or args.training_log:
        raise ValueError('conditioned_mlp_blend staged fitting currently does not support epoch checkpoint/resume '
                         'or --training-log; neural and kernel fit records are saved separately')
    searching = n_trials is not None
    if searching and args.recover_nonfinite:
        raise ValueError('conditioned_mlp_blend optimization: locked refits do not support --recover-nonfinite')
    validated_values = training_parser.hyperparameters_from_args(args)
    folds_count = getattr(args, 'cv_folds', None) if searching else None
    run = common.prepare_training_run(args, program, n_folds=folds_count)
    seed = int(args.seed if args.seed is not None else np.random.default_rng().integers(2**31))
    data = pid.parse_file(run.data_file, run.task, exclude_seq_id=args.exclude_seq_id, ignore_warnings=True)
    assert run.split_state is not None
    train, validation, _ = (np.asarray(indices, dtype=int) for indices in run.split_state['sets'])
    prefix = run.output_prefix
    selection_file = Path(prefix + '_blend_selection.json')
    train_losses: list[float] = []
    val_losses: list[float] = []
    if searching:
        folds = ([(np.asarray(a, dtype=int), np.asarray(b, dtype=int)) for a, b in run.split_state['folds']]
                 if folds_count is not None else [(train, validation)])
        assert n_trials is not None
        recipe, records = blending.select_recipe(data, folds, run.encoder, run.task,
            training_parser.given_hyperparameters(args), run.device, n_trials, args.epochs, args.min_epochs,
            args.reduction_factor, args.batch, args.batching, options, seed,
            prefix + '_hyperparameter_trials.tsv', args.silent)
        # Selection is complete; use the entire development pool for a locked refit.
        fitted_rows = np.union1d(train, validation)
        model, history = blending.fit_locked(data, fitted_rows, run.encoder, run.task, recipe, run.device,
                                             args.batch, args.batching, options, seed + 1)
        write_json(selection_file, asdict(recipe))
        write_table(Path(prefix + '_inner_training_history.tsv'), records)
        write_table(Path(prefix + '_refit_training_history.tsv'), history)
    else:
        neural_values, kernel_options = blending.split_parameters(validated_values)
        kernels.check_targets(blending.targets(data, np.union1d(train, validation)), kernel_options['kernel_link'])
        set_random_seed(seed)
        neural = build_network('conditioned_mlp', len(run.encoder), run.task, neural_values).to(run.device)
        assert isinstance(neural, ConditionedMLP)
        train_losses, val_losses = train_network.train(neural, run.loader(run.train_set, shuffle=True),
            run.loader(run.val_set), run.task, run.device, args.learning_rate, args.epochs,
            stop_condition=args.stop, verbose=args.verbose, silent=args.silent, **options)
        x_train = blending.pooled_features(data, train, run.encoder, run.task, args.batch)
        x_validation = blending.pooled_features(data, validation, run.encoder, run.task, args.batch)
        neural_held = prediction.predict_labeled(neural, run.val_set, run.task, run.device, args.batch)
        candidates = kernels.candidate_grid(kernel_options['kernel_alpha'], kernel_options['kernel_gamma'],
                                            kernel_options['kernel_search'])
        kernel_held = kernels.fold_predictions(x_train, blending.targets(data, train), x_validation, candidates,
                                               kernel_options['kernel_link'])
        choices = kernels.select_weights(blending.targets(data, validation), np.asarray(neural_held.outputs),
                                          kernel_held, candidates)
        model = blending.assemble(neural, x_train, blending.targets(data, train), choices, kernel_options)
        fitted_rows = train
        write_json(selection_file, dict(neural_values=neural_values, kernel_options=kernel_options,
            kernel_choices=choices, training_rows=train, calibration_rows=validation,
            role='validation selection; test rows excluded'))
        if args.include_figs:
            figures.plot_training_loss(train_losses, val_losses, prefix + '_neural_train_val_loss.png')
    save_network(run.network_file, model, run.encoder,
                 metadata=dict(role='held_out_test_evaluation', training_rows=len(fitted_rows),
                               selection_file=str(selection_file)))
    labeled = prediction.predict_labeled(model, run.test_set, run.task, run.device, args.batch)
    metrics, files = reporting.report_test_results(labeled, run.task, prefix, include_figs=args.include_figs,
                                                   write_stats=not args.no_stats)
    info = Path(prefix + '_info.txt')
    info.write_text(f'PARROT {model.name}\n\n'
                    'Fitting: neural training, separate kernel ridge, held-out blend selection\n'
                    f'Input file: {run.data_file}\nTraining rows: {len(fitted_rows)}\n'
                    f'Test rows: {len(run.test_set)} (excluded from all fitting and selection)\n'
                    f'Targets: {run.task.target_names}\nSeed: {seed}\n'
                    f'Kernel link: {model.kernel_state["link"]}\n'
                    f'Kernel choices / neural weights: {model.kernel_state["choices"]}\n'
                    f'Selection: {selection_file}\nTest joint normalized MSE: {labeled.loss}\n'
                    'The neural loss is unchanged. Kernels and convex blend weights are fitted in separate stages.\n',
                    encoding='utf-8')
    if not args.silent:
        common.print_test_results(labeled.loss, metrics)
        common.print_written_files(run.network_file, [str(info), str(selection_file), *files])
