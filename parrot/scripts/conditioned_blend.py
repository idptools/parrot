"""Architecture-specific staged fitting for ordinary train/optimize invocations."""
import argparse
import time
from collections.abc import Sequence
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
from parrot.architectures.conditioned_mlp_blend import ConditionedMLPBlend
from parrot.checkpoint import save_network
from parrot.reproducibility import set_random_seed
from parrot.scripts import common, network_info, training_parser
from parrot.scripts.nested_cv import write_json, write_table
from parrot.training_control import TrainingControlState


def kernel_section(run: common.TrainingRun, model: ConditionedMLPBlend, seed: int,
                   selection_file: Path) -> network_info.Section:
    """How the kernel models were fitted and blended with the neural network, for the info file

    Parameters
    ----------
    run : TrainingRun
    model : ConditionedMLPBlend
        The fitted model
    seed : int
        The seed of the neural fit (drawn at random if --seed was not given)
    selection_file : Path
        Where the selected settings were written

    Returns
    -------
    network_info.Section
    """
    assert run.task.target_names is not None
    entries = [('fitting', 'neural training, separate kernel ridge regressions, then blend weights chosen on held-out '
                           'predictions (the neural loss does not include the kernels)'),
               ('kernel link', str(model.kernel_state['link']))]
    entries += [(f'{name} blend', f"{choice['neural_weight']:g} x neural + {1 - choice['neural_weight']:g} x kernel "
                                  f"(alpha {choice['alpha']:g}, gamma {choice['gamma']:g})")
                for name, choice in zip(run.task.target_names, model.kernel_state['choices'])]
    entries += [('fitting seed', str(seed)), ('selection', str(selection_file))]
    return network_info.Section('Kernel blend', entries)


def locked_training_section(run: common.TrainingRun, recipe: blending.BlendedRecipe, options: dict[str, Any],
                            fitted_rows: int) -> network_info.Section:
    """How parrot-optimize refitted the neural network with the recipe it selected, for the info file

    Parameters
    ----------
    run : TrainingRun
    recipe : BlendedRecipe
        The selected settings, number of epochs and learning rates
    options : dict
        The training options (see training_parser.training_options_from_args)
    fitted_rows : int
        Sequences the network was refitted to

    Returns
    -------
    network_info.Section
    """
    rates = recipe.learning_rates
    optimizer = network_info.describe_optimizer(rates[0], constant=len(set(rates)) == 1,
                                                name=options.get('optimizer', 'adam'),
                                                weight_decay=options.get('weight_decay', 0.0))
    return network_info.Section('Training', [
        ('loss', network_info.describe_loss(run.task)),
        ('optimizer', optimizer),
        ('batch size', f'{run.batch_size} sequences'),
        ('refitted to', f'the {fitted_rows:,} training and validation sequences, after the search'),
        ('epochs trained', f'{recipe.epochs}, chosen by the search (no validation set is held out of the refit)')])


def write_info(run: common.TrainingRun, model: ConditionedMLPBlend, amp: str,
               fitting: Sequence[network_info.Section], val_losses: Sequence[float], test_loss: float,
               metrics: dict[str, float], fitting_seconds: float, written: Sequence[str]) -> str:
    """Write <network>_info.txt, with the sections every info file has (see network_info.info_sections)

    Parameters
    ----------
    run : TrainingRun
    model : ConditionedMLPBlend
        The fitted model
    amp : str
        The AMP policy of the neural training ('off' for none)
    fitting : list of network_info.Section
        How the model was fitted
    val_losses : list of float
        Validation loss of the neural network after each epoch (none for a refit after a search)
    test_loss : float
    metrics : dict
        Test-set performance metrics
    fitting_seconds : float
        How long the fitting, and any search, took
    written : list of str
        The other files written

    Returns
    -------
    str
        The file written
    """
    results = network_info.results_section([], test_loss, metrics)
    best = network_info.best_epoch(val_losses)
    if best is not None:
        results.entries.insert(0, ('validation loss of the neural part', f'{val_losses[best]:.4f}'))
    timing = network_info.Section('Timing', [('fitting time', f'{network_info.format_duration(fitting_seconds)} (every '
                                                              'stage, and any search)')])
    files = network_info.Section('Files', [('network', run.network_file),
                                           *[('also written', path) for path in written]])
    sections = [network_info.provenance_section(run, model, amp), network_info.data_section(run),
                network_info.encoding_section(run.encoder), network_info.architecture_section(model),
                *fitting, results, timing, files]
    info_file = run.output_prefix + '_info.txt'
    network_info.write_network_info(info_file, run.network_file, sections)
    return info_file


def run(args: argparse.Namespace, program: str, options: dict[str, Any], n_trials: int | None = None) -> None:
    """Fit ``conditioned_mlp_blend`` for ``parrot-train`` or ``parrot-optimize``, and write its files.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments of the command.
    program : str
        Name of the command, for messages and the info file.
    options : dict[str, Any]
        The training options made from the arguments.
    n_trials : int or None
        Hyperparameter configurations to try; None to train with those given
        (``parrot-train``).
    """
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
    control_state = TrainingControlState()
    written = [str(selection_file)]
    started = time.perf_counter()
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
        written += [prefix + suffix for suffix in ('_hyperparameter_trials.tsv', '_inner_training_history.tsv',
                                                   '_refit_training_history.tsv')]
        fitting = [locked_training_section(run, recipe, options, len(fitted_rows)),
                   network_info.Section('Hyperparameter search', [
                       ('trials', str(n_trials)),
                       ('scored on', f'{len(folds)} inner cross-validation folds of the training and validation sets'
                        if folds_count is not None else 'the validation set')])]
    else:
        neural_values, kernel_options = blending.split_parameters(validated_values)
        kernels.check_targets(blending.targets(data, np.union1d(train, validation)), kernel_options['kernel_link'])
        set_random_seed(seed)
        neural = build_network('conditioned_mlp', len(run.encoder), run.task, neural_values).to(run.device)
        assert isinstance(neural, ConditionedMLP)
        train_losses, val_losses = train_network.train(neural, run.loader(run.train_set, shuffle=True),
            run.loader(run.val_set), run.task, run.device, args.learning_rate, args.epochs,
            stop_condition=args.stop, verbose=args.verbose, silent=args.silent, control_state=control_state,
            **options)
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
        training = dict(learning_rate=args.learning_rate, epochs=args.epochs, stop=args.stop,
                        **training_parser.active_training_settings(options), **control_state.report())
        fitting = [network_info.training_section(neural, run, training, train_losses, val_losses)]
        written += common.write_training_records(prefix, training)
        if args.include_figs:
            written.append(prefix + '_neural_train_val_loss.png')
            figures.plot_training_loss(train_losses, val_losses, written[-1])
    fitting_seconds = time.perf_counter() - started
    fitting.append(kernel_section(run, model, seed, selection_file))
    written += [path for path in (run.saved_split_file, run.context_table) if path is not None]
    save_network(run.network_file, model, run.encoder,
                 metadata=dict(role='held_out_test_evaluation', training_rows=len(fitted_rows),
                               selection_file=str(selection_file)))
    labeled = prediction.predict_labeled(model, run.test_set, run.task, run.device, args.batch)
    metrics, files = reporting.report_test_results(labeled, run.task, prefix, include_figs=args.include_figs,
                                                   write_stats=not args.no_stats)
    written += files
    written.insert(0, write_info(run, model, options.get('amp', 'off'), fitting, val_losses, labeled.loss, metrics,
                                 fitting_seconds, written))
    if not args.silent:
        common.print_test_results(labeled.loss, metrics)
        common.print_written_files(run.network_file, written)
