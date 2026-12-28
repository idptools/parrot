"""Train a conditioned blend on all rows using only explicit CLI settings."""

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from parrot import conditioned_blending as blending
from parrot import conditioned_kernels as kernels
from parrot import plm
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.checkpoint import save_network
from parrot.encode_sequence import get_encoder
from parrot.scripts import arguments, common, network_info, training_artifacts, training_parser
from parrot.scripts.nested_cv import write_json, write_table
from parrot.tasks import Task
from parrot.training_control import TrainingOptions
from parrot.training_precision import resolve_amp


def validate_options(args: argparse.Namespace) -> None:
    """All-data training needs fixed choices and cannot use validation-driven decisions."""
    if (args.blend_weights is None or len(args.blend_weights) != 2
            or any(not np.isfinite(weight) or not 0 <= weight <= 1 for weight in args.blend_weights)):
        raise ValueError('--fit-all requires --blend-weights FIRST SECOND, each finite and in [0,1] '
                         '(the neural contribution to each prediction)')
    if args.stop != 'iter' or args.lr_schedule != 'fixed' or args.lr_warmup_epochs:
        raise ValueError('--fit-all uses a fixed epoch count and learning rate; use --stop iter '
                         'and --lr-schedule fixed without warmup')
    if args.recover_nonfinite or any((args.checkpoint, args.resume, args.checkpoint_every)):
        raise ValueError('--fit-all does not support checkpoint/resume or nonfinite recovery')
    if args.set_fractions is not None or args.save_splits or args.include_figs:
        raise ValueError('--fit-all uses all rows and does not use split fractions, saved splits or test figures')
    arguments.check_positive(args.epochs, 'Number of epochs')
    arguments.check_positive(args.batch, 'Batch size')


def run(args: argparse.Namespace, program: str, options: dict[str, Any]) -> None:
    """Fit one neural model and two kernels, with all choices supplied directly.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments of ``parrot-train --fit-all``.
    program : str
        Name of the command, for the info file.
    options : dict[str, Any]
        The training options made from the arguments.
    """
    validate_options(args)
    data_file = arguments.check_file_exists(args.input_file, 'Input file')
    common.check_network_name(args.output_network)
    model_path = Path(common.network_path(args.output_network)).absolute()
    if not model_path.parent.is_dir():
        raise ValueError('The output network directory must already exist')
    prefix = str(model_path.with_suffix(''))
    info_path = Path(prefix + '_info.txt')
    record_path = Path(prefix + '_fit.json')
    history_path = Path(prefix + '_training_history.tsv')
    if any(path.exists() for path in (model_path, info_path, record_path, history_path)):
        raise ValueError('Training output already exists; choose a new --output-network')

    task = Task('sequence', 1, regression_loss=args.regression_loss or 'auto',
                huber_delta=args.huber_delta if args.huber_delta is not None else 1., target_names=args.target_names)
    neural_values, kernel_options = blending.split_parameters(training_parser.hyperparameters_from_args(args))
    # Full-data fitting uses the supplied kernel settings exactly; no grid is evaluated.
    kernel_options['kernel_search'] = False
    choices = [dict(alpha=kernel_options['kernel_alpha'], gamma=kernel_options['kernel_gamma'], neural_weight=weight)
               for weight in args.blend_weights]
    recipe = blending.BlendedRecipe(values=dict(neural_values, learning_rate=args.learning_rate),
        epochs=args.epochs, learning_rates=[args.learning_rate]*args.epochs, inner_best_epochs=[],
        kernel_choices=choices, kernel_options=kernel_options, calibration_folds=[])
    encoder = get_encoder(args.encode, standardize=args.standardize_encoding, nardini_scrambles=args.nardini_scrambles,
                          mean_subtracted=args.embed_mean_subtraction, embedding_layer=args.embedding_layer)
    common.check_embedding_cache_applies(encoder, args.embedding_cache)
    common.check_embedding_context_arguments(args, encoder)
    data = pid.parse_file(data_file, task, exclude_seq_id=args.exclude_seq_id,
                          ignore_warnings=args.ignore_warnings or args.silent)
    if not data:
        raise ValueError('--fit-all needs a nonempty dataset')
    samples = np.arange(len(data))
    kernels.check_targets(blending.targets(data, samples), kernel_options['kernel_link'])
    encoder.check_sequences([row[1] for row in data])
    build_network(args.architecture, len(encoder), task, {**neural_values, **kernel_options})
    device = common.select_device(args)
    amp_dtype = resolve_amp(args.amp, device)
    seed = int(args.seed if args.seed is not None else np.random.default_rng().integers(2**31))
    if not args.silent:
        print(f'Training one {args.architecture} model on all {len(data)} rows for {args.epochs} epochs.')
        print(f'Fixed neural blend weights: {args.blend_weights}; seed: {seed}.')
    try:
        sequences = [row[1] for row in data]
        common.place_in_context(args, encoder, [row[0] for row in data], sequences)
        common.prepare_encoding(encoder, sequences, args.embedding_cache,
                                str(model_path.parent / plm.TRAIN_CACHE_DIRECTORY), device, 'parrot-train', args.silent)
        model, history = blending.fit_locked(data, samples, encoder, task, recipe, device,
                                              args.batch, args.batching, options, seed)
        metadata = dict(role='all_data_fit_no_independent_test_score', training_rows=len(data), seed=seed,
                        input_file=data_file, input_sha256=training_artifacts.file_checksum(data_file),
                        settings_source='explicit_cli_arguments')
        save_network(str(model_path), model, encoder, metadata=metadata)
        write_table(history_path, history)
        write_json(record_path, dict(metadata, encoding=encoder.to_config(), task=task.to_config(),
            recipe=asdict(recipe), batch=args.batch, batching=args.batching,
            training_options=asdict(options.get('training_options', TrainingOptions())),
            gradient_options={key: value for key, value in options.items() if key != 'training_options'}))
        provenance = '\n'.join(network_info.plain_provenance_lines(program, device, encoder,
                                                                   args.amp, amp_dtype))
        info_path.write_text(f'PARROT {args.architecture}\n\n{provenance}\n\n'
                             f'Final model: {model_path}\nTraining rows: {len(data)} (all input measurements)\n'
                             f'Epochs: {args.epochs}\nLearning rate: {args.learning_rate}\nSeed: {seed}\n'
                             f'Fixed neural blend weights: {args.blend_weights}\nSettings: {record_path}\n'
                             'One all-data fit with explicit settings; no independent test score.\n', encoding='utf-8')
        if not args.silent:
            print(f'Saved final model: {model_path}')
    finally:
        if isinstance(encoder, plm.PLMEncoder):
            encoder.use_cache(None)
            encoder.release_model()
