"""Replay a selected conditioned-blend production recipe through parrot-train."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
from typing import Any

import numpy as np

from parrot import conditioned_blending as blending
from parrot import conditioned_kernels as kernels
from parrot import nested_cv as cv
from parrot import plm
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.checkpoint import save_network
from parrot.encode_sequence import encoder_from_config
from parrot.scripts import arguments, common, network_info, training_artifacts, training_parser
from parrot.scripts.nested_cv import write_json, write_table
from parrot.tasks import Task
from parrot.training_precision import resolve_amp


# The options that can be given with --refit-from. Every other setting comes from the saved recipe.
REFIT_OPTIONS = {'input_file', 'output_network', 'refit_from', 'regression', 'embedding_cache',
                 'device', 'gpu_id', 'seed', 'silent', 'verbose', 'ignore_warnings'}

# Marks an option that was not given on the command line (no option can have this value)
NOT_GIVEN = object()


def check_cli_options(parser: argparse.ArgumentParser, tokens: list[str]) -> None:
    """Refuse training settings given with --refit-from, which a replay would otherwise silently ignore

    argparse only fills in an option's default if the namespace does not
    already hold a value for it. Parsing into a namespace that marks every
    option as not given therefore shows which ones were, however they were
    written (--flag=value, an abbreviated flag, or a joined value like -e24).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of parrot-train
    tokens : list of str
        The command's arguments, starting with the architecture (already
        parsed once, so they are known to be valid)

    Raises
    ------
    SystemExit
        With a usage error, if any option outside REFIT_OPTIONS was given
    """
    commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    command = commands.choices['conditioned_mlp_blend']
    flags = {action.dest: action.option_strings[-1] for action in command._actions if action.option_strings}
    given = argparse.Namespace(**{name: NOT_GIVEN for name in flags})
    command.parse_args(tokens[1:], given)
    refused = [flag for name, flag in flags.items()
               if name not in REFIT_OPTIONS and getattr(given, name) is not NOT_GIVEN]
    if refused:
        parser.error(f'{", ".join(refused)} cannot be combined with --refit-from: training settings are restored '
                     'from the saved production recipe')


def read_recipe(directory: Path, architecture: str) -> tuple[dict[str, Any], dict[str, Any], blending.BlendedRecipe]:
    """Only a completed study's final all-data recipe is eligible for production replay."""
    manifest = json.loads((directory / 'manifest.json').read_text())
    selection = json.loads((directory / 'final_refit' / 'selection.json').read_text())
    if (manifest.get('artifact_type') != 'parrot_repeated_nested_group_cv_v1'
            or manifest.get('status') != 'complete' or manifest.get('architecture') != architecture
            or selection.get('role') != 'all_data_selection'):
        raise ValueError('--refit-from requires a completed nested-CV study for this architecture '
                         'with a final all-data selection')
    try:
        recipe = blending.BlendedRecipe(**{field.name: selection[field.name]
                                          for field in fields(blending.BlendedRecipe)})
        seed = selection['seed']
        if (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
                or not isinstance(recipe.epochs, int) or recipe.epochs < 1
                or len(recipe.kernel_choices) != 2):
            raise ValueError('Invalid production recipe seed, epochs or kernel choices')
        for choice in recipe.kernel_choices:
            if (not all(np.isfinite(choice[key]) and choice[key] > 0 for key in ('alpha', 'gamma'))
                    or not 0 <= choice['neural_weight'] <= 1):
                raise ValueError('Invalid production recipe kernel parameters or blend weights')
        if selection['train_indices'] != list(range(manifest['rows'])):
            raise ValueError('The saved production recipe must fit every input row')
    except (KeyError, TypeError) as error:
        raise ValueError('Incomplete or malformed production recipe') from error
    return manifest, selection, recipe


def run(args: argparse.Namespace, program: str) -> None:
    """Fit one fresh model on the original input, with no search, calibration or evaluation.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments of ``parrot-train --refit-from``.
    program : str
        Name of the command, for the info file.
    """
    directory = Path(args.refit_from).resolve()
    manifest, selection, recipe = read_recipe(directory, args.architecture)
    data_file = arguments.check_file_exists(args.input_file, 'Input file')
    if training_artifacts.file_checksum(data_file) != manifest['input_sha256']:
        raise ValueError('Input differs from the data used to select this production recipe; '
                         '--refit-from requires the same data (its path may change)')
    common.check_network_name(args.output_network)
    model_path = Path(common.network_path(args.output_network)).absolute()
    if not model_path.parent.is_dir():
        raise ValueError('The output network directory must already exist')
    prefix = model_path.with_suffix('')
    info_path = Path(str(prefix) + '_info.txt')
    record_path = Path(str(prefix) + '_refit.json')
    history_path = Path(str(prefix) + '_training_history.tsv')
    if any(path.exists() for path in (model_path, info_path, record_path, history_path)):
        raise ValueError('Refit output already exists; choose a new --output-network')

    task = Task.from_config(manifest['task'])
    encoder = encoder_from_config(manifest['encoding'])
    saved = argparse.Namespace(**manifest['command_args'])
    options = training_parser.training_options_from_args(saved)
    if saved.recover_nonfinite:
        raise ValueError('Locked production refits do not support nonfinite recovery')
    common.check_embedding_cache_applies(encoder, args.embedding_cache)
    common.check_embedding_context_arguments(saved, encoder)
    data = pid.parse_file(data_file, task, exclude_seq_id=saved.exclude_seq_id,
                          ignore_warnings=args.ignore_warnings or args.silent)
    if len(data) != manifest['rows'] or not data:
        raise ValueError('Production recipe row count does not match the input')
    samples = np.arange(len(data))
    kernels.check_targets(blending.targets(data, samples), recipe.kernel_options['kernel_link'])
    encoder.check_sequences([row[1] for row in data])
    # Validate architecture/task/settings before expensive encoding or model fitting.
    values = {key: value for key, value in {**recipe.values, **recipe.kernel_options}.items()
              if key != 'learning_rate'}
    build_network(args.architecture, len(encoder), task, values)
    device = common.select_device(args)
    amp_dtype = resolve_amp(saved.amp, device)
    seed = args.seed if args.seed is not None else selection['seed'] + 1
    if not args.silent:
        print(f'Training one {args.architecture} model on all {len(data)} rows for {recipe.epochs} epochs.')
        print('Reusing the selected neural recipe, kernel settings and blend weights.')
    try:
        sequences = [row[1] for row in data]
        common.place_in_context(saved, encoder, [row[0] for row in data], sequences)
        common.prepare_encoding(encoder, sequences, args.embedding_cache,
                                str(model_path.parent / plm.TRAIN_CACHE_DIRECTORY), device, 'parrot-train', args.silent)
        model, history = cv.fit_locked(data, samples, encoder, task, args.architecture, recipe, device,
                                        saved.batch, saved.batching, options, seed)
        metadata = dict(role='all_data_refit_no_independent_test_score', training_rows=len(data), seed=seed,
                        input_sha256=manifest['input_sha256'], source_study=str(directory),
                        source_manifest_sha256=training_artifacts.file_checksum(str(directory / 'manifest.json')),
                        source_selection_sha256=training_artifacts.file_checksum(
                            str(directory / 'final_refit' / 'selection.json')))
        save_network(str(model_path), model, encoder, metadata=metadata)
        write_table(history_path, history)
        write_json(record_path, dict(metadata, encoding=encoder.to_config(), task=task.to_config(),
                                     training_options=manifest['training_options'], batch=saved.batch,
                                     batching=saved.batching, recipe=selection))
        provenance = '\n'.join(network_info.plain_provenance_lines(program, device, encoder,
                                                                   saved.amp, amp_dtype))
        info_path.write_text(f'PARROT {args.architecture}\n\n{provenance}\n\n'
                             f'Final model: {model_path}\nTraining rows: {len(data)} (all input measurements)\n'
                             f'Production recipe: {directory / "final_refit" / "selection.json"}\n'
                             f'Epochs: {recipe.epochs}\nSeed: {seed}\n'
                             'One final fit; no cross-validation, hyperparameter search or blend calibration.\n'
                             'This all-data model has no independent test score.\n', encoding='utf-8')
        if not args.silent:
            print(f'Saved final model: {model_path}')
    finally:
        if isinstance(encoder, plm.PLMEncoder):
            encoder.use_cache(None)
            encoder.release_model()
