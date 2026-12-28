"""
The <network>_info.txt file parrot-train and parrot-optimize write next to every
network: how the network was trained, in enough detail to reproduce it or to
describe it in the methods section of a paper.

The file has one section each for where the network came from (the command,
the software versions and the device), the data, the encoding, the
architecture, the training, the hyperparameter search (parrot-optimize only),
the results on the test set, how long training took and how fast the network
predicts, and the files written. info_sections() gathers them from a finished
run, and write_network_info() writes them.

.............................................................................
idptools-parrot was developed by the Holehouse lab
     Original release ---- 2020

Question/comments/concerns? Raise an issue on github:
https://github.com/idptools/parrot

Licensed under the MIT license.
"""

import datetime
import hashlib
import os
import platform
import shlex
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from parrot import devices, nardini, plm, train_network
from parrot.architectures import ParrotArchitecture
from parrot.architectures.classical import ClassicalModel
from parrot.metrics import METRIC_DECIMALS
from parrot.package_version import PARROT_VERSION
from parrot.sequence_encoder import SequenceEncoder
from parrot.tasks import IGNORED_CLASS_LABEL, Task
from parrot.train_network import TrainingTiming
from parrot.uncertainties import MODEL_ERROR_SIGNIFICANT_FIGURES, model_error_of

if TYPE_CHECKING:
    from parrot.scripts.common import TrainingRun

# Packages whose versions are recorded, when installed, by the name they are installed under (SPARROW's is
# idptools-sparrow). The version of PARROT itself is always recorded.
RECORDED_PACKAGES = ('torch', 'numpy', 'scikit-learn', 'idptools-sparrow', 'transformers', 'esm')

# Added to a precision description when a protein language model computes the encoding (see plm.STORAGE_DTYPE)
PLM_PRECISION_NOTE = '; protein language model run in float32, its embeddings stored as float16'

# What each datatype is, in words
DATATYPE_DESCRIPTIONS = {
    'sequence': 'sequence-mapped: one value per sequence',
    'residues': 'residue-mapped: one value per residue',
    'matrix': 'matrix: a matrix of values per sequence, with one row per residue',
}

# Encoding settings with more values than this (e.g. a standardization's means) are summarized by their count
MAX_LISTED_VALUES = 10

# How the time a network was trained is shown
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# Bytes read at a time when computing a file's checksum
CHECKSUM_CHUNK_BYTES = 1 << 20


class Section(NamedTuple):
    """One section of the info file: a title, 'name : value' entries, and optionally a block of text

    Attributes
    ----------
    title : str
    entries : list of (str, str)
    text : str
        Shown, indented, after the entries (e.g. the network's layers)
    """
    title: str
    entries: list[tuple[str, str]]
    text: str = ''


# .................................................................
# Gathering the sections

def info_sections(run: 'TrainingRun', network: ParrotArchitecture, training: Mapping[str, Any],
                  train_losses: Sequence[float], val_losses: Sequence[float], test_loss: float,
                  metrics: Mapping[str, float], written: Sequence[str],
                  search: list[tuple[str, str]] | None = None, timing: TrainingTiming | None = None,
                  prediction_seconds: float | None = None, search_seconds: float | None = None) -> list[Section]:
    """Every section of the info file, for a finished training run

    Parameters
    ----------
    run : TrainingRun
        The run (data, task, encoding and output files)
    network : ParrotArchitecture
        The trained network
    training : dict
        Training settings (networks trained by gradient descent): 'learning_rate', 'epochs' and 'stop', and any
        others that were chosen, such as 'optimizer', 'amp' or 'lr_schedule' (see training_section)
    train_losses, val_losses : list of float
        Average loss per sequence after each epoch (one value each for models fitted in one step)
    test_loss : float
    metrics : dict
        Test-set performance metrics
    written : list of str
        The other files written for this network
    search : list of (str, str), optional
        Description of the hyperparameter search (parrot-optimize)
    timing : TrainingTiming, optional
        How long each epoch of training took (see train_network.train())
    prediction_seconds : float, optional
        How long predicting the test set took
    search_seconds : float, optional
        How long the hyperparameter search took (parrot-optimize)

    Returns
    -------
    list of Section
    """
    precision_options = ({'amp': training.get('amp_dtype', training['amp'])}
                         if training.get('amp', 'off') != 'off' else {})
    sections = [provenance_section(run, network, **precision_options),
                data_section(run),
                encoding_section(run.encoder),
                architecture_section(network),
                training_section(network, run, training, train_losses, val_losses)]
    if search is not None:
        sections.append(Section('Hyperparameter search', search))
    sections += [results_section(val_losses, test_loss, metrics),
                 timing_section(network, run.device, timing, prediction_seconds, len(run.test_set), search_seconds,
                                embeddings_precomputed=isinstance(run.encoder, (plm.PLMEncoder, nardini.NardiniEncoder))),
                 Section('Files', [('network', run.network_file),
                                   *[('also written', path) for path in written]])]
    return sections


def provenance_section(run: 'TrainingRun', network: ParrotArchitecture, amp: str = 'off') -> Section:
    """Where the network came from: when, the exact command, the software versions, the device and the precision

    Parameters
    ----------
    run : TrainingRun
    network : ParrotArchitecture
        The trained network
    amp : str, optional
        Active AMP dtype or policy; 'off' retains the default FP32 description.

    Returns
    -------
    Section
    """
    command = ' '.join(shlex.quote(argument) for argument in [run.program_name, *sys.argv[1:]])
    entries = [('trained', datetime.datetime.now().strftime(TIME_FORMAT)),
               ('command', command),
               ('PARROT version', PARROT_VERSION),
               ('Python version', platform.python_version())]
    entries += [(f'{package} version', version) for package, version in installed_versions(RECORDED_PACKAGES)]
    entries += [('device', devices.describe_device(run.device)),
                ('precision', describe_precision(network, run.encoder, amp)),
                ('random seed', str(run.seed) if run.seed is not None else 'not set, so training again will '
                                                                           'not give exactly the same network')]
    return Section('Provenance', entries)


def describe_precision(network: ParrotArchitecture, encoder: SequenceEncoder, amp: str = 'off') -> str:
    """The floating-point precision the network was trained in, and its encoding computed and stored in

    Networks trained by gradient descent default to float32, with TF32 turned
    off on NVIDIA GPUs (see devices.full_float32_precision). Opt-in AMP uses
    reduced precision for the forward pass while retaining FP32 parameters,
    losses and validation. Models fitted in one step
    compute their features in float32, and are then fitted and run by
    scikit-learn, mostly in float64 (see ClassicalModel.estimator_precision).
    Protein language models run in float32, and their embeddings are stored as
    float16 (see plm.STORAGE_DTYPE).

    Parameters
    ----------
    network : ParrotArchitecture
        The trained network
    encoder : SequenceEncoder
        Its encoding
    amp : str, optional
        Active AMP dtype or policy, or 'off' (default).

    Returns
    -------
    str
    """
    if not isinstance(network, ClassicalModel):
        return describe_gradient_precision(encoder, amp)
    description = f'features in float32, model {network.estimator_precision}'
    if isinstance(encoder, plm.PLMEncoder):
        description += PLM_PRECISION_NOTE
    return description


def describe_gradient_precision(encoder: SequenceEncoder, amp: str = 'off') -> str:
    """The precision a network trained by gradient descent was trained in (see describe_precision)

    Parameters
    ----------
    encoder : SequenceEncoder
        Its encoding
    amp : str, optional
        Active AMP dtype or policy, or 'off' (default).

    Returns
    -------
    str
    """
    if amp != 'off':
        description = f'CUDA AMP ({amp}); FP32 parameters, losses and validation'
    else:
        description = 'float32 (TF32 turned off on NVIDIA GPUs)'
    if isinstance(encoder, plm.PLMEncoder):
        description += PLM_PRECISION_NOTE
    return description


def plain_provenance_lines(program_name: str, device: torch.device, encoder: SequenceEncoder,
                           amp: str = 'off', amp_dtype: torch.dtype | None = None) -> list[str]:
    """The command, device and precision of a run, for the info files that are written as plain text

    parrot-train and parrot-optimize describe a finished run with
    info_sections(), which needs its TrainingRun. The all-data fit
    (--fit-all), the production refit (--refit-from) and nested
    cross-validation (--nested-cv) write their own shorter info files, and use
    this to record the same provenance.

    Parameters
    ----------
    program_name : str
        The command that was run, e.g. 'parrot-train'
    device : torch.device
        The device the model was fitted on
    encoder : SequenceEncoder
        The encoding used
    amp : str, optional
        The AMP policy the run was given ('off', the default, for none)
    amp_dtype : torch.dtype or None, optional
        What that policy resolved to on this GPU, when AMP was used (None, the default, for none)

    Returns
    -------
    list of str
        One 'Name: value' line each, ready to write into an info file
    """
    command = ' '.join(shlex.quote(argument) for argument in [program_name, *sys.argv[1:]])
    lines = [f'Command: {command}',
             f'Device: {devices.describe_device(device)}',
             f'Precision: {describe_gradient_precision(encoder, amp)}']
    if amp_dtype is not None:
        lines.append(f'AMP dtype used: {amp_dtype}')
    return lines


def installed_versions(packages: Sequence[str]) -> list[tuple[str, str]]:
    """The version of each of `packages` that is installed (those that are not are left out)

    Parameters
    ----------
    packages : list of str
        Distribution names, e.g. 'scikit-learn'

    Returns
    -------
    list of (str, str)
        (package, version)
    """
    versions = []
    for package in packages:
        try:
            versions.append((package, metadata.version(package)))
        except metadata.PackageNotFoundError:
            continue
    return versions


def data_section(run: 'TrainingRun') -> Section:
    """The data: the file (and its checksum), the task, the split and a summary of the sequences and values

    With uncertainties, the SDs are summarized too, and with --embedding-context
    the FASTA file and map (with their checksums) and how many sequences were
    embedded within their full-length proteins are recorded.

    Parameters
    ----------
    run : TrainingRun

    Returns
    -------
    Section
    """
    task = run.task
    datasets = (run.train_set, run.val_set, run.test_set)
    lengths = np.array([len(sequence) for dataset in datasets for sequence in dataset.sequences])
    total = sum(len(dataset) for dataset in datasets)

    entries = [('input file', run.data_file),
               ('input file SHA-256', file_sha256(run.data_file)),
               ('datatype', 'two values per sequence' if task.is_dual_target else DATATYPE_DESCRIPTIONS[task.datatype]),
               ('task', describe_task(task)),
               ('sequences', f'{total:,}: {len(run.train_set):,} training, {len(run.val_set):,} validation, '
                             f'{len(run.test_set):,} test'),
               ('split', run.split_description),
               ('sequence length', f'{lengths.min()}-{lengths.max()} residues (median {np.median(lengths):g})')]
    if task.is_matrix:
        entries.append(('matrices', f'{"square maps" if task.width is None else f"{task.width} columns"}'
                                    f'{", symmetric" if task.symmetric else ""}'))
    entries.append(describe_values(task, [value for dataset in datasets for value in dataset.values]))
    if task.uncertainties:
        every_sd = [sds for dataset in datasets for sds in dataset.uncertainties or []]
        entries.append(describe_uncertainties(task, every_sd))
    if run.context is not None:
        entries += [('embedding context', f'{run.context.library_file} (SHA-256 {file_sha256(run.context.library_file)})'),
                    ('embedding context map', f'{run.context.map_file} (SHA-256 {file_sha256(run.context.map_file)})'),
                    ('embedded in context', run.context.describe())]
    return Section('Data', entries)


def file_sha256(path: str) -> str:
    """The SHA-256 checksum of a file, which identifies exactly which data a network was trained on

    Parameters
    ----------
    path : str

    Returns
    -------
    str
        Hexadecimal digest
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(CHECKSUM_CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def describe_task(task: Task) -> str:
    """'regression', 'regression with uncertainties' or 'classification into N classes (labelled 0 to N-1)'."""
    if task.target_names is not None:
        return f'joint sequence regression: {task.target_names[0]} then {task.target_names[1]}'
    if task.is_classification:
        return f'classification into {task.num_classes} classes (labelled 0 to {task.num_classes - 1})'
    if task.uncertainties:
        return "regression with uncertainties (each value given with the SD of its measurement error)"
    return 'regression'


def describe_values(task: Task, values: Sequence[Any]) -> tuple[str, str]:
    """The values to predict, summarized: each class's share, or the mean, spread and range

    Missing labels (nan) are left out and counted.

    Parameters
    ----------
    task : Task
    values : list
        Every sequence's value(s), as stored in the datasets

    Returns
    -------
    (str, str)
        A 'name : value' entry
    """
    if task.target_names is not None:
        descriptions = [f'{name}: {describe_values(Task("sequence", 1), [np.asarray(v)[i] for v in values])[1]}'
                        for i, name in enumerate(task.target_names)]
        return ('values', '; '.join(descriptions))
    pooled = np.concatenate([np.ravel(np.asarray(value, dtype=float)) for value in values])
    unit = 'sequence' if task.datatype == 'sequence' else 'residue' if task.datatype == 'residues' else 'cell'

    if task.is_classification:
        missing = pooled == IGNORED_CLASS_LABEL
        labels = pooled[~missing].astype(int)
        counts = np.bincount(labels, minlength=task.num_classes)
        shares = ', '.join(f'{label}: {count:,} ({100 * count / len(labels):.1f}%)' for label, count in enumerate(counts))
        description = f'per {unit}: {shares}'
    else:
        missing = np.isnan(pooled)
        known = pooled[~missing]
        description = (f'per {unit}: mean {known.mean():.4g}, standard deviation {known.std():.4g}, range '
                       f'{known.min():.4g} to {known.max():.4g}')

    if missing.any():
        description += f'; {int(missing.sum()):,} missing ({unit} labels written as nan, which are ignored)'
    return ('classes' if task.is_classification else 'values', description)


def describe_uncertainties(task: Task, sds: Sequence[Any]) -> tuple[str, str]:
    """The SDs of the values' measurement errors (with uncertainties), summarized: median and range

    Parameters
    ----------
    task : Task
    sds : list
        Every sequence's SD(s), as stored in the datasets (NaN for a missing value)

    Returns
    -------
    (str, str)
        A 'name : value' entry
    """
    pooled = np.concatenate([np.ravel(np.asarray(sd, dtype=float)) for sd in sds])
    known = pooled[~np.isnan(pooled)]
    unit = 'sequence' if task.datatype == 'sequence' else 'residue'
    description = (f"SD of each {unit}'s value (its measurement error): median {np.median(known):.4g}, range "
                   f'{known.min():.4g} to {known.max():.4g}')
    exact = int(np.sum(known == 0))
    if exact:
        description += f'; {exact:,} with an SD of 0'
    return ('uncertainties', description)


def encoding_section(encoder: SequenceEncoder) -> Section:
    """How residues were encoded: the encoding, the values per residue, and its saved settings

    Parameters
    ----------
    encoder : SequenceEncoder

    Returns
    -------
    Section
    """
    entries = [('encoding', encoder.name), ('values per residue', str(len(encoder)))]
    entries += [(name, value) for name, value in flatten_settings(encoder.to_config()) if name != 'name']
    return Section('Encoding', entries)


def flatten_settings(settings: Mapping[str, Any], prefix: str = '') -> list[tuple[str, str]]:
    """Saved settings as 'name : value' entries: nested settings get dotted names, and long lists and tables their length

    Parameters
    ----------
    settings : dict
    prefix : str, optional
        Prefix for every name (for nested settings)

    Returns
    -------
    list of (str, str)
    """
    entries = []
    for name, value in settings.items():
        if isinstance(value, Mapping):
            if len(value) > MAX_LISTED_VALUES and all(not isinstance(item, Mapping) for item in value.values()):
                entries.append((prefix + name, f'({len(value)} entries)'))
            else:
                entries += flatten_settings(value, f'{prefix}{name}.')
        elif isinstance(value, (list, tuple)) and len(value) > MAX_LISTED_VALUES:
            entries.append((prefix + name, f'({len(value)} values)'))
        else:
            entries.append((prefix + name, str(value)))
    return entries


def architecture_section(network: ParrotArchitecture) -> Section:
    """The architecture: its hyperparameters, its number of parameters, and its layers

    Parameters
    ----------
    network : ParrotArchitecture

    Returns
    -------
    Section
    """
    entries = [('architecture', f'{network.name}: {network.description}')]
    without_effect = network.settings_without_effect()
    entries += [(name, f'{value} (no effect: {without_effect[name]})' if name in without_effect else str(value))
                for name, value in network.hyperparameter_values.items()]
    if network.task.target_names is not None:
        entries.append(('conditioning', f'predicted {network.task.target_names[0]} feeds the '
                                        f'{network.task.target_names[1]} head; both losses update the shared trunk'))
        entries.append(('training target means', str(getattr(network, 'target_mean').detach().cpu().tolist())))
        entries.append(('training target scales', str(getattr(network, 'target_scale').detach().cpu().tolist())))

    if not network.trained_by_gradient_descent:
        entries.append(('model', 'fitted in one step with scikit-learn (see below)'))
        return Section('Architecture', entries, text=repr(getattr(network, 'estimator', None)))

    parameters = sum(parameter.numel() for parameter in network.parameters())
    trainable = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
    entries.append(('parameters', f'{parameters:,} ({trainable:,} trainable)'))
    return Section('Architecture', entries, text=str(network))


def training_section(network: ParrotArchitecture, run: 'TrainingRun', training: Mapping[str, Any],
                     train_losses: Sequence[float], val_losses: Sequence[float]) -> Section:
    """How the network was trained: the loss, the optimizer, the batches, the epochs and which epoch was kept

    With uncertainties, the network's model error s is recorded too.

    Parameters
    ----------
    network : ParrotArchitecture
    run : TrainingRun
    training : dict
        'learning_rate', 'epochs' and 'stop', and optionally the optimizer, gradient clipping, AMP, checkpoint,
        learning-rate schedule and recovery settings used
    train_losses, val_losses : list of float

    Returns
    -------
    Section
    """
    if not network.trained_by_gradient_descent:
        if run.task.uncertainties:
            return Section('Training', [('training', 'fitted in one step to the training set, each sequence weighted '
                                                     'by 1 / (SD^2 + s^2), and refitted as the model error s was '
                                                     're-estimated on the validation set'),
                                        model_error_entry(network)])
        return Section('Training', [('training', 'fitted in one step to the training set; the validation set is '
                                                 'only used to report the validation loss')])

    best = best_epoch(val_losses)
    epochs = training['epochs']
    if run.task.uncertainties:
        unit = 'protein mean' if training.get('equal_protein_weighting') else 'labelled value'
        improvement = f'{train_network.AUTO_STOP_LOG_LIKELIHOOD_IMPROVEMENT:.4f} per {unit}'
    else:
        improvement = f'{100 * train_network.AUTO_STOP_RELATIVE_IMPROVEMENT:g}%'
    stop = (f'after {epochs} epochs' if training['stop'] == 'iter' else
            f'once the validation loss had not improved by at least {improvement} for {epochs} epochs in a row '
            '(--stop auto)')
    controlled_lr = 'lr_schedule' in training
    entries = [('loss', describe_loss(run.task, equal_protein_weighting=bool(training.get('equal_protein_weighting')))),
               ('optimizer', describe_optimizer(training['learning_rate'], constant=not controlled_lr,
                                                 name=training.get('optimizer', 'adam'),
                                                 weight_decay=training.get('weight_decay', 0.0))),
               ('batch size', f'{run.batch_size} sequences'),
               ('batching', 'sequences of similar length batched together, with new batches, in a new random '
                            'order, every epoch' if run.batching == 'length' else 'random batches every epoch'),
               ('stopping', f'training stopped {stop}'),
               ('epochs trained', str(len(val_losses)))]
    if 'gradient_clip_norm' in training:
        entries.append(('gradient clipping', f"global L2 norm at most {training['gradient_clip_norm']:g}"))
    if training.get('amp', 'off') != 'off':
        entries.append(('precision', f"CUDA AMP ({training['amp']}); FP32 parameters, losses and validation; "
                                     'bounded same-batch FP16 scaling retries'))
        if 'amp_dtype' in training:
            entries.append(('AMP dtype used', training['amp_dtype']))
            entries.append(('AMP scaling retries', str(training['amp_scale_retries'])))
    for key, label in (('training_checkpoint', 'training checkpoint'), ('resumed_from', 'resumed from'),
                        ('continuous_training_log', 'continuous epoch log')):
        if training.get(key):
            entries.append((label, str(training[key])))
    if training.get('check_finite_gradients') or 'gradient_clip_norm' in training or training.get('recover_nonfinite') \
            or training.get('amp', 'off') != 'off':
        entries.append(('finite checks', ('stop on a nonfinite training loss or gradient norm before updating the '
                                         'optimizer, or on a nonfinite validation loss')))
    if controlled_lr:
        entries.append(('LR schedule', training['lr_schedule']))
        for name in ('lr_anneal_epochs', 'lr_min', 'lr_gamma', 'lr_factor', 'lr_patience', 'lr_threshold',
                     'lr_cooldown', 'lr_warmup_epochs'):
            if name in training:
                entries.append((name.replace('_', ' '), str(training[name])))
        if training.get('learning_rate_history'):
            rates = [row['learning_rate'] for row in training['learning_rate_history']]
            entries.append(('LR used', (f'first {rates[0]:g}, last {rates[-1]:g}, range {min(rates):g}-{max(rates):g}; '
                                       'one row per completed epoch in _training_history.tsv')))
    if training.get('recover_nonfinite'):
        entries.append(('numerical recovery', (f"at most {training['recover_nonfinite']} rollbacks per training run, "
                                               f"LR factor {training['recovery_lr_factor']:g}; restore model, "
                                               'optimizer, LR controller and random states, then replay the epoch')))
        entries.append(('recoveries used', str(len(training.get('recovery_events', [])))))
    if best is not None:
        entries += [('epoch kept', f'{best + 1}, the epoch with the lowest validation loss (the network after each '
                                   'epoch is evaluated on the validation set)'),
                    ('training loss at that epoch', f'{train_losses[best]:.4f}')]
    if run.task.uncertainties:
        entries.append(model_error_entry(network))
    return Section('Training', entries)


def model_error_entry(network: ParrotArchitecture) -> tuple[str, str]:
    """The network's model error s (with uncertainties), as a 'name : value' entry

    Parameters
    ----------
    network : ParrotArchitecture
        A network trained with uncertainties

    Returns
    -------
    (str, str)
    """
    model_error = float(model_error_of(network))
    return ('model error', f"s = {model_error:.{MODEL_ERROR_SIGNIFICANT_FIGURES}g}: the SD of the error in the "
                           "network's predictions beyond each value's own SD, fitted by maximum likelihood to the "
                           'residuals on the validation set (after every epoch, for networks trained by gradient '
                           'descent)')


def best_epoch(val_losses: Sequence[float]) -> int | None:
    """The epoch (counting from 0) with the lowest validation loss, first if tied; None if no loss is finite."""
    losses = np.asarray(val_losses, dtype=float)
    if not np.isfinite(losses).any():
        return None
    return int(np.nanargmin(np.where(np.isfinite(losses), losses, np.nan)))


def describe_loss(task: Task, equal_protein_weighting: bool = False) -> str:
    """The loss function training minimizes (see train_network.build_loss_criterion)."""
    if task.is_dual_target:
        return ('squared error divided by each target\'s training SD squared (with the target_scale_floor), '
                'averaged equally over the two targets and over sequences; validation uses the same training scales')
    if task.uncertainties:
        if equal_protein_weighting:
            return ('Gaussian negative log-likelihood with variance SD^2 + s^2, averaged over labelled values '
                    'within each protein and then over proteins (equal-protein weighting); model-error fitting '
                    'uses the same per-protein weights')
        where = 'over the sequences' if task.datatype == 'sequence' else 'over every labelled residue'
        return ('Gaussian negative log-likelihood of each value given its prediction, with variance SD^2 + s^2 (the '
                "value's own SD and the model error s), so each value is weighted by 1 / (SD^2 + s^2); summed "
                f'{where} of a batch, and reported as the average per sequence')
    if task.is_classification:
        loss = 'cross-entropy'
    elif task.loss_name == 'huber':
        loss = f'Huber loss (delta {task.huber_delta:g})'
    elif task.loss_name == 'mae':
        loss = 'L1 (absolute error)'
    else:
        loss = 'mean squared error'
    where = {'sequence': 'over the sequences', 'residues': 'over every labelled residue',
             'matrix': 'over every labelled cell'}[task.datatype]
    if equal_protein_weighting:
        return (f'{loss}, averaged over labelled values within each protein, then over proteins; '
                'padding and missing labels excluded (equal-protein weighting)')
    return f'{loss}, summed {where} of a batch; losses are reported as the average per sequence'


def describe_optimizer(learning_rate: float, constant: bool = True, name: str = 'adam',
                       weight_decay: float = 0.0) -> str:
    """The optimizer (Adam or AdamW) and its settings: PyTorch's defaults but for the learning rate and weight decay."""
    cls = torch.optim.AdamW if name == 'adamw' else torch.optim.Adam
    defaults = cls([torch.zeros(1)], lr=learning_rate, weight_decay=weight_decay).defaults
    beta1, beta2 = defaults['betas']
    rate = f'learning rate {learning_rate:g} (constant)' if constant else f'initial learning rate {learning_rate:g}'
    return (f'{"AdamW" if name == "adamw" else "Adam"}, {rate}, betas ({beta1:g}, {beta2:g}), eps {defaults["eps"]:g}, '
            f'weight decay {defaults["weight_decay"]:g}')


def results_section(val_losses: Sequence[float], test_loss: float, metrics: Mapping[str, float]) -> Section:
    """The network's losses and its performance on the test set

    Parameters
    ----------
    val_losses : list of float
    test_loss : float
    metrics : dict

    Returns
    -------
    Section
    """
    best = best_epoch(val_losses)
    entries = []
    if best is not None:
        entries.append(('validation loss', f'{val_losses[best]:.4f}'))
    entries.append(('test loss', f'{test_loss:.4f}'))
    entries += [(f'test {name}', f'{value:.{METRIC_DECIMALS}f}') for name, value in metrics.items()]
    return Section('Results', entries)


# .................................................................
# Writing the file

def format_duration(seconds: float) -> str:
    """A duration in words, as precise as is useful for its length

    Parameters
    ----------
    seconds : float
        The duration, in seconds (at least 0)

    Returns
    -------
    str
        '0.42s' under a second, '4.2s' under ten seconds, '42s' under a
        minute, '5m 07s' under an hour, and '2h 03m' beyond. Each tier is
        chosen after rounding, so 9.97 s is '10s', not '10.0s'.
    """
    if round(seconds, 2) < 1:
        return f'{seconds:.2f}s'
    if round(seconds, 1) < 10:
        return f'{seconds:.1f}s'
    whole_seconds = round(seconds)
    if whole_seconds < 60:
        return f'{whole_seconds}s'
    minutes, whole_seconds = divmod(whole_seconds, 60)
    if minutes < 60:
        return f'{minutes}m {whole_seconds:02d}s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m'


def timing_section(network: ParrotArchitecture, device: torch.device, timing: TrainingTiming | None,
                   prediction_seconds: float | None, test_sequences: int, search_seconds: float | None = None,
                   embeddings_precomputed: bool = False) -> Section:
    """How long training (and any hyperparameter search) took, and how fast the network trains and predicts

    Models fitted in one step (scikit-learn) fit and predict on the CPU
    whatever device was chosen, so their times are given as on the CPU.

    Parameters
    ----------
    network : ParrotArchitecture
        The trained network
    device : torch.device
        The device it was trained and tested on
    timing : TrainingTiming or None
        How long each epoch took (None if the network's training was not timed,
        e.g. the best trial of a hyperparameter search)
    prediction_seconds : float or None
        How long predicting the test set took
    test_sequences : int
        Sequences in the test set
    search_seconds : float, optional
        How long the hyperparameter search took
    embeddings_precomputed : bool, optional
        True if the test sequences' encodings (protein language model or
        NARDINI) were computed before training, so prediction only read them

    Returns
    -------
    Section
    """
    where = devices.describe_device(device) if network.trained_by_gradient_descent else 'CPU (scikit-learn)'
    entries = []
    if search_seconds is not None:
        entries.append(('search time', f'{format_duration(search_seconds)} (every trial, on {where})'))
    if timing is not None and timing.train_seconds:
        if network.trained_by_gradient_descent:
            epochs = len(timing.train_seconds)
            epochs_text = f'{epochs} epoch' if epochs == 1 else f'{epochs} epochs'
            entries += [('training time', f'{format_duration(timing.total_seconds)} for {epochs_text}, on {where}'),
                        ('time per epoch', f'{format_duration(timing.total_seconds / epochs)} on average: '
                                           f'{format_duration(sum(timing.train_seconds) / epochs)} training and '
                                           f'{format_duration(sum(timing.val_seconds) / epochs)} measuring the '
                                           'validation loss'),
                        ('training speed', f'{timing.training_speed:,.0f} sequences per second')]
        else:
            entries.append(('fitting time', f'{format_duration(timing.train_seconds[0])} '
                                            f'({timing.train_sequences[0]:,} sequences), on {where}'))
    if prediction_seconds is not None and prediction_seconds > 0:
        if embeddings_precomputed:
            how = ('from embeddings computed before training; computing the embeddings of new sequences, as '
                   'parrot-predict does, takes much longer')
        else:
            how = 'including reading and encoding them'
        entries.append(('prediction speed', f'{test_sequences / prediction_seconds:,.0f} sequences per second on '
                                            f'{where} (predicting the {test_sequences:,} test sequences, {how})'))
    return Section('Timing', entries)


def write_network_info(path: str, network_file: str, sections: Sequence[Section]) -> None:
    """Write the info file

    Parameters
    ----------
    path : str
        File to write
    network_file : str
        The network it describes
    sections : list of Section
    """
    title = f'PARROT network: {os.path.basename(network_file)}'
    lines = [title, '=' * len(title), '']
    for section in sections:
        lines += [section.title, '-' * len(section.title)]
        width = max((len(name) for name, _ in section.entries), default=0)
        lines += [f'{name:<{width}} : {value}' for name, value in section.entries]
        if section.text:
            lines += ['', *[f'    {line}' for line in section.text.splitlines()]]
        lines.append('')

    with open(path, 'w') as handle:
        handle.write('\n'.join(lines))
