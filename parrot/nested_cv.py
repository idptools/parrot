"""Group-preserving nested CV plans and validation-independent, locked refits.

The outer test partition is never passed to selection or refitting. Search
and epoch/LR selection use only inner folds. A locked refit consumes every
training row for its selected schedule, keeping the last epoch without a
validation-driven checkpoint decision.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from parrot import hyperparameter_search as hs
from parrot import process_input_data as pid
from parrot import train_network
from parrot.architectures import HyperParameterValue, ParrotArchitecture, build_network
from parrot.reproducibility import set_random_seed
from parrot.sequence_encoder import SequenceEncoder
from parrot.tasks import Task
from parrot.training_control import TrainingOptions, finite_tensors
from parrot.training_precision import TrainingPrecision


@dataclass
class OuterFold:
    """One outer fold of a nested cross-validation.

    Attributes
    ----------
    repeat, fold : int
        Which repeat, and which of its folds, counted from 1.
    train : np.ndarray
        Indices of the rows the search and the final fit of this fold may use.
    test : np.ndarray
        Indices of the rows kept for testing.
    inner : list[tuple[np.ndarray, np.ndarray]]
        The training and held-out rows of each inner fold, all taken from `train`.
    seed : int
        Seed of this fold's search.
    """

    repeat: int
    fold: int
    train: np.ndarray
    test: np.ndarray
    inner: list[tuple[np.ndarray, np.ndarray]]
    seed: int


@dataclass
class LockedRecipe:
    """The settings a search chose, with which `fit_locked` trains without validation data.

    Attributes
    ----------
    values : dict[str, HyperParameterValue]
        The hyperparameters.
    epochs : int
        Epochs to train for: the median of the inner folds' best epochs (0 for an
        architecture not trained by gradient descent).
    learning_rates : list[float]
        Learning rate of each epoch: the median over the inner folds.
    inner_best_epochs : list[int]
        The best epoch of each inner fold, counted from 1.
    """

    values: dict[str, HyperParameterValue]
    epochs: int
    learning_rates: list[float]
    inner_best_epochs: list[int]

    def __post_init__(self) -> None:
        if (self.epochs < 0 or len(self.learning_rates) != self.epochs
                or any(not np.isfinite(rate) or rate < 0 for rate in self.learning_rates)):
            raise ValueError('A locked recipe requires one finite nonnegative learning rate per selected epoch')


def group_folds(samples: np.ndarray, groups: np.ndarray, count: int,
                rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Divide rows into folds of similar size, keeping every group in one fold.

    Parameters
    ----------
    samples : np.ndarray
        Indices of the rows to divide.
    groups : np.ndarray
        Group of every row of the datafile (not only of `samples`).
    count : int
        Number of folds, at least 2.
    rng : np.random.Generator
        Decides the order in which groups are placed.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        For each fold, the sorted indices of its training and held-out rows.

    Raises
    ------
    ValueError
        If there are fewer than two folds, or fewer groups than folds.
    """
    samples = np.asarray(samples, dtype=int)
    if count < 2:
        raise ValueError('Group cross-validation needs at least two folds')
    _, inverse, sizes = np.unique(groups[samples], return_inverse=True, return_counts=True)
    if len(sizes) < count:
        raise ValueError(f'Cannot make {count} folds from {len(sizes)} independent groups; '
                         'use fewer folds or supply more independent groups')
    order = rng.permutation(len(sizes))
    # Keep the shuffled order: sorting by size would make repeats identical
    # (up to fold names) whenever all groups have different sizes.
    totals = np.zeros(count, dtype=int)
    assignments = np.empty(len(sizes), dtype=int)
    for group in order:
        fold = int(rng.choice(np.flatnonzero(totals == totals.min())))
        assignments[group] = fold
        totals[fold] += sizes[group]
    assigned = assignments[inverse]
    return [(np.sort(samples[assigned != fold]), np.sort(samples[assigned == fold])) for fold in range(count)]


def nested_plan(groups: np.ndarray, outer_folds: int, inner_folds: int, repeats: int,
                seed: int) -> tuple[list[OuterFold], list[tuple[np.ndarray, np.ndarray]], int]:
    """Plan every fold before training, so that too few groups are noticed at the start.

    Parameters
    ----------
    groups : np.ndarray
        Group of every row of the datafile; a group is never divided.
    outer_folds : int
        Folds that estimate the accuracy.
    inner_folds : int
        Folds each search uses.
    repeats : int
        Times the outer folds are drawn anew.
    seed : int
        Seed of all folds and searches.

    Returns
    -------
    tuple[list[OuterFold], list[tuple[np.ndarray, np.ndarray]], int]
        The outer folds of all repeats, then the folds and the seed of the final
        search, which uses every row. The final search's folds and seed do not
        depend on the number of outer folds or repeats.

    Raises
    ------
    ValueError
        If `repeats` is below 1, or there are too few groups for the folds.
    """
    if repeats < 1:
        raise ValueError('--cv-repeats must be at least 1')
    evaluation_seed, production_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(evaluation_seed)
    samples = np.arange(len(groups))
    planned = []
    for repeat in range(1, repeats + 1):
        for fold, (train, test) in enumerate(group_folds(samples, groups, outer_folds, rng), start=1):
            inner = group_folds(train, groups, inner_folds, rng)
            planned.append(OuterFold(repeat, fold, train, test, inner, int(rng.integers(2**31))))
    final_rng = np.random.default_rng(production_seed)
    return planned, group_folds(samples, groups, inner_folds, final_rng), int(final_rng.integers(2**31))


def data_loader(data: list[pid.Sample], samples: np.ndarray, encoder: SequenceEncoder, task: Task,
                batch_size: int, batching: str, shuffle: bool = False) -> DataLoader:
    """Batch the given rows of the data.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile.
    samples : np.ndarray
        Indices of the rows wanted.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        What the network predicts.
    batch_size : int
        Sequences per batch.
    batching : str
        How sequences are grouped into batches.
    shuffle : bool
        Whether the batches are drawn anew every epoch, as for training.

    Returns
    -------
    DataLoader
        The batches.
    """
    return pid.make_dataloader(pid.SequenceDataset(data, subset=samples, encoder=encoder), task, batch_size,
                               shuffle=shuffle, batching=batching)


def select_recipe(data: list[pid.Sample], folds: list[tuple[np.ndarray, np.ndarray]], encoder: SequenceEncoder,
                  task: Task, architecture: str, fixed: dict[str, HyperParameterValue], device: torch.device,
                  n_trials: int, max_epochs: int, min_epochs: int | None, reduction_factor: int,
                  batch_size: int, batching: str, options: dict[str, Any], seed: int, trials_path: str,
                  silent: bool) -> tuple[LockedRecipe, list[dict[str, Any]]]:
    """Search hyperparameters on inner folds, and fix the epochs and learning rates to train with.

    No outer test row may be in `folds`: everything chosen here is chosen before
    those are predicted.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile. Rows in none of the folds are not used.
    folds : list[tuple[np.ndarray, np.ndarray]]
        Indices of the training and held-out rows of each inner fold.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        What the network predicts.
    architecture : str
        Name of the architecture.
    fixed : dict[str, HyperParameterValue]
        Hyperparameters that are not searched.
    device : torch.device
        Where the networks train.
    n_trials, max_epochs, min_epochs, reduction_factor : int
        Size of the search (see
        :class:`~parrot.hyperparameter_search.HyperparameterSearch`).
    batch_size : int
        Sequences per training batch.
    batching : str
        How sequences are grouped into batches.
    options : dict[str, Any]
        Further training options, such as ``training_options``.
    seed : int
        Seed of the search.
    trials_path : str
        Where the table of trials is written.
    silent : bool
        Whether to print nothing.

    Returns
    -------
    tuple[LockedRecipe, list[dict[str, Any]]]
        The chosen settings (a `BlendedRecipe` for ``conditioned_mlp_blend``), and
        a record of every epoch of the search.
    """
    if architecture == 'conditioned_mlp_blend':
        from parrot import conditioned_blending
        return conditioned_blending.select_recipe(data, folds, encoder, task, fixed, device, n_trials, max_epochs,
                                                  min_epochs, reduction_factor, batch_size, batching, options,
                                                  seed, trials_path, silent)
    set_random_seed(seed)
    space = hs.SearchSpace(architecture, fixed, task=task, input_size=len(encoder))
    loaders = [(data_loader(data, train, encoder, task, batch_size, batching, True),
                data_loader(data, held, encoder, task, batch_size, batching)) for train, held in folds]
    records: list[dict[str, Any]] = []

    def record(trial: hs.Trial, fold: int, row: dict[str, Any]) -> None:
        records.append(dict(row))

    trainer = hs.TrialTrainer(space, loaders, len(encoder), task, device, on_epoch=record, **options)
    searcher = hs.HyperparameterSearch(space, trainer, n_trials, max_epochs, min_epochs=min_epochs,
                                      reduction_factor=reduction_factor, rng=np.random.default_rng(seed), silent=silent,
                                      on_progress=lambda search: search.write_trials(trials_path))
    best = searcher.run()
    values = searcher.best_values(best)
    if not space.trained_by_gradient_descent:
        return LockedRecipe(values, 0, [], []), records
    best_epochs = [fold.best_epoch + 1 for fold in best.folds]
    epochs = max(1, int(np.floor(np.median(best_epochs) + .5)))
    rates = {(int(row['fold']), int(row['epoch'])): float(row['learning_rate'])
             for row in records if row['trial'] == best.number}
    schedule = [float(np.median([rates[fold, epoch] for fold in range(1, len(folds) + 1)]))
                for epoch in range(1, epochs + 1)]
    return LockedRecipe(values, epochs, schedule, best_epochs), records


def fit_locked(data: list[pid.Sample], samples: np.ndarray, encoder: SequenceEncoder, task: Task,
               architecture: str, recipe: LockedRecipe, device: torch.device, batch_size: int, batching: str,
               options: dict[str, Any], seed: int) -> tuple[ParrotArchitecture, list[dict[str, Any]]]:
    """Train on all of the given rows with settings that are already chosen.

    There is no validation set: the network is trained for the recipe's epochs
    and the weights of the last one are kept.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile.
    samples : np.ndarray
        Indices of the rows to train on.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        What the network predicts.
    architecture : str
        Name of the architecture.
    recipe : LockedRecipe
        The settings, from `select_recipe`.
    device : torch.device
        Where the network trains.
    batch_size : int
        Sequences per training batch.
    batching : str
        How sequences are grouped into batches.
    options : dict[str, Any]
        Further training options, such as ``training_options``.
    seed : int
        Seed of the training.

    Returns
    -------
    tuple[ParrotArchitecture, list[dict[str, Any]]]
        The trained network, and its learning rate and training loss at every
        epoch.

    Raises
    ------
    NonFiniteTrainingError
        If the loss or the weights stop being finite.
    """
    if architecture == 'conditioned_mlp_blend':
        from parrot import conditioned_blending
        if not isinstance(recipe, conditioned_blending.BlendedRecipe):
            raise ValueError('conditioned_mlp_blend needs a calibrated BlendedRecipe')
        return conditioned_blending.fit_locked(data, samples, encoder, task, recipe, device, batch_size, batching,
                                               options, seed)
    set_random_seed(seed)
    values = dict(recipe.values)
    rate = float(values.pop(train_network.LEARNING_RATE.name, train_network.LEARNING_RATE.default))
    network = build_network(architecture, len(encoder), task, values).to(device)
    loader = data_loader(data, samples, encoder, task, batch_size, batching, True)
    if not network.trained_by_gradient_descent:
        network.fit(loader)
        network.eval()
        return network, []
    policy = options.get('training_options', TrainingOptions())
    network.prepare_training(loader)
    optimizer = policy.build_optimizer(network, rate)
    criterion = train_network.build_loss_criterion(task)
    epoch_options: dict[str, Any] = {key: options[key] for key in ('gradient_clip_norm', 'check_finite_gradients')
                                    if key in options}
    epoch_options['check_optimizer_state'] = True
    if policy.equal_protein_weighting:
        epoch_options['equal_protein_weighting'] = True
    if policy.amp != 'off':
        epoch_options['precision'] = TrainingPrecision(policy.amp, device)
    history = []
    for epoch, locked_rate in enumerate(recipe.learning_rates, start=1):
        for group in optimizer.param_groups:
            group['lr'] = locked_rate
        loss, count = train_network.train_epoch(network, loader, task, criterion, optimizer, device, **epoch_options)
        if not np.isfinite(loss) or not finite_tensors(network.state_dict()):
            raise train_network.NonFiniteTrainingError('Nonfinite locked-refit loss or model state')
        history.append(dict(epoch=epoch, learning_rate=locked_rate, training_loss=loss, training_rows=count))
    network.eval()
    return network, history
