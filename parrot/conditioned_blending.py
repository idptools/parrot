"""Staged fitting/calibration for conditioned_mlp_blend; other architectures keep their existing fit path."""
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from parrot import conditioned_kernels as kernels
from parrot import nested_cv as cv
from parrot import process_input_data as pid
from parrot.architectures import HyperParameterValue, build_network
from parrot.architectures.conditioned_mlp import ConditionedMLP
from parrot.architectures.conditioned_mlp_blend import ConditionedMLPBlend, KERNEL_PARAMETER_NAMES
from parrot.sequence_encoder import SequenceEncoder
from parrot.tasks import Task


@dataclass
class BlendedRecipe(cv.LockedRecipe):
    """The settings of a blend, chosen on inner folds, that `fit_locked` trains with.

    Attributes
    ----------
    kernel_choices : list[dict[str, float]]
        For each target, the chosen ``alpha``, ``gamma`` and ``neural_weight``.
    kernel_options : dict[str, Any]
        The kernel hyperparameters the search was given (`KERNEL_PARAMETER_NAMES`).
    calibration_folds : list[dict[str, Any]]
        The rows trained on and held out in each fold, and its seed.
    """

    kernel_choices: list[dict[str, float]]
    kernel_options: dict[str, Any]
    calibration_folds: list[dict[str, Any]]


def split_parameters(values: dict[str, HyperParameterValue]) -> tuple[dict[str, HyperParameterValue], dict[str, Any]]:
    """Separate the hyperparameters of the neural network from those of the kernels.

    Parameters
    ----------
    values : dict[str, HyperParameterValue]
        Hyperparameters of ``conditioned_mlp_blend``, by name.

    Returns
    -------
    tuple[dict[str, HyperParameterValue], dict[str, Any]]
        The neural network's hyperparameters that were given, and all of the
        kernels', with defaults for those that were not.
    """
    neural = {name: value for name, value in values.items() if name not in KERNEL_PARAMETER_NAMES}
    options = {hp.name: hp.validate(values.get(hp.name, hp.default)) for hp in ConditionedMLPBlend.hyperparameters
               if hp.name in KERNEL_PARAMETER_NAMES}
    return neural, options


@torch.no_grad()
def pooled_features(data: list[pid.Sample], samples: np.ndarray, encoder: SequenceEncoder, task: Task,
                     batch_size: int) -> np.ndarray:
    """Compute the features both models use, for the given rows and in their order.

    These are the mean and standard deviation of each encoding value along the
    sequence, and the log of its length. Nothing here is fitted, and the target
    values are not used.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile.
    samples : np.ndarray
        Indices of the rows wanted.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        The two-target task.
    batch_size : int
        Sequences encoded at a time (at most 32).

    Returns
    -------
    np.ndarray
        float64 features, shape ``[samples, 2 * encoding width + 1]``.

    Raises
    ------
    ValueError
        If a feature is not finite.
    """
    probe = build_network('conditioned_mlp', len(encoder), task)
    assert isinstance(probe, ConditionedMLP)
    loader = cv.data_loader(data, samples, encoder, task, min(batch_size, 32), 'length')
    order = [index for indices in loader.batch_sampler for index in indices]  # type: ignore[union-attr]
    features = np.empty((len(samples), 2*len(encoder)+1), dtype=np.float64)
    offset = 0
    for batch in loader:
        values = probe.pooled_features(batch.vectors.float(), batch.lengths).cpu().numpy()
        features[order[offset:offset+len(values)]] = values
        offset += len(values)
    if offset != len(samples) or not np.isfinite(features).all():
        raise ValueError('Unable to collect finite kernel features for every training row')
    return features


def targets(data: list[pid.Sample], samples: np.ndarray) -> np.ndarray:
    """Collect the two target values of the given rows.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile.
    samples : np.ndarray
        Indices of the rows wanted.

    Returns
    -------
    np.ndarray
        Target values, shape ``[samples, 2]``.
    """
    return np.asarray([data[int(index)][2] for index in samples], dtype=float)


def select_recipe(data: list[pid.Sample], folds: list[tuple[np.ndarray, np.ndarray]], encoder: SequenceEncoder,
                  task: Task, fixed: dict[str, HyperParameterValue], device: torch.device, n_trials: int,
                  max_epochs: int, min_epochs: int | None, reduction_factor: int, batch_size: int, batching: str,
                  options: dict[str, Any], seed: int, trials_path: str,
                  silent: bool) -> tuple[BlendedRecipe, list[dict[str, Any]]]:
    """Choose the neural network's settings, then each target's kernel and blend weight.

    The neural network is tuned on the folds as ``conditioned_mlp`` is. Networks
    trained with the chosen settings, and every candidate kernel, then predict
    the held-out rows of each fold, and these predictions decide the blend.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile. Rows in none of the folds are not used.
    folds : list[tuple[np.ndarray, np.ndarray]]
        Indices of the training and held-out rows of each fold.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        The two-target task.
    fixed : dict[str, HyperParameterValue]
        Hyperparameters that are not searched, including the kernels'.
    device : torch.device
        Where the neural networks train; kernels are fitted on the CPU.
    n_trials, max_epochs, min_epochs, reduction_factor : int
        Size of the hyperparameter search (see
        :class:`~parrot.hyperparameter_search.HyperparameterSearch`).
    batch_size : int
        Sequences per training batch.
    batching : str
        How sequences are grouped into batches.
    options : dict[str, Any]
        Further training options, such as ``training_options``.
    seed : int
        Seed of the search; the calibration networks use seeds derived from it.
    trials_path : str
        Where the table of trials is written.
    silent : bool
        Whether to print nothing.

    Returns
    -------
    tuple[BlendedRecipe, list[dict[str, Any]]]
        The chosen settings, and a record of every epoch of the search.
    """
    neural_fixed, kernel_options = split_parameters(fixed)
    selected_rows = np.unique(np.concatenate([np.concatenate(pair) for pair in folds]))
    kernels.check_targets(targets(data, selected_rows), kernel_options['kernel_link'])
    neural_recipe, records = cv.select_recipe(data, folds, encoder, task, 'conditioned_mlp', neural_fixed, device,
                                              n_trials, max_epochs, min_epochs, reduction_factor, batch_size,
                                              batching, options, seed, trials_path, silent)
    # Encode only the selection pool. In nested CV it excludes the outer test partition.
    pooled = np.full((len(data), 2*len(encoder)+1), np.nan)
    pooled[selected_rows] = pooled_features(data, selected_rows, encoder, task, batch_size)
    candidates = kernels.candidate_grid(kernel_options['kernel_alpha'], kernel_options['kernel_gamma'],
                                        kernel_options['kernel_search'])
    neural_predictions, held_targets = [], []
    kernel_predictions: list[list[np.ndarray]] = [[] for _ in candidates]
    calibration_folds = []
    for fold_index, (train, held) in enumerate(folds):
        calibration_seed = seed + 101 + fold_index
        model, _ = cv.fit_locked(data, train, encoder, task, 'conditioned_mlp', neural_recipe, device, batch_size,
                                 batching, options, calibration_seed)
        assert isinstance(model, ConditionedMLP)
        with torch.inference_mode():
            query = torch.as_tensor(pooled[held], device=device, dtype=torch.float32)
            neural_predictions.append(model.predict_pooled(query).cpu().numpy())
        held_targets.append(targets(data, held))
        predictions = kernels.fold_predictions(pooled[train], targets(data, train), pooled[held], candidates,
                                                kernel_options['kernel_link'])
        for destination, prediction in zip(kernel_predictions, predictions, strict=True):
            destination.append(prediction)
        calibration_folds.append(dict(train_indices=train.tolist(), held_indices=held.tolist(),
                                       neural_seed=calibration_seed))
        if not silent:
            print(f'  Blend calibration fold {fold_index+1}/{len(folds)}: '
                  f'{len(train)} training, {len(held)} held-out rows')
    choices = kernels.select_weights(np.concatenate(held_targets), np.concatenate(neural_predictions),
                                      [np.concatenate(items) for items in kernel_predictions], candidates)
    return BlendedRecipe(**asdict(neural_recipe), kernel_choices=choices, kernel_options=kernel_options,
                          calibration_folds=calibration_folds), records


def assemble(neural: ConditionedMLP, x: np.ndarray, y: np.ndarray, choices: list[dict[str, float]],
              options: dict[str, Any]) -> ConditionedMLPBlend:
    """Join a trained neural network with kernels fitted on the same rows.

    Parameters
    ----------
    neural : ConditionedMLP
        The trained neural network. Its weights are copied.
    x : np.ndarray
        Features of the training rows, from `pooled_features`.
    y : np.ndarray
        Their target values, shape ``[rows, 2]``.
    choices : list[dict[str, float]]
        For each target, its ``alpha``, ``gamma`` and ``neural_weight``.
    options : dict[str, Any]
        The kernel hyperparameters, from `split_parameters`.

    Returns
    -------
    ConditionedMLPBlend
        The blend, on the device of `neural` and ready to predict.
    """
    values = {**neural.hyperparameter_values, **options}
    wrapper = ConditionedMLPBlend(neural.input_size, neural.task, **values)
    wrapper.neural.load_state_dict(neural.state_dict())
    wrapper.kernel_state = kernels.fit_state(x, y, choices, options['kernel_link'])
    wrapper.to(next(neural.parameters()).device).eval()
    return wrapper


def fit_locked(data: list[pid.Sample], samples: np.ndarray, encoder: SequenceEncoder, task: Task,
               recipe: BlendedRecipe, device: torch.device, batch_size: int, batching: str,
               options: dict[str, Any], seed: int) -> tuple[ConditionedMLPBlend, list[dict[str, Any]]]:
    """Train a blend on all of the given rows with settings that are already chosen.

    Parameters
    ----------
    data : list[pid.Sample]
        Every row of the datafile.
    samples : np.ndarray
        Indices of the rows to train on.
    encoder : SequenceEncoder
        Turns sequences into vectors.
    task : Task
        The two-target task.
    recipe : BlendedRecipe
        The settings, from `select_recipe`.
    device : torch.device
        Where the neural network trains.
    batch_size : int
        Sequences per training batch.
    batching : str
        How sequences are grouped into batches.
    options : dict[str, Any]
        Further training options, such as ``training_options``.
    seed : int
        Seed of the neural network's training.

    Returns
    -------
    tuple[ConditionedMLPBlend, list[dict[str, Any]]]
        The fitted blend, and the neural network's training loss at every epoch.
    """
    neural_recipe = cv.LockedRecipe(recipe.values, recipe.epochs, recipe.learning_rates, recipe.inner_best_epochs)
    neural, history = cv.fit_locked(data, samples, encoder, task, 'conditioned_mlp', neural_recipe, device,
                                    batch_size, batching, options, seed)
    assert isinstance(neural, ConditionedMLP)
    # The neural component is fitted first with exactly its original seed and routine.
    # Kernel feature collection/fitting cannot alter its optimizer or checkpoint choice.
    x = pooled_features(data, samples, encoder, task, batch_size)
    return assemble(neural, x, targets(data, samples), recipe.kernel_choices, recipe.kernel_options), history
