"""RBF kernel ridge components for the optional conditioned neural/kernel architecture.

All fitting uses float64 on CPU. State contains only tensors and primitive
values, so it can travel in the normal weights-only PARROT checkpoint.
"""

from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
import torch


def check_targets(y: np.ndarray, link: str) -> None:
    """Refuse target values the kernel models cannot be fitted to.

    Parameters
    ----------
    y : np.ndarray
        Target values, shape ``[sequences, 2]``, in the units of the datafile.
    link : str
        ``'identity'``, or ``'logit'`` for targets that are fractions.

    Raises
    ------
    ValueError
        If `link` is neither of these, `y` does not hold two finite values per
        sequence, or the link is ``'logit'`` and a value lies outside [0, 1].
    """
    if link not in ('identity', 'logit'):
        raise ValueError('Kernel target link must be identity or logit')
    if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
        raise ValueError('Kernels require two finite target values per sequence')
    if link == 'logit' and ((y < 0) | (y > 1)).any():
        raise ValueError('The logit kernel link requires both targets to be fractions in [0,1]')


def linked_targets(y: np.ndarray, link: str) -> np.ndarray:
    """Transform target values to the scale the kernel models are fitted on.

    Parameters
    ----------
    y : np.ndarray
        Target values, shape ``[sequences, 2]``, in the units of the datafile.
    link : str
        ``'identity'`` leaves them as they are; ``'logit'`` takes the log odds of
        fractions, each moved 0.001 away from 0 and 1 so that both stay finite.

    Returns
    -------
    np.ndarray
        The transformed values, shape ``[sequences, 2]``.
    """
    check_targets(y, link)
    if link == 'logit':
        return np.log(y + .001) - np.log(1.001 - y)
    return y


def inverse_targets(values: np.ndarray, link: str) -> np.ndarray:
    """Undo `linked_targets`: turn kernel predictions into the datafile's units.

    Parameters
    ----------
    values : np.ndarray
        Predictions on the scale of `linked_targets`, of any shape.
    link : str
        The link the kernels were fitted with, ``'identity'`` or ``'logit'``.

    Returns
    -------
    np.ndarray
        The predictions in target units; for ``'logit'``, limited to [0, 1].
    """
    if link == 'logit':
        return np.clip(1.002 * expit(values) - .001, 0, 1)
    return values


def standardize_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale every feature to a mean of 0 and a standard deviation of 1.

    Parameters
    ----------
    x : np.ndarray
        Features, shape ``[sequences, features]``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        The standardized features, and the mean and standard deviation of each
        feature. A feature that does not vary is only centered (its standard
        deviation is given as 1).

    Raises
    ------
    ValueError
        If `x` is not a matrix, has no rows, or holds a value that is not finite.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Kernel features must be a nonempty finite matrix')
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    return (x-mean)/scale, mean, scale


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances between two sets of features, divided by the number of features.

    Dividing by the number of features matches the solubility predictor's RBF
    convention, and lets one gamma suit encodings of different widths.

    Parameters
    ----------
    a, b : np.ndarray
        Standardized features, shapes ``[n, features]`` and ``[m, features]``.

    Returns
    -------
    np.ndarray
        The distance of every row of `a` to every row of `b`, shape ``[n, m]``.
    """
    return np.maximum(np.einsum('ij,ij->i', a, a)[:, None] + np.einsum('ij,ij->i', b, b)[None, :]
                      - 2 * a @ b.T, 0.) / a.shape[1]


def solve_coefficients(distances: np.ndarray, standardized_y: np.ndarray, alpha: float,
                       gamma: float) -> np.ndarray:
    """Solve the kernel ridge regression ``(exp(-gamma * distances) + alpha * I) c = y``.

    Parameters
    ----------
    distances : np.ndarray
        `squared_distances` of the training sequences to each other, shape
        ``[sequences, sequences]``.
    standardized_y : np.ndarray
        Standardized (and linked) targets, shape ``[sequences, 2]``.
    alpha : float
        Ridge penalty. Positive.
    gamma : float
        How fast the RBF kernel decays with squared distance. Positive.

    Returns
    -------
    np.ndarray
        The coefficients ``c`` of the training sequences, shape ``[sequences, 2]``.

    Raises
    ------
    ValueError
        If `alpha` or `gamma` is not positive and finite.
    """
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Kernel alpha and gamma must be positive and finite')
    matrix = np.exp(-gamma * distances)
    matrix.flat[::len(matrix)+1] += alpha
    return cho_solve(cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False),
                     standardized_y, check_finite=False)


def candidate_grid(alpha: float, gamma: float, search: bool) -> list[tuple[float, float]]:
    """List the pairs of kernel settings to compare.

    Parameters
    ----------
    alpha, gamma : float
        The ridge penalty and RBF gamma at the center of the grid.
    search : bool
        Whether to also try 0.1 and 10 times each value; if False, only the given
        pair is used.

    Returns
    -------
    list[tuple[float, float]]
        Pairs of alpha and gamma. The given pair comes first, so that it is kept
        if the kernels tie (e.g. when the neural network alone is best).
    """
    default = (alpha, gamma)
    if not search:
        return [default]
    return [default] + [(alpha*a, gamma*g) for a in (.1, 1., 10.) for g in (.1, 1., 10.)
                        if (alpha*a, gamma*g) != default]


def fold_predictions(x_train: np.ndarray, y_train: np.ndarray, x_held: np.ndarray,
                      candidates: list[tuple[float, float]], link: str) -> list[np.ndarray]:
    """Fit every candidate kernel on one fold's training rows and predict its held-out rows.

    Feature and target statistics come from the training rows only, never the
    held-out ones.

    Parameters
    ----------
    x_train : np.ndarray
        Features of the training rows, shape ``[training rows, features]``.
    y_train : np.ndarray
        Their target values, shape ``[training rows, 2]``.
    x_held : np.ndarray
        Features of the held-out rows, shape ``[held-out rows, features]``.
    candidates : list[tuple[float, float]]
        Pairs of alpha and gamma, from `candidate_grid`.
    link : str
        ``'identity'`` or ``'logit'`` (see `linked_targets`).

    Returns
    -------
    list[np.ndarray]
        For each candidate, predictions of the held-out rows in target units,
        shape ``[held-out rows, 2]``.
    """
    reference, mean, scale = standardize_features(x_train)
    transformed = linked_targets(np.asarray(y_train, dtype=float), link)
    center, spread = transformed.mean(0), np.maximum(transformed.std(0), 1e-6)
    standardized = (transformed-center)/spread
    train_dist = squared_distances(reference, reference)
    held_dist = squared_distances((x_held-mean)/scale, reference)
    result = []
    for alpha, gamma in candidates:
        coefficients = solve_coefficients(train_dist, standardized, alpha, gamma)
        result.append(inverse_targets(np.exp(-gamma*held_dist) @ coefficients * spread + center, link))
    return result


def select_weights(y: np.ndarray, neural: np.ndarray, kernels: list[np.ndarray],
                    candidates: list[tuple[float, float]]) -> list[dict[str, float]]:
    """Choose each target's kernel, and how much the neural network counts in its blend.

    For every candidate kernel, the weight of the neural network (0 to 1) that
    gives the lowest mean squared error on the held-out rows is found exactly.
    A weight of 1 is the neural network alone.

    Parameters
    ----------
    y : np.ndarray
        Measured values of the held-out rows of all folds, shape ``[rows, 2]``.
    neural : np.ndarray
        The neural network's predictions of these rows, shape ``[rows, 2]``.
    kernels : list[np.ndarray]
        For each candidate, the kernel's predictions, shape ``[rows, 2]``.
    candidates : list[tuple[float, float]]
        Pairs of alpha and gamma, in the order of `kernels`.

    Returns
    -------
    list[dict[str, float]]
        For each of the two targets, the chosen ``alpha``, ``gamma`` and
        ``neural_weight``, with the blend's held-out mean squared error
        (``calibration_mse``, in squared target units).

    Raises
    ------
    ValueError
        If there are no rows, or predictions are missing or not finite.
    """
    if not len(y) or neural.shape != y.shape or not np.isfinite(neural).all():
        raise ValueError('Blend calibration needs finite held-out neural predictions for both targets')
    chosen = []
    for target in range(2):
        best: dict[str, float] | None = None
        for predicted, (alpha, gamma) in zip(kernels, candidates, strict=True):
            if predicted.shape != y.shape or not np.isfinite(predicted).all():
                raise ValueError('Blend calibration needs finite held-out kernel predictions')
            difference = neural[:, target] - predicted[:, target]
            denominator = float(difference @ difference)
            weight = (float(np.clip(difference @ (y[:, target]-predicted[:, target]) / denominator, 0, 1))
                      if denominator > 1e-20 else 1.)
            mixed = weight*neural[:, target] + (1-weight)*predicted[:, target]
            score = float(np.mean((mixed-y[:, target])**2))
            if best is None or score < best['calibration_mse'] - 1e-14:
                best = dict(alpha=alpha, gamma=gamma, neural_weight=weight, calibration_mse=score)
        assert best is not None
        chosen.append(best)
    return chosen


def fit_state(x: np.ndarray, y: np.ndarray, choices: list[dict[str, float]], link: str) -> dict[str, Any]:
    """Fit the chosen kernel of each target on every row.

    Parameters
    ----------
    x : np.ndarray
        Features of the training rows, shape ``[rows, features]``.
    y : np.ndarray
        Their target values, shape ``[rows, 2]``.
    choices : list[dict[str, float]]
        For each target, its ``alpha``, ``gamma`` and ``neural_weight``, as from
        `select_weights`.
    link : str
        ``'identity'`` or ``'logit'`` (see `linked_targets`).

    Returns
    -------
    dict[str, Any]
        Everything `predict_state` needs, as float64 tensors, text and numbers.
        It includes the features of every training row, so its size grows with
        the training set.

    Raises
    ------
    ValueError
        If `choices` does not give a weight from 0 to 1 for each target, or the
        features or targets cannot be fitted.
    """
    if len(choices) != 2 or any(not 0 <= choice['neural_weight'] <= 1 for choice in choices):
        raise ValueError('A fitted blend needs one valid kernel/weight choice per target')
    reference, mean, scale = standardize_features(x)
    transformed = linked_targets(np.asarray(y, dtype=float), link)
    center, spread = transformed.mean(0), np.maximum(transformed.std(0), 1e-6)
    distances = squared_distances(reference, reference)
    coefficients = np.empty_like(transformed)
    # Reuse each factorization across the two responses when they choose the same kernel.
    solutions: dict[tuple[float, float], np.ndarray] = {}
    for target, choice in enumerate(choices):
        key = (choice['alpha'], choice['gamma'])
        if key not in solutions:
            solutions[key] = solve_coefficients(distances, (transformed-center)/spread, *key)
        coefficients[:, target] = solutions[key][:, target]
    state: dict[str, Any] = dict(version=1, link=link, choices=choices)
    for name, value in dict(reference=reference, feature_mean=mean, feature_scale=scale,
                            coefficients=coefficients, target_center=center, target_scale=spread,
                            neural_weights=np.asarray([c['neural_weight'] for c in choices]),
                            gamma=np.asarray([c['gamma'] for c in choices])).items():
        state[name] = torch.from_numpy(np.array(value, dtype=np.float64, copy=True))
    validate_state(state, x.shape[1])
    return state


def validate_state(state: dict[str, Any], width: int) -> None:
    """Check a kernel state, such as one read from a network file, before using it.

    Parameters
    ----------
    state : dict[str, Any]
        A state in the form `fit_state` returns.
    width : int
        Number of features the network computes per sequence.

    Raises
    ------
    ValueError
        If an entry is missing, or has the wrong shape or impossible values.
    """
    if state.get('version') != 1 or state.get('link') not in ('identity', 'logit'):
        raise ValueError('Invalid conditioned-kernel state version or link')
    reference = state.get('reference')
    if not isinstance(reference, torch.Tensor) or reference.ndim != 2 or reference.shape[1] != width:
        raise ValueError('Kernel reference features do not match this architecture')
    count = len(reference)
    shapes = dict(reference=(count, width), coefficients=(count, 2), feature_mean=(width,), feature_scale=(width,),
                  target_center=(2,), target_scale=(2,), neural_weights=(2,), gamma=(2,))
    if count < 1:
        raise ValueError('A fitted kernel needs at least one training reference')
    for name, shape in shapes.items():
        value = state.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not bool(torch.isfinite(value).all()):
            raise ValueError(f'Invalid saved kernel array: {name}')
        if name in ('feature_scale', 'target_scale', 'gamma') and bool((value <= 0).any()):
            raise ValueError(f'Kernel {name} must be positive')
    if bool(((state['neural_weights'] < 0) | (state['neural_weights'] > 1)).any()):
        raise ValueError('Neural blend weights must be in [0,1]')


def predict_state(state: dict[str, Any], x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Predict sequences with fitted kernels.

    Parameters
    ----------
    state : dict[str, Any]
        The fitted kernels, from `fit_state`.
    x : np.ndarray
        Features of the sequences, shape ``[sequences, features]``.
    batch_size : int
        Sequences compared with the training rows at a time, which limits the
        memory used.

    Returns
    -------
    np.ndarray
        The kernels' predictions in target units, shape ``[sequences, 2]``, not
        yet blended with the neural network's.
    """
    def array(key: str) -> np.ndarray:
        return state[key].detach().cpu().numpy()
    reference = array('reference')
    query = (np.asarray(x, dtype=float)-array('feature_mean'))/array('feature_scale')
    coefficients, gamma = array('coefficients'), array('gamma')
    chunks = []
    for start in range(0, len(query), batch_size):
        distance = squared_distances(query[start:start+batch_size], reference)
        output = np.column_stack([np.exp(-gamma[j]*distance) @ coefficients[:, j] for j in range(2)])
        chunks.append(inverse_targets(output*array('target_scale')+array('target_center'), state['link']))
    return np.concatenate(chunks) if chunks else np.empty((0, 2))
