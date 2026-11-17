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
    if link not in ('identity', 'logit'):
        raise ValueError('Kernel target link must be identity or logit')
    if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
        raise ValueError('Kernels require two finite target values per sequence')
    if link == 'logit' and ((y < 0) | (y > 1)).any():
        raise ValueError('The logit kernel link requires both targets to be fractions in [0,1]')


def linked_targets(y: np.ndarray, link: str) -> np.ndarray:
    check_targets(y, link)
    if link == 'logit':
        return np.log(y + .001) - np.log(1.001 - y)
    return y


def inverse_targets(values: np.ndarray, link: str) -> np.ndarray:
    if link == 'logit':
        return np.clip(1.002 * expit(values) - .001, 0, 1)
    return values


def standardize_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Kernel features must be a nonempty finite matrix')
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    return (x-mean)/scale, mean, scale


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distance divided by feature width, matching the solubility predictor's RBF convention."""
    return np.maximum(np.einsum('ij,ij->i', a, a)[:, None] + np.einsum('ij,ij->i', b, b)[None, :]
                      - 2 * a @ b.T, 0.) / a.shape[1]


def solve_coefficients(distances: np.ndarray, standardized_y: np.ndarray, alpha: float,
                       gamma: float) -> np.ndarray:
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Kernel alpha and gamma must be positive and finite')
    matrix = np.exp(-gamma * distances)
    matrix.flat[::len(matrix)+1] += alpha
    return cho_solve(cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False),
                     standardized_y, check_finite=False)


def candidate_grid(alpha: float, gamma: float, search: bool) -> list[tuple[float, float]]:
    """Default first, so a tie with a pure neural prediction retains the supplied kernel settings."""
    default = (alpha, gamma)
    if not search:
        return [default]
    return [default] + [(alpha*a, gamma*g) for a in (.1, 1., 10.) for g in (.1, 1., 10.)
                        if (alpha*a, gamma*g) != default]


def fold_predictions(x_train: np.ndarray, y_train: np.ndarray, x_held: np.ndarray,
                      candidates: list[tuple[float, float]], link: str) -> list[np.ndarray]:
    """Fit feature and target statistics on this fold's training rows, never its held-out rows."""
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
    """Choose each target's kernel and convex mixture by held-out MSE, including neural-only as an endpoint."""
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
