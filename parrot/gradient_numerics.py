"""Stable opt-in gradient checks without changing parameter or gradient dtypes."""

from collections.abc import Iterable

import torch
from torch import nn


@torch.no_grad()
def stable_total_norm(gradients: list[torch.Tensor], initial_norm: torch.Tensor | None = None
                      ) -> torch.Tensor:
    """Norm of all gradients together, also when its square overflows float32.

    The usual calculation is kept unless it overflows. The norm is then computed
    in float64 or, on MPS, which has no float64, by dividing the gradients by
    their largest value first.

    Parameters
    ----------
    gradients : list[torch.Tensor]
        The gradients.
    initial_norm : torch.Tensor or None
        Their norm, if it was already computed the usual way.

    Returns
    -------
    torch.Tensor
        The norm, as one number. It is NaN or infinite only if a gradient itself
        holds such a value (or the norm is too large for float64).
    """
    norm = nn.utils.get_total_norm(gradients) if initial_norm is None else initial_norm
    if bool(torch.isfinite(norm)) or any(not bool(torch.isfinite(g).all()) for g in gradients):
        return norm
    if not gradients:
        return norm
    if gradients[0].device.type != 'mps':
        norms = [torch.linalg.vector_norm(g, dtype=torch.float64) for g in gradients]
        return torch.linalg.vector_norm(torch.stack(norms))
    maximum = max(float(g.abs().max()) for g in gradients if g.numel())
    if maximum == 0:
        return torch.tensor(0., dtype=torch.float64)
    scaled = [torch.linalg.vector_norm(g / maximum) for g in gradients]
    value = maximum * float(torch.linalg.vector_norm(torch.stack(scaled)))
    return torch.tensor(value, dtype=torch.float64)


@torch.no_grad()
def clip_with_norm(parameters: Iterable[nn.Parameter], max_norm: float, norm: torch.Tensor) -> None:
    """Scale gradients down in place so that their norm is at most `max_norm`.

    Parameters
    ----------
    parameters : Iterable[nn.Parameter]
        The parameters whose gradients are clipped.
    max_norm : float
        The largest norm allowed.
    norm : torch.Tensor
        The gradients' norm, from `stable_total_norm` (on MPS, it may be a
        float64 number on the CPU).
    """
    parameters = list(parameters)
    coefficient = min(1., max_norm / (float(norm) + 1e-6)) if norm.dtype == torch.float64 else None
    if parameters and coefficient is not None and (parameters[0].device.type == 'mps'
                                                   or coefficient < torch.finfo(parameters[0].dtype).tiny):
        # Two factors avoid underflow of a tiny multiplier on accelerators that
        # flush subnormal float32 values to zero. Intermediate values stay <= 1.
        gradients = [p.grad for p in parameters if p.grad is not None]
        maximum = max(float(g.abs().max()) for g in gradients if g.numel())
        if coefficient == 1. or maximum == 0:
            return
        target_scaled_norm = max_norm / (float(norm) / maximum)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(maximum).mul_(target_scaled_norm)
    else:
        nn.utils.clip_grads_with_norm_(parameters, max_norm, norm)
