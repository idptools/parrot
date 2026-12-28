"""Opt-in staged neural/kernel blending for paired sequence regression."""
from typing import Any

import torch
from torch.utils.data import DataLoader

from parrot import conditioned_kernels as kernels
from parrot.architectures.base import ParrotArchitecture
from parrot.architectures.conditioned_mlp import ConditionedMLP
from parrot.architectures.hyperparameters import HyperParameter
from parrot.architectures.registry import register_architecture
from parrot.tasks import Task


KERNEL_PARAMETER_NAMES = ('kernel_alpha', 'kernel_gamma', 'kernel_link', 'kernel_search')


@register_architecture
class ConditionedMLPBlend(ParrotArchitecture):
    """A `ConditionedMLP` averaged with one RBF kernel ridge model per target.

    Both models use the same features of each sequence. Each target has its own
    kernel settings and its own weight of the neural network, from 0 (kernel
    alone) to 1 (network alone). The blend is fitted in stages by
    :mod:`parrot.conditioned_blending`, not by the usual training loop, and the
    kernels always predict on the CPU, in float64.
    """

    name = 'conditioned_mlp_blend'
    description = 'paired sequence regression: conditioned neural head blended with two RBF kernel-ridge models'
    supported_datatypes = ('sequence',)
    supports_uncertainties = False
    supports_dual_targets = True
    hyperparameters = ConditionedMLP.hyperparameters + (
        HyperParameter('kernel_alpha', float, default=.1, minimum=0, exclusive_minimum=True,
                       help='ridge penalty/grid center; kernel search tries 0.1x, 1x and 10x'),
        HyperParameter('kernel_gamma', float, default=.5, minimum=0, exclusive_minimum=True,
                       help='RBF bandwidth/grid center; distance is divided by feature width'),
        HyperParameter('kernel_link', str, default='identity', choices=('identity', 'logit'),
                       help='kernel target transform; logit explicitly requires fractions in [0,1]'),
        HyperParameter('kernel_search', bool, default=True,
                       help='select a 3x3 alpha/gamma grid using inner held-out predictions; off uses exact centers'),
    )

    def __init__(self, input_size: int, task: Task, hidden_size: int = 32, dropout: float = .2,
                 target_scale_floor: float = .01, kernel_alpha: float = .1, kernel_gamma: float = .5,
                 kernel_link: str = 'identity', kernel_search: bool = True) -> None:
        super().__init__(input_size, task, dict(hidden_size=hidden_size, dropout=dropout,
            target_scale_floor=target_scale_floor, kernel_alpha=kernel_alpha, kernel_gamma=kernel_gamma,
            kernel_link=kernel_link, kernel_search=kernel_search))
        self.neural = ConditionedMLP(input_size, task, hidden_size, dropout, target_scale_floor)
        # Kept on CPU in extra state, including when the neural head moves to CUDA/MPS.
        # Only primitive values/tensors are saved; no pickled estimator is needed.
        self.kernel_state: dict[str, Any] = {}

    @property
    def target_mean(self) -> torch.Tensor:
        """Mean of each target in the training set, in target units."""
        return self.neural.target_mean

    @property
    def target_scale(self) -> torch.Tensor:
        """Standard deviation of each target in the training set (at least `target_scale_floor`)."""
        return self.neural.target_scale

    @property
    def feature_mean(self) -> torch.Tensor:
        """Mean of each feature in the training set."""
        return self.neural.feature_mean

    @property
    def target_scale_floor(self) -> float:
        """Smallest standard deviation the targets are divided by, in target units."""
        return self.neural.target_scale_floor

    def prepare_training(self, loader: DataLoader[Any]) -> None:
        """Refuse the usual training loop, which cannot fit the kernels.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError('conditioned_mlp_blend requires staged fitting: use parrot-train, parrot-optimize, '
                         'or parrot.conditioned_blending, rather than the low-level neural training loop')

    def get_extra_state(self) -> dict[str, Any]:
        """Give the fitted kernels to ``state_dict()``, so that they are saved with the network."""
        return self.kernel_state

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Load the fitted kernels of a saved network, after checking them.

        Parameters
        ----------
        state : dict[str, Any]
            The kernels, as `get_extra_state` gave them; empty if none were fitted.
        """
        if state:
            kernels.validate_state(state, 2*self.input_size+1)
        self.kernel_state = state

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if not self.kernel_state:
            raise ValueError('Fit both neural and kernel components before predicting with conditioned_mlp_blend')
        features = self.neural.pooled_features(x, lengths)
        neural = self.neural.predict_pooled(features)
        kernel = kernels.predict_state(self.kernel_state, features.detach().cpu().double().numpy())
        weights = self.kernel_state['neural_weights'].to(device=neural.device, dtype=neural.dtype)
        return weights*neural + (1-weights)*torch.as_tensor(kernel, device=neural.device, dtype=neural.dtype)
