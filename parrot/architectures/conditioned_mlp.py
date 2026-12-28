"""Joint sequence regression with a second head conditioned on the first prediction."""

from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from parrot.architectures.base import ParrotArchitecture
from parrot.architectures.hyperparameters import HyperParameter
from parrot.architectures.layers import padding_mask, resolve_lengths
from parrot.architectures.registry import register_architecture
from parrot.tasks import Task


@register_architecture
class ConditionedMLP(ParrotArchitecture):
    """Mean/std/log-length pooling, shared MLP, and two coupled regression heads.

    Both heads contribute equally to training-scale-normalized MSE. The second
    head receives the predicted standardized first target, with gradients kept
    through that prediction. Measured targets are never inputs to either head.
    Encodings are frozen, as for PARROT's other architectures.
    """

    name = 'conditioned_mlp'
    description = 'two-target sequence regression: shared MLP with a conditioned second head'
    supported_datatypes = ('sequence',)
    supports_uncertainties = False
    supports_dual_targets = True
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor
    target_mean: torch.Tensor
    target_scale: torch.Tensor
    preprocessing_fitted: torch.Tensor
    hyperparameters = (
        HyperParameter('hidden_size', int, default=32, help='width of the shared trunk and second head',
                       minimum=1, search_range=(8, 128)),
        HyperParameter('dropout', float, default=0.2, help='dropout probability', minimum=0, maximum=1,
                       exclusive_maximum=True, search_range=(0, 0.5)),
        HyperParameter('target_scale_floor', float, default=0.01,
                       help='minimum training target SD, in target units', minimum=0,
                       exclusive_minimum=True),
    )

    def __init__(self, input_size: int, task: Task, hidden_size: int = 32, dropout: float = 0.2,
                 target_scale_floor: float = 0.01) -> None:
        super().__init__(input_size, task, dict(hidden_size=hidden_size, dropout=dropout,
                                               target_scale_floor=target_scale_floor))
        if not task.is_dual_target:
            raise ValueError('conditioned_mlp requires two-target sequence regression (give target_names)')
        self.target_scale_floor = target_scale_floor
        width = 2 * input_size + 1
        self.register_buffer('feature_mean', torch.zeros(width))
        self.register_buffer('feature_scale', torch.ones(width))
        self.register_buffer('target_mean', torch.zeros(2))
        self.register_buffer('target_scale', torch.ones(2))
        self.register_buffer('preprocessing_fitted', torch.tensor(False))
        self.trunk = nn.Sequential(nn.Linear(width, hidden_size), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden_size, hidden_size), nn.GELU())
        self.first_head = nn.Linear(hidden_size, 1)
        self.second_head = nn.Sequential(nn.Linear(hidden_size + 1, hidden_size), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(hidden_size, 1))
        nn.init.zeros_(self.first_head.bias)
        nn.init.zeros_(cast(nn.Linear, self.second_head[-1]).bias)

    def pooled_features(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Summarize each sequence's encoding as a vector of fixed length.

        Parameters
        ----------
        x : torch.Tensor
            Encoded sequences, shape ``[batch, length, input_size]``.
        lengths : torch.Tensor or None
            Length of each sequence; None if none of them is padded.

        Returns
        -------
        torch.Tensor
            The mean and standard deviation of each encoding value along the
            sequence and the log of its length, shape ``[batch, 2 * input_size + 1]``.
        """
        lengths = resolve_lengths(x, lengths)
        mask = padding_mask(lengths, x.shape[1]).unsqueeze(-1)
        clean = x.masked_fill(~mask, 0)
        count = lengths.to(x.dtype).unsqueeze(-1)
        mean = clean.sum(1) / count
        variance = (x - mean.unsqueeze(1)).masked_fill(~mask, 0).square().sum(1) / count
        return torch.cat((mean, variance.sqrt(), count.log()), dim=1)

    @torch.no_grad()
    def prepare_training(self, loader: DataLoader[Any]) -> None:
        """Fit the scaling of features and targets on the training set, once.

        Parameters
        ----------
        loader : DataLoader
            Batches of the training set.

        Raises
        ------
        ValueError
            If the training set is empty, or its encodings or targets are not finite
            or too large for float32.
        """
        if bool(self.preprocessing_fitted):
            return
        # Merge batch moments in float64 on CPU: bounded memory and no validation/test statistics.
        count = 0
        mean = torch.zeros(2 * self.input_size + 3, dtype=torch.float64)
        m2 = torch.zeros_like(mean)
        for batch in loader:
            features = self.pooled_features(batch.vectors.to(device='cpu', dtype=torch.float64), batch.lengths)
            values = torch.cat((features, batch.targets.to(device='cpu', dtype=torch.float64)), dim=1)
            if values.shape[1] != len(mean) or not bool(torch.isfinite(values).all()):
                raise ValueError('conditioned_mlp needs finite encodings and two finite targets per sequence')
            size = len(values)
            delta = values.mean(0) - mean
            total = count + size
            m2 += ((values - values.mean(0)).square().sum(0) + delta.square() * (count * size / total))
            mean += delta * (size / total)
            count = total
        if count == 0:
            raise ValueError('Cannot fit conditioned_mlp preprocessing on an empty training set')
        scale = (m2 / count).clamp_min(0).sqrt()
        stats = dict(feature_mean=mean[:-2], feature_scale=torch.where(scale[:-2] > 1e-8, scale[:-2], 1.),
                     target_mean=mean[-2:], target_scale=scale[-2:].clamp_min(self.target_scale_floor))
        for name, value in stats.items():
            buffer = getattr(self, name)
            converted = value.to(buffer)
            if not bool(torch.isfinite(converted).all()) or ('scale' in name and bool((converted <= 0).any())):
                raise ValueError('conditioned_mlp preprocessing exceeds float32 range')
            buffer.copy_(converted)
        self.preprocessing_fitted.fill_(True)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if not bool(self.preprocessing_fitted):
            raise ValueError('Fit conditioned_mlp preprocessing on the training loader before prediction')
        features = self.pooled_features(x, lengths)
        return self.predict_pooled(features)

    def predict_pooled(self, features: torch.Tensor) -> torch.Tensor:
        """Predict from features that `pooled_features` has already computed.

        Parameters
        ----------
        features : torch.Tensor
            Features of each sequence, shape ``[batch, 2 * input_size + 1]``.

        Returns
        -------
        torch.Tensor
            The two predicted values, in target units, shape ``[batch, 2]``.

        Raises
        ------
        ValueError
            If `prepare_training` has not run.
        """
        if not bool(self.preprocessing_fitted):
            raise ValueError('Fit conditioned_mlp preprocessing on the training loader before prediction')
        hidden = self.trunk((features - self.feature_mean) / self.feature_scale)
        first = self.first_head(hidden)
        second = self.second_head(torch.cat((hidden, first), dim=1))
        return torch.cat((first, second), dim=1) * self.target_scale + self.target_mean
