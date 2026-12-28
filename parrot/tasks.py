"""
Description of the machine-learning task a PARROT network is trained for.

Every PARROT network maps a protein sequence to a single value
(sequence-mapped data), to one value per residue (residue-mapped data), or to a
matrix of values with one row per residue (matrix data; see parrot.matrices),
and each value is either a class label (classification) or a real number
(regression). Regression values on sequences or residues can also come with an
uncertainty: the standard deviation (SD) of each value's measurement error (see
parrot/uncertainties.py). A Task bundles these choices so that the rest of the
code can pass around one object instead of separate datatype / problem-type /
number-of-classes arguments.

This module also holds the conventions for missing labels, which every part of
PARROT that reads or scores data shares.

.............................................................................
idptools-parrot was developed by the Holehouse lab
     Original release ---- 2020

Question/comments/concerns? Raise an issue on github:
https://github.com/idptools/parrot

Licensed under the MIT license.
"""

import math
import numbers
import re
from dataclasses import dataclass
from typing import Any

# The supported data formats: one value per sequence, one value per residue, or a matrix of values per
# sequence with one row per residue
VALID_DATATYPES = ('sequence', 'residues', 'matrix')

# Text used in datafiles for a value that is missing (e.g. a residue not observed in a structure). Any
# capitalisation is accepted.
MISSING_LABEL_TEXT = 'nan'

# Separates a value from its uncertainty (SD) in a datafile token, e.g. '3.21,0.15' (with --uncertainties)
UNCERTAINTY_SEPARATOR = ','

# Class label given to padded positions and to missing labels in residue and matrix classification data. This
# matches the default ignore_index of torch.nn.CrossEntropyLoss, so these positions never contribute to the loss.
IGNORED_CLASS_LABEL = -100


@dataclass(frozen=True)
class Task:
    """The machine-learning task a network is trained for.

    Parameters
    ----------
    datatype : str
        'sequence' if there is one value per sequence, 'residues' if there is
        one value per residue, or 'matrix' if there is a matrix of values per
        sequence, with one row per residue.
    num_classes : int
        Number of classes for a classification task, or 1 for a regression task.
    width : int or None, optional
        'matrix' tasks only: the number of columns of each sequence's matrix.
        None (the default) means one column per residue, i.e. a square map of
        every pair of residues (such as a contact map); an integer N means N
        columns for every sequence (such as N ordered bins or time points).
    symmetric : bool, optional
        Square matrix tasks only: True if every map is symmetric (the value for
        residues i and j is the value for j and i, as in a contact map). Each
        pair is then counted once in the loss, and networks predict symmetric maps.
    uncertainties : bool, optional
        Sequence and residue regression only: True if every value comes with
        the standard deviation of its measurement error, which training takes
        into account (see parrot/uncertainties.py).
    regression_loss : str, optional
        'auto' (default: MAE for sequence, MSE for residue/matrix), 'mae',
        'mse' or 'huber'. Explicit choices are incompatible with classification
        and uncertainties. Saved with the task so evaluation uses the same loss.
    huber_delta : float, optional
        Positive finite Huber transition in target units (default 1).
    target_names : tuple of two str or None, optional
        Explicitly opt into paired sequence regression. The conditioned_mlp
        architecture predicts the second target conditioned on the first.
        Both measurements must be present; normalized MSE is used.

    Raises
    ------
    ValueError
        If `datatype` is not one of VALID_DATATYPES, `num_classes` is not a
        positive integer, `width` is given for a task that is not 'matrix' or
        is not a positive integer, `symmetric` is set for a task that is not
        a square matrix task, `uncertainties` is set for a task that is not
        sequence or residue regression, `target_names` is not two different
        names or is given for a task that is not sequence regression without
        uncertainties, `regression_loss` is unknown or does not apply to the
        task, or `huber_delta` is not positive and finite or is set for
        another loss.
    """

    datatype: str
    num_classes: int
    width: int | None = None
    symmetric: bool = False
    uncertainties: bool = False
    regression_loss: str = 'auto'
    huber_delta: float = 1.0
    target_names: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        """Check the settings, raising ValueError as described above, and store them as plain Python types."""
        if self.datatype not in VALID_DATATYPES:
            raise ValueError(f"Invalid datatype '{self.datatype}': must be one of {', '.join(VALID_DATATYPES)}")

        if (isinstance(self.num_classes, bool) or not isinstance(self.num_classes, numbers.Integral)
                or self.num_classes < 1):
            raise ValueError(f'The number of classes must be a positive integer (1 for regression), got '
                             f'{self.num_classes!r}')
        # Store a plain int even if given a NumPy integer (e.g. read from an array's shape)
        object.__setattr__(self, 'num_classes', int(self.num_classes))

        if self.target_names is not None:
            if not isinstance(self.target_names, (tuple, list)):
                raise ValueError('Two distinct target names are required')
            names = tuple(self.target_names)
            if (len(names) != 2
                    or any(not isinstance(name, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) is None
                           for name in names) or len({name.casefold() for name in names}) != 2):
                raise ValueError('Two distinct target names are required (letters, digits and underscores; '
                                 'start with a letter)')
            object.__setattr__(self, 'target_names', names)
            if self.datatype != 'sequence' or self.num_classes != 1 or self.uncertainties:
                raise ValueError('Two targets require sequence regression without uncertainties')
            if self.regression_loss not in ('auto', 'mse'):
                raise ValueError('Two-target regression uses training-scale-normalized MSE only')

        if self.width is not None:
            if self.datatype != 'matrix':
                raise ValueError(f"Only 'matrix' tasks have a width, not '{self.datatype}' tasks")
            if isinstance(self.width, bool) or not isinstance(self.width, numbers.Integral) or self.width < 1:
                raise ValueError(f'The width of a matrix task must be a positive integer, got {self.width!r}')
            object.__setattr__(self, 'width', int(self.width))

        if self.symmetric and not self.is_square:
            raise ValueError('Only square matrix tasks (one column per residue) can be symmetric')

        if self.uncertainties and (self.is_classification or self.is_matrix):
            raise ValueError('Uncertainties apply to sequence and residue regression only, not to classification or '
                             'matrix data')
        if self.regression_loss not in ('auto', 'mae', 'mse', 'huber'):
            raise ValueError('Regression loss must be auto, mae, mse or huber')
        if self.regression_loss != 'auto' and (self.is_classification or self.uncertainties):
            raise ValueError('A regression loss cannot be chosen for classification or --uncertainties '
                             '(which uses Gaussian negative log-likelihood)')
        if isinstance(self.huber_delta, bool) or not math.isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError('Huber delta must be positive and finite')
        if self.huber_delta != 1.0 and self.regression_loss != 'huber':
            raise ValueError('Huber delta only applies to the huber regression loss')

        # Store plain types even if given NumPy's, which a saved network could not be loaded with
        for name, plain_type in (('datatype', str), ('regression_loss', str), ('huber_delta', float),
                                 ('symmetric', bool), ('uncertainties', bool)):
            object.__setattr__(self, name, plain_type(getattr(self, name)))

    @property
    def loss_name(self) -> str:
        """Effective regression loss, retaining the original datatype-dependent defaults."""
        if self.regression_loss != 'auto':
            return self.regression_loss
        return 'mse' if self.per_residue or self.is_matrix or self.is_dual_target else 'mae'

    @property
    def is_dual_target(self) -> bool:
        """Two jointly trained continuous sequence targets, explicitly opted into by their names."""
        return self.target_names is not None

    @property
    def num_outputs(self) -> int:
        """Regression target count or classification logit count."""
        return 2 if self.is_dual_target else self.num_classes

    @property
    def is_classification(self) -> bool:
        """True for classification tasks (more than one class)."""
        return self.num_classes > 1

    @property
    def problem_type(self) -> str:
        """'classification' or 'regression'."""
        if self.is_classification:
            return 'classification'
        return 'regression'

    @property
    def per_residue(self) -> bool:
        """True if the network predicts a value for every residue."""
        return self.datatype == 'residues'

    @property
    def is_matrix(self) -> bool:
        """True if the network predicts a matrix of values for every sequence (see parrot.matrices)."""
        return self.datatype == 'matrix'

    @property
    def is_square(self) -> bool:
        """True for a matrix task with one column per residue (a map of every pair of residues)."""
        return self.is_matrix and self.width is None

    def to_config(self) -> dict[str, Any]:
        """Return a plain dictionary describing this task (used when saving networks)."""
        config: dict[str, Any] = {'datatype': self.datatype, 'num_classes': self.num_classes}
        if self.target_names is not None:
            config['target_names'] = list(self.target_names)
        if self.is_matrix:
            config['width'] = self.width
            config['symmetric'] = self.symmetric
        # Only recorded when set, so networks trained without uncertainties are saved exactly as before
        if self.uncertainties:
            config['uncertainties'] = True
        if self.regression_loss != 'auto':
            config['regression_loss'] = self.regression_loss
            if self.regression_loss == 'huber':
                config['huber_delta'] = self.huber_delta
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> 'Task':
        """Rebuild a Task from the dictionary written by to_config()."""
        return cls(datatype=config['datatype'], num_classes=int(config['num_classes']), width=config.get('width'),
                   symmetric=bool(config.get('symmetric', False)),
                   uncertainties=bool(config.get('uncertainties', False)),
                   regression_loss=config.get('regression_loss', 'auto'), huber_delta=config.get('huber_delta', 1.0),
                   target_names=config.get('target_names'))
