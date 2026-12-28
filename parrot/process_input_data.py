"""
Module with functions for processing an input datafile into a PyTorch-compatible
format: reading and validating datafiles, building datasets, collating batches
and splitting data into training, validation and test sets (and
cross-validation folds).

.............................................................................
idptools-parrot was developed by the Holehouse lab
     Original release ---- 2020

Question/comments/concerns? Raise an issue on github:
https://github.com/idptools/parrot

Licensed under the MIT license.
"""

import csv
import functools
import math
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from parrot import parrot_exceptions
from parrot.encode_sequence import OneHotEncoder
from parrot.matrices import data as matrix_data
from parrot.sequence_encoder import SequenceEncoder

# Other modules (e.g. tools/preproc.py) also read MISSING_LABEL_TEXT and UNCERTAINTY_SEPARATOR from here
from parrot.tasks import (IGNORED_CLASS_LABEL, MISSING_LABEL_TEXT, UNCERTAINTY_SEPARATOR,
                          VALID_DATATYPES, Task)
from parrot.tools import dataset_warnings

# Default fractions of the data in the training, validation and test sets
DEFAULT_SET_FRACTIONS = (0.7, 0.15, 0.15)

# Tolerance (in number of samples) used when converting a set fraction into a set
# size, to absorb floating-point error in the fractions themselves
SPLIT_SIZE_TOLERANCE = 1e-9

# A line number in a split-file: digits 0-9, optionally signed (so that a negative number is reported as out of
# range). int() alone would also accept '1_0' as 10, and digits of other scripts
SPLIT_FILE_NUMBER = re.compile(r'[+-]?[0-9]+')

# How sequences are grouped into training batches. 'length' groups sequences of
# similar length (see LengthBatchSampler), so little of each batch is padding;
# 'random' is PARROT's original behaviour of shuffling the training data freely.
BATCHING_CHOICES = ('length', 'random')
DEFAULT_BATCHING = 'length'

# Length batching sorts pools of this many batches at a time. Bigger pools give
# batches of more similar length but less random batch composition; 50 is the
# value used by fastai's SortishSampler (Howard & Gugger 2020, Information 11:108).
LENGTH_POOL_BATCHES = 50

# Before a pool is sorted, each length is multiplied by exp(noise x a standard normal number), where the noise is
# LENGTH_NOISE (about +-5%, PARROT's choice) divided by the number of pools. Sequences within a few percent of each
# other's length are then shuffled among themselves, so the same sequences do not share a batch every epoch, even
# when one pool holds the whole training set (small datasets). With more pools, which pool a sequence lands in
# already changes its batch-mates every epoch, and the full jitter would only add padding. Measured on 1,600 to
# 114,000 protein sequences of 7 to 4,186 residues in batches of 32: with one pool, the jitter cuts the batch-mates
# batched together again the next epoch from 93% to 27%, for about 8% more padded positions; at 20 pools or more
# the scaled jitter changes neither (where the unscaled one cost 7% more positions).
LENGTH_NOISE = 0.05

# Batches are padded to a "round" length rather than exactly to their longest
# sequence (see padded_batch_length). On GPUs, and Apple-silicon (MPS) GPUs in
# particular, every new tensor shape costs a compilation, so length-batched data
# padded to exact lengths spends more time compiling than computing (measured on
# MPS: epochs 2-5x slower than with rounded lengths). Rounding up in steps of at
# least PAD_MIN_STEP residues, and about 1/PAD_STEPS_PER_DOUBLING of the length,
# keeps the number of distinct shapes small while adding fewer padded positions
# than 1/PAD_STEPS_PER_DOUBLING of the length or PAD_MIN_STEP, whichever is larger.
PAD_MIN_STEP = 8
PAD_STEPS_PER_DOUBLING = 8

# A parsed datafile line: [sequence ID, sequence, value(s)], or with uncertainties [sequence ID, sequence, value(s),
# SD(s)] (see parse_line)
Sample = list[Any]

# Text files are read as UTF-8, ignoring a byte-order mark at the start (which some editors write, and which would
# otherwise become part of the first field)
TEXT_ENCODING = 'utf-8-sig'

# The column of a paired-regression .csv file that holds the sequences (column names are compared in lower case)
CSV_SEQUENCE_COLUMN = 'sequence'

# Decides which samples go in each set: given the parsed data, returns the (training, validation, test) indices
SetAssigner = Callable[[list[Sample]], tuple[np.ndarray, np.ndarray, np.ndarray]]

# Divides samples into cross-validation folds: given the parsed data, the sample indices and the number of folds,
# returns (training indices, held-out indices) for each fold
FoldAssigner = Callable[[list[Sample], np.ndarray, int], list[tuple[np.ndarray, np.ndarray]]]


# .................................................................
# Reading datafiles

def read_tsv_raw(tsvfile: str, delimiter: str | None = None) -> list[list[str]]:
    """Split a whitespace-separated datafile into lines of fields

    Empty lines and comment lines (lines that start with a # symbol) are
    skipped, and a byte-order mark at the start of the file (as some editors
    write) is ignored. No other checking is done.

    Parameters
    ----------
    tsvfile : str
        Path to a whitespace-separated datafile
    delimiter : str or None
        String used to split columns. Default (None) splits on any whitespace.
        With a delimiter, spaces around each field are removed, and empty
        fields are kept (an empty first column stays the first column).

    Returns
    -------
    list of list of str
        One list of fields for each non-empty, non-comment line
    """

    with open(tsvfile, encoding=TEXT_ENCODING) as fh:
        content = fh.readlines()

    lines = []
    for line in content:

        # skip empty lines
        if len(line.strip()) == 0:
            continue

        # skip comment lines
        if line.strip()[0] == '#':
            continue

        if delimiter is None:
            lines.append(line.split())
        else:
            # Only the line ending goes before splitting, so a delimiter at the start or end still marks a column
            lines.append([field.strip() for field in line.rstrip('\r\n').split(delimiter)])

    return lines


def parse_lines(lines: list[list[str]], datatype: str, uncertainties: bool = False,
                num_targets: int = 1) -> list[Sample]:
    """Convert the fields of each datafile line into [id, sequence, value(s)] (with uncertainties, then the SD(s))

    For residue-mapped data, individual residue values may be 'nan' to mark a
    residue with no label; these are kept as NaN.

    Parameters
    ----------
    lines : list of list of str
        Output from read_tsv_raw()
    datatype : str
        'residues' (a value per residue) or 'sequence' (a single value)
    uncertainties : bool, optional
        True if every value is written with its SD, as 'value,SD' (see parse_line())
    num_targets : int, optional
        2 opts into paired sequence targets; the default retains scalar parsing.

    Returns
    -------
    list
        One [id, sequence, value(s)] list per line, where value(s) is a float
        (datatype='sequence') or a numpy array of floats (datatype='residues');
        with uncertainties, each list ends with the SD(s), in the same form

    Raises
    ------
    IOExceptionParrot
        For the first line that cannot be parsed, saying which data line it is
        (counting only non-empty, non-comment lines), what is wrong with it, and
        what it contains
    ValueError
        If `datatype` is not one of VALID_DATATYPES
    """

    if datatype not in VALID_DATATYPES:
        raise ValueError(f"Invalid datatype '{datatype}': must be one of {', '.join(VALID_DATATYPES)}")

    data: list[Sample] = []
    for line_number, fields in enumerate(lines, start=1):
        try:
            data.append(parse_line(fields, datatype, uncertainties, num_targets))
        except ValueError as error:
            message = f"Data line {line_number} is not valid {datatype}-mapped data: {error}\n  {' '.join(fields)}"
            raise parrot_exceptions.IOExceptionParrot(message) from error
    return data


def parse_line(fields: list[str], datatype: str, uncertainties: bool = False, num_targets: int = 1) -> Sample:
    """Convert the fields of one datafile line into [id, sequence, value(s)] (with uncertainties, then the SD(s))

    With uncertainties, every value is written as 'value,SD' (e.g. '3.21,0.15'),
    where SD is the standard deviation of the value's measurement error. A
    missing residue value is still 'nan', and needs no SD.

    Parameters
    ----------
    fields : list of str
        The line split into fields: ID, sequence, then the value(s)
    datatype : str
        'residues' (a value per residue) or 'sequence' (a single value)
    uncertainties : bool, optional
        True if every value is written with its SD
    num_targets : int, optional
        1 (default), or 2 for paired sequence values without uncertainties.

    Returns
    -------
    list
        [id, sequence, value(s)]: a float for sequence-mapped data, or a numpy
        array of floats (NaN for a missing label) for residue-mapped data. With
        uncertainties, [id, sequence, value(s), SD(s)], the SDs in the same
        form as the values (NaN for a missing label).

    Raises
    ------
    ValueError
        Saying what is wrong with the line
    """
    if datatype == 'matrix':
        raise ValueError('matrix data is read with its matrix file (see parrot.matrices.data)')
    if len(fields) < 3:
        raise ValueError(f'expected an ID, a sequence and its value(s), but found {len(fields)} column(s)')

    sequence_id, sequence, values = fields[0], fields[1], fields[2:]
    if num_targets != 1:
        if num_targets != 2 or datatype != 'sequence' or uncertainties:
            raise ValueError('Two targets require sequence regression without uncertainties')
        if len(values) != 2:
            raise ValueError(f'expected two target values per sequence but found {len(values)}')
        return [sequence_id, sequence, np.array([parse_sequence_value([value]) for value in values])]
    if uncertainties:
        values, sds = split_uncertainties(values)
    elif any(UNCERTAINTY_SEPARATOR in value for value in values):
        raise ValueError(f"values such as '{next(value for value in values if UNCERTAINTY_SEPARATOR in value)}' "
                         'are not numbers; if each is a value and its SD, give --uncertainties')

    if datatype == 'residues':
        numbers = parse_residue_values(values, sequence)
        return [sequence_id, sequence, numbers] + ([check_sds(sds, numbers)] if uncertainties else [])
    number = parse_sequence_value(values)
    return [sequence_id, sequence, number] + ([float(check_sds(sds, np.array([number]))[0])] if uncertainties else [])


def split_uncertainties(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split 'value,SD' tokens into values and SDs (a missing value, 'nan', has no SD)

    Parameters
    ----------
    tokens : list of str
        A line's values, each 'value,SD' or 'nan'

    Returns
    -------
    list of str
        The values
    list of str
        Their SDs ('nan' for a missing value)

    Raises
    ------
    ValueError
        If a token is not 'value,SD' (or 'nan')
    """
    values, sds = [], []
    for token in tokens:
        parts = token.split(UNCERTAINTY_SEPARATOR)
        if len(parts) == 1 and parts[0].lower() == MISSING_LABEL_TEXT:
            parts.append(MISSING_LABEL_TEXT)
        if len(parts) != 2:
            raise ValueError(f"with --uncertainties every value is written as 'value{UNCERTAINTY_SEPARATOR}SD' (or "
                             f"'{MISSING_LABEL_TEXT}' if missing), but found '{token}'")
        values.append(parts[0])
        sds.append(parts[1])
    return values, sds


def check_float32_range(values: Any, description: str) -> None:
    """Reject finite values that overflow when training tensors become float32.

    Missing labels remain NaN. Other validation decides where NaN/Inf are
    allowed; this check specifically closes the finite-float64 cast gap.
    """
    array = np.asarray(values)
    if np.any(np.isfinite(array) & (np.abs(array) > np.finfo(np.float32).max)):
        raise ValueError(f'{description} must be representable as finite float32 values')


def check_sds(sds: list[str], values: np.ndarray) -> np.ndarray:
    """Convert a line's SDs to numbers, checking every labelled value has a finite, non-negative SD

    Parameters
    ----------
    sds : list of str
        The SDs, as written (one per value)
    values : numpy array of float
        The values they belong to (NaN where missing)

    Returns
    -------
    numpy array of float
        The SDs, NaN where the value is missing

    Raises
    ------
    ValueError
        If an SD is not a number, or a labelled value's SD is not finite or is negative
    """
    numbers = np.array(sds, dtype=float)
    labelled = ~np.isnan(values)
    bad = labelled & ~(np.isfinite(numbers) & (numbers >= 0))
    if bad.any():
        first_bad = sds[int(np.argmax(bad))]
        raise ValueError(f"the SD of every value must be a finite number of at least 0, got '{first_bad}'")
    result = np.where(labelled, numbers, np.nan)
    check_float32_range(result, 'SDs')
    return result


def parse_residue_values(values: list[str], sequence: str) -> np.ndarray:
    """Convert a residue-mapped line's values to numbers: one per residue, 'nan' for a residue with no label

    Parameters
    ----------
    values : list of str
        The line's values
    sequence : str
        The line's sequence

    Returns
    -------
    numpy array of float

    Raises
    ------
    ValueError
        If a value is not a number, the number of values differs from the
        number of residues, a value is infinite, or every value is missing
    """
    numbers = np.array(values, dtype=float)
    if len(numbers) != len(sequence):
        raise ValueError(f'inconsistent number of residue values and residues ({len(numbers)} values for a '
                         f'sequence of {len(sequence)} residues)')
    if np.any(np.isinf(numbers)):
        raise ValueError('residue values must be finite numbers or nan (missing), not inf')
    if np.all(np.isnan(numbers)):
        raise ValueError('every residue label of this sequence is missing (nan)')
    check_float32_range(numbers, 'Residue values')
    return numbers


def parse_sequence_value(values: list[str]) -> float:
    """Convert a sequence-mapped line's value to a number

    Parameters
    ----------
    values : list of str
        The line's values (exactly one is expected)

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If there is not exactly one value, or it is not a finite number
    """
    # Extra columns usually mean a residue-mapped file was given with --datatype sequence
    if len(values) != 1:
        raise ValueError(f'expected one value per sequence but found {len(values)} (is this residue-mapped data?)')

    value = float(values[0])
    if not np.isfinite(value):
        raise ValueError('sequence values must be finite numbers (no nan or inf)')
    check_float32_range(value, 'Sequence values')
    return value


def read_headered_csv(path: str) -> list[list[str]] | None:
    """The rows of a comma-separated file of sequences and paired values, starting with its header

    Blank rows and rows starting with '#' are skipped.

    Parameters
    ----------
    path : str
        The file

    Returns
    -------
    list of list of str, or None
        The header (in lower case) and then each data row, every one as long
        as the header; or None if the file is not comma-separated (e.g. a
        whitespace-separated datafile with a .csv name)

    Raises
    ------
    IOExceptionParrot
        If the file is not a valid CSV, its column names are empty or not
        distinct, it has no 'sequence' column, or a row has the wrong number
        of columns or no sequence
    """
    try:
        with open(path, encoding=TEXT_ENCODING, newline='') as handle:
            rows = [[cell.strip() for cell in row] for row in csv.reader(handle, strict=True)
                    if any(cell.strip() for cell in row) and not row[0].lstrip().startswith('#')]
    except csv.Error as error:
        raise parrot_exceptions.IOExceptionParrot(f'Invalid paired-target CSV: {error}') from error
    if not rows or len(rows[0]) == 1:
        return None
    header = [name.casefold() for name in rows[0]]
    if len(set(header)) != len(header) or any(not name for name in header):
        raise parrot_exceptions.IOExceptionParrot('Paired-target CSV needs distinct, nonempty column names')
    if CSV_SEQUENCE_COLUMN not in header:
        raise parrot_exceptions.IOExceptionParrot(f"Paired-target CSV requires a '{CSV_SEQUENCE_COLUMN}' column")
    for number, row in enumerate(rows[1:], start=1):
        if len(row) != len(header):
            raise parrot_exceptions.IOExceptionParrot(f'CSV data row {number} has {len(row)} columns; '
                                                      f'expected {len(header)}')
        if not row[header.index(CSV_SEQUENCE_COLUMN)]:
            raise parrot_exceptions.IOExceptionParrot(f'CSV data row {number} has no sequence')
    return [header, *rows[1:]]


def read_paired_csv(path: str, task: Task, exclude_seq_id: bool) -> list[list[str]] | None:
    """Read a headered CSV for paired regression as the fields of a datafile: ID, sequence and the two values

    Parameters
    ----------
    path : str
        The file
    task : Task
        The paired regression task, whose target names are the columns read
    exclude_seq_id : bool
        True to ignore any 'ID' column

    Returns
    -------
    list of list of str, or None
        [ID, sequence, first value, second value] for each data row, or None
        if the file is not comma-separated (see read_headered_csv())

    Raises
    ------
    IOExceptionParrot
        If the file cannot be read as a CSV (see read_headered_csv()), or has
        no column for one of the targets
    """
    rows = read_headered_csv(path)
    if rows is None:
        return None
    header = rows[0]
    names = [CSV_SEQUENCE_COLUMN, *(name.casefold() for name in task.target_names or ())]
    if any(name not in header for name in names):
        raise parrot_exceptions.IOExceptionParrot('Paired-target CSV requires columns: ' + ', '.join(names))
    columns = [header.index(name) for name in names]
    lines = []
    for number, row in enumerate(rows[1:], start=1):
        name = '' if exclude_seq_id else row[header.index('id')] if 'id' in header else f'row_{number}'
        lines.append([name, *(row[index] for index in columns)])
    return lines


def parse_file(tsvfile: str, task: Task, exclude_seq_id: bool = False, ignore_warnings: bool = False,
               matrix_file: str | None = None) -> list[Sample]:
    """Parse a datafile containing sequences and values

    Each line of the file should be "<seqID> <sequence> <value(s)>", or
    "<sequence> <value(s)>" if `exclude_seq_id` is True. `value(s)` is a single
    number for sequence-mapped data or one number per residue for residue-mapped
    data. For classification, values must be integer class labels in the range
    [0, num_classes - 1]. For residue-mapped data, a residue with no label can be
    given the value 'nan'; it is ignored when training and evaluating. For a
    task with uncertainties, every value is written as 'value,SD' (see
    parse_line()).

    Paired regression also accepts a .csv file with a header naming
    ``sequence`` and both ``task.target_names`` columns. An optional ``ID``
    column supplies sequence IDs; otherwise row IDs are generated.

    Parameters
    ----------
    tsvfile : str
        Path to a whitespace-separated datafile
    task : Task
        The task the data is for
    exclude_seq_id : bool, optional
        True if the lines do not begin with a sequence ID (default False). An
        empty ID is used for every sequence.
    ignore_warnings : bool, optional
        If False, check the dataset against basic heuristics and print warnings
        for common issues (duplicates, class imbalance, skewed values).
    matrix_file : str, optional
        Matrix tasks only (and required for them): the .npz file holding each
        sequence's matrix, named by its sequence ID. The datafile then has
        '<seqID> <sequence>' on each line (see parrot.matrices.data).

    Returns
    -------
    list
        One [seqID, sequence, value(s)] list per data line. Classification labels
        are ints (or lists of ints for residue-mapped data, or int matrices for
        matrix data, with missing labels set to IGNORED_CLASS_LABEL). Missing
        regression values are NaN. With uncertainties, each list ends with the
        SD(s) (see parse_line()).

    Raises
    ------
    IOExceptionParrot
        If the file has no data lines, a line cannot be parsed, or a class label
        is not an integer in the range [0, num_classes - 1]; for matrix data,
        also if the matrix file cannot be read, a sequence ID is repeated or has
        no matrix, or a matrix does not fit its sequence
    ValueError
        If a matrix file is given for a task that is not a matrix task, or
        missing for one that is, or if `exclude_seq_id` is True for matrix data
    """

    if task.is_matrix != (matrix_file is not None):
        raise ValueError('A matrix file is needed for matrix data, and only for matrix data')

    csv_lines = (read_paired_csv(tsvfile, task, exclude_seq_id)
                 if task.is_dual_target and str(tsvfile).lower().endswith('.csv') else None)
    lines = csv_lines if csv_lines is not None else read_tsv_raw(tsvfile)
    if csv_lines is not None:
        exclude_seq_id = False  # The CSV header already determined the ID column.
    if not lines:
        raise parrot_exceptions.IOExceptionParrot(f'Datafile {tsvfile} contains no data lines')

    if task.is_matrix:
        if exclude_seq_id:
            raise ValueError('Matrix data needs sequence IDs: they name each sequence\'s matrix in the matrix file')
        assert matrix_file is not None
        data = matrix_data.attach_matrices(lines, matrix_data.read_matrix_file(matrix_file), task)
    else:
        # Add a dummy seqID if none are provided (after checking each line has a sequence and a value, so the
        # message counts the file's own columns)
        if exclude_seq_id:
            for line_number, line in enumerate(lines, start=1):
                if len(line) < 2:
                    raise parrot_exceptions.IOExceptionParrot(
                        f'Data line {line_number} is not valid {task.datatype}-mapped data: expected a sequence and '
                        f'its value(s) (no ID, as --exclude-seq-id says), but found {len(line)} column(s)\n  '
                        + ' '.join(line))
                line.insert(0, '')
        data = parse_lines(lines, task.datatype, task.uncertainties, 2 if task.is_dual_target else 1)

    # The warnings run before class labels are converted, because they read missing labels as NaN
    if not ignore_warnings:
        dataset_warnings.warn_about_dataset(data, task)

    if task.is_classification:
        for sample in data:
            if task.is_matrix:
                sample[2] = matrix_data.matrix_class_labels(sample[0], sample[2], task)
            else:
                sample[2] = _validate_class_labels(sample, task)

    return data


def _validate_class_labels(sample: Sample, task: Task) -> int | list[int]:
    """Convert a sample's class label(s) to int(s), checking they are valid

    Parameters
    ----------
    sample : list
        A parsed [seqID, sequence, value(s)] sample
    task : Task
        A classification task

    Returns
    -------
    int or list of int
        The class label (sequence-mapped) or labels (residue-mapped, with missing
        labels set to IGNORED_CLASS_LABEL)

    Raises
    ------
    IOExceptionParrot
        If any label is not a whole number in the range [0, num_classes - 1].
        Labels are never silently truncated (e.g. 1.5 is not turned into 1).
    """

    labels = np.atleast_1d(np.asarray(sample[2], dtype=float))
    missing = np.isnan(labels)
    present = labels[~missing]

    not_whole = present[present != np.round(present)]
    if len(not_whole):
        raise parrot_exceptions.IOExceptionParrot(
            f'Invalid class label on entry {sample[0]}: class labels must be whole numbers, got {not_whole[0]:g}. '
            'If these are values to predict rather than classes, use --regression.')

    out_of_range = present[(present < 0) | (present >= task.num_classes)]
    if len(out_of_range):
        raise parrot_exceptions.IOExceptionParrot(
            f'Invalid class label on entry {sample[0]}: with {task.num_classes} classes (--num-classes '
            f'{task.num_classes}) the labels must be 0 to {task.num_classes - 1}, got {out_of_range[0]:g}. Set '
            '--num-classes to the number of classes in the data.')

    integer_labels = [IGNORED_CLASS_LABEL if is_missing else int(label) for label, is_missing in zip(labels, missing)]
    if task.per_residue:
        return integer_labels
    return integer_labels[0]


def missing_label_mask(values: Any, task: Task) -> np.ndarray:
    """Mark which of a sequence's (or residue's) labels are missing

    Parameters
    ----------
    values : number or array
        True value(s) as stored by parse_file()
    task : Task
        The task the values are for

    Returns
    -------
    numpy bool array
        True where the label is missing (NaN for regression, IGNORED_CLASS_LABEL
        for classification), with the same shape as `values`
    """

    values = np.asarray(values)
    if task.is_classification:
        return values == IGNORED_CLASS_LABEL
    return np.isnan(values)


# .................................................................
# Datasets and batches

class SequenceDataset(Dataset):
    """A PyTorch-compatible dataset of sequences and their values

    Sequences are stored as strings and encoded on the fly when an item is
    requested.

    Attributes
    ----------
    data : list
        Each item is a [seqID, sequence, value(s)] list (with uncertainties,
        followed by the SD(s))
    encoder : SequenceEncoder
        Converts sequences to numeric vectors
    """

    def __init__(self, data: list[Sample], subset: np.ndarray | None = None,
                 encoder: SequenceEncoder | None = None) -> None:
        """
        Parameters
        ----------
        data : list
            Each item is a [seqID, sequence, value(s)] list (with uncertainties,
            followed by the SD(s))
        subset : numpy int array, optional
            Indices of `data` to include. None (default) includes all of
            `data`; an empty array gives an empty dataset.
        encoder : SequenceEncoder, optional
            How to encode sequences (default one-hot)
        """

        self.data = data if subset is None else [data[i] for i in subset]

        self.encoder = encoder if encoder is not None else OneHotEncoder()

    def __len__(self) -> int:
        """Get the number of sequences in this dataset."""
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor, Any]:
        """Return (name, encoded sequence, value(s)) for one sequence

        With uncertainties, the value(s) are paired with their SDs: an array
        [value, SD], or [sequence_length X 2] for residue-mapped data.
        """
        sample = self.data[idx]
        name, sequence, value = sample[0], sample[1], sample[2]
        if len(sample) > 3:
            value = np.stack([np.asarray(value, dtype=float), np.asarray(sample[3], dtype=float)], axis=-1)
        return name, self.encoder.encode(sequence), value

    @property
    def names(self) -> list[str]:
        """The sequence ID of every sequence, in dataset order."""
        return [sample[0] for sample in self.data]

    @property
    def sequences(self) -> list[str]:
        """Every sequence, in dataset order."""
        return [sample[1] for sample in self.data]

    @property
    def values(self) -> list[Any]:
        """The value(s) of every sequence (a number, one per residue, or a matrix), in dataset order."""
        return [sample[2] for sample in self.data]

    @property
    def uncertainties(self) -> list[Any] | None:
        """The SD of every sequence's value(s), in dataset order, or None if the data have no uncertainties."""
        if not self.data or len(self.data[0]) <= 3:
            return None
        return [sample[3] for sample in self.data]


def padded_batch_length(longest: int) -> int:
    """The length a batch is padded to, given its longest sequence

    The longest length is rounded up to a multiple of a step that grows with
    length: PAD_MIN_STEP residues for short sequences, and otherwise the largest
    power of two that is at most 1/PAD_STEPS_PER_DOUBLING of the length (e.g.
    40 -> 40, 86 -> 88, 300 -> 320, 749 -> 768). See PAD_MIN_STEP for why.

    Parameters
    ----------
    longest : int
        Length of the longest sequence in the batch (at least 1)

    Returns
    -------
    int
        The padded length, >= `longest`

    Raises
    ------
    ValueError
        If `longest` is less than 1
    """
    if longest < 1:
        raise ValueError(f'Sequences must have at least one residue, got a longest length of {longest}')
    step = max(PAD_MIN_STEP, 2 ** math.floor(math.log2(longest / PAD_STEPS_PER_DOUBLING)))
    return math.ceil(longest / step) * step


def pad_sequence_vectors(seq_vectors: list[torch.Tensor], names: list[str] | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad a list of encoded sequences to a common length

    Every PARROT architecture masks padding, so the amount of padding changes
    results only by float32 rounding; batches are padded slightly beyond their
    longest sequence (see padded_batch_length) because that is faster on GPUs.

    Parameters
    ----------
    seq_vectors : list of torch.Tensor
        Encoded sequences, each of shape [sequence_length X input_size]
    names : list of str, optional
        The sequences' IDs, for error messages (default: their positions in the batch)

    Returns
    -------
    torch.Tensor
        Zero-padded float32 batch of shape [batch_dim X padded_length X input_size],
        where padded_length = padded_batch_length(longest sequence length)
    torch.Tensor
        The true (unpadded) length of each sequence in the batch

    Raises
    ------
    ValueError
        If an encoded value is not finite, or is too large for float32
    """

    lengths = [len(vector) for vector in seq_vectors]
    padded_length = padded_batch_length(max(lengths))

    # Filled directly as float32 (each value is rounded to float32 exactly as a float64 batch converted
    # afterwards would be, but without building and converting a float64 copy)
    padded_seq_vectors = torch.zeros(len(seq_vectors), padded_length, seq_vectors[0].shape[-1])
    for i, vector in enumerate(seq_vectors):
        tensor = torch.as_tensor(vector)
        name = repr(names[i]) if names is not None else str(i + 1)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f'Encoded sequence {name} must contain finite values')
        check_float32_range(tensor, f'Encoded sequence {name}')
        padded_seq_vectors[i, :len(vector)] = tensor

    return padded_seq_vectors, torch.tensor(lengths, dtype=torch.long)


def pad_targets(targets: list[Any], task: Task, padded_length: int, names: list[str] | None = None) -> torch.Tensor:
    """Stack the target values of a batch into a tensor

    Parameters
    ----------
    targets : list
        One target per sequence: a class label or value (sequence-mapped) or a
        list of labels or values (residue-mapped); with uncertainties, each
        value paired with its SD (see SequenceDataset.__getitem__)
    task : Task
        The task the targets are for
    padded_length : int
        The length the batch's sequences were padded to
    names : list of str, optional
        The sequences' IDs, for error messages (default: their positions in the batch)

    Returns
    -------
    torch.Tensor
        Sequence classification: int64 [batch_dim].
        Sequence regression: float32 [batch_dim X 1].
        Residue classification: int64 [batch_dim X padded_length], with padded
        positions (and missing labels) set to IGNORED_CLASS_LABEL so the loss
        ignores them.
        Residue regression: float32 [batch_dim X padded_length X 1], with padded
        positions set to 0 and missing labels left as NaN (both must be masked
        out of the loss).
        Regression with uncertainties: the same, with a last dimension of 2
        holding each value and its SD (0 at padded positions).
        Matrix data: see matrices.data.pad_matrix_targets.

    Raises
    ------
    ValueError
        If a value (or SD) is too large for float32, or a sequence of paired
        regression does not have two finite values
    """

    if not task.is_classification:
        for i, target in enumerate(targets):
            name = repr(names[i]) if names is not None else str(i + 1)
            check_float32_range(target, f'Targets for sequence {name}')
    if task.is_matrix:
        return matrix_data.pad_matrix_targets(targets, task, padded_length)

    if not task.per_residue:
        if task.is_classification:
            return torch.LongTensor(targets)
        if task.is_dual_target:
            array = np.array(targets, dtype=float)
            if array.shape != (len(targets), 2) or not np.isfinite(array).all():
                raise ValueError('Two finite target values are required per sequence')
            return torch.FloatTensor(array)
        if task.uncertainties:
            return torch.FloatTensor(np.array(targets, dtype=float))
        return torch.FloatTensor([[target] for target in targets])

    if task.uncertainties:
        padded_pairs = np.zeros([len(targets), padded_length, 2])
        for i, target in enumerate(targets):
            padded_pairs[i, :len(target)] = target
        return torch.FloatTensor(padded_pairs)

    padding_value = IGNORED_CLASS_LABEL if task.is_classification else 0
    padded = np.full([len(targets), padded_length], padding_value, dtype=float)
    for i, target in enumerate(targets):
        padded[i][0:len(target)] = target

    if task.is_classification:
        return torch.LongTensor(padded.astype(np.int64))
    return torch.FloatTensor(padded).unsqueeze(-1)


class Batch(NamedTuple):
    """A padded batch of sequences, as made by collate_batch()

    It unpacks like a tuple: names, vectors, targets, lengths = batch.

    Attributes
    ----------
    names : list of str
        The name of each sequence
    vectors : torch.Tensor
        Zero-padded encoded sequences (see pad_sequence_vectors())
    targets : torch.Tensor
        Target values or class labels (see pad_targets())
    lengths : torch.Tensor
        True (unpadded) length of each sequence
    """

    names: list[str]
    vectors: torch.Tensor
    targets: torch.Tensor
    lengths: torch.Tensor


def collate_batch(batch: list[tuple[str, torch.Tensor, Any]], task: Task) -> Batch:
    """Collate (name, encoded sequence, value) items into a padded batch

    Parameters
    ----------
    batch : list
        Items from a SequenceDataset
    task : Task
        The task the data is for (decides how targets are formatted)

    Returns
    -------
    Batch
        The names, zero-padded sequence vectors, targets and true lengths
    """

    names = [item[0] for item in batch]
    padded_seq_vectors, lengths = pad_sequence_vectors([item[1] for item in batch], names=names)
    targets = pad_targets([item[2] for item in batch], task, padded_seq_vectors.shape[1], names=names)
    return Batch(names, padded_seq_vectors, targets, lengths)


class LengthBatchSampler(Sampler[list[int]]):
    """Group a dataset into batches of sequences with similar lengths

    Every batch is padded to (just beyond) the length of its longest sequence,
    so batching sequences of similar length avoids computing on padding: for
    data whose lengths vary widely, most of a randomly composed batch can be
    padding.

    For training (shuffle=True) the batches are "sortish" (as in fastai's
    SortishSampler): each epoch the dataset is shuffled and cut into pools of
    LENGTH_POOL_BATCHES batches, each pool is sorted by length (jittered by a
    random factor of about LENGTH_NOISE divided by the number of pools, drawn
    afresh every epoch) and cut into
    batches, and the order of the batches is shuffled. Batch composition
    therefore changes every epoch, even for a dataset small enough to be one
    pool. The batch holding the longest sequences comes first, so a batch too
    large for memory fails immediately.

    Without shuffling (for evaluation) the whole dataset is sorted by length.
    Because every PARROT architecture masks padding, a sequence's output
    depends on what it is batched with only through float32 rounding, so this
    changes how fast evaluation runs but not its results (beyond that
    rounding).

    Attributes
    ----------
    lengths : numpy int array
        Length of each sequence in the dataset
    batch_size : int
        Maximum number of sequences per batch
    shuffle : bool
        Whether batches are randomised each epoch
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool) -> None:
        """
        Parameters
        ----------
        lengths : sequence of int
            Length of each sequence in the dataset, in dataset order
        batch_size : int
            Maximum number of sequences per batch
        shuffle : bool
            True for training (sortish, re-randomised every epoch); False for a
            fixed order sorted by length

        Raises
        ------
        ValueError
            If `batch_size` is less than 1
        """
        if batch_size < 1:
            raise ValueError(f'Batch size must be positive, got {batch_size}')
        self.lengths = np.asarray(lengths, dtype=int)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        """Yield the batches of one epoch, each a list of dataset indices."""
        if not self.shuffle:
            by_length = np.argsort(self.lengths, kind='stable')
            yield from self.cut_into_batches(by_length)
            return

        # Shuffle with torch's global generator, so --seed makes this reproducible
        shuffled = torch.randperm(len(self.lengths)).numpy()
        pool_size = self.batch_size * LENGTH_POOL_BATCHES
        num_pools = max(math.ceil(len(self.lengths) / pool_size), 1)
        noise = LENGTH_NOISE / num_pools
        jittered_lengths = self.lengths * np.exp(noise * torch.randn(len(self.lengths)).numpy())
        batches = []
        for start in range(0, len(shuffled), pool_size):
            pool = shuffled[start:start + pool_size]
            batches += self.cut_into_batches(pool[np.argsort(jittered_lengths[pool], kind='stable')])
        if not batches:
            return

        batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        longest = max(range(len(batches)), key=lambda i: self.lengths[batches[i]].max())
        batches.insert(0, batches.pop(longest))
        yield from batches

    def cut_into_batches(self, indices: np.ndarray) -> list[list[int]]:
        """Cut an ordered array of dataset indices into consecutive batches."""
        return [indices[start:start + self.batch_size].tolist() for start in range(0, len(indices), self.batch_size)]


def make_dataloader(dataset: SequenceDataset, task: Task, batch_size: int, shuffle: bool = False,
                    batching: str = DEFAULT_BATCHING) -> DataLoader:
    """Wrap a dataset in a DataLoader that produces padded batches

    Parameters
    ----------
    dataset : SequenceDataset
        The dataset to load from
    task : Task
        The task the data is for
    batch_size : int
        Number of sequences per batch
    shuffle : bool, optional
        Whether to reshuffle the batches every epoch (use for training data only)
    batching : str, optional
        'length' (default) to batch sequences of similar length together (see
        LengthBatchSampler), or 'random' for freely shuffled batches (or, without
        shuffling, batches in dataset order)

    Returns
    -------
    torch.utils.data.DataLoader
        Batches in the order given by the loader's batch_sampler

    Raises
    ------
    ValueError
        If `batching` is not one of BATCHING_CHOICES
    """

    # functools.partial (rather than a closure) keeps the collate function picklable,
    # which DataLoader needs if it is ever run with multiple worker processes
    collate = functools.partial(collate_batch, task=task)

    if batching == 'random':
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)
    if batching == 'length':
        sampler = LengthBatchSampler([len(sequence) for sequence in dataset.sequences], batch_size, shuffle)
        return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate)
    raise ValueError(f"Unknown batching '{batching}': choose from {', '.join(BATCHING_CHOICES)}")


# .................................................................
# Splitting data

def vector_split(values: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Split the values of a vector at random into two non-overlapping parts

    Parameters
    ----------
    values : numpy array
        The (unique) values to divide, e.g. sample indices
    fraction : float
        Fraction of the values in the first part, between 0 and 1

    Returns
    -------
    numpy array
        A sorted, random `fraction` of the values (rounding the number up)
    numpy array
        The rest of the values, sorted

    Raises
    ------
    ValueError
        If the fraction is not between 0 and 1
    """
    if not 0 <= fraction <= 1:
        raise ValueError(f'The fraction of values in the first part must be between 0 and 1, got {fraction}')

    # Subtract a tiny tolerance before rounding up so that floating-point noise
    # (e.g. 1 - 0.1 - 0.3 = 0.6000000000000001) cannot push an exact size up by one
    first_size = math.ceil(fraction * len(values) - SPLIT_SIZE_TOLERANCE)
    first = np.random.choice(values, size=first_size, replace=False)
    first.sort()
    rest = np.setdiff1d(values, first, assume_unique=True)
    return first, rest


def random_split_indices(num_samples: int, val_fraction: float,
                         test_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly assign sample indices to training, validation and test sets

    Parameters
    ----------
    num_samples : int
        Total number of samples
    val_fraction : float
        Fraction of samples for the validation set
    test_fraction : float
        Fraction of samples for the test set. The training set gets the rest.

    Returns
    -------
    tuple of numpy int arrays
        Sorted (training, validation, test) indices

    Raises
    ------
    ValueError
        If the fractions are not usable (see check_split_fractions)
    """

    check_split_fractions(val_fraction, test_fraction)
    train_fraction = 1 - val_fraction - test_fraction
    training_samples, val_test_samples = vector_split(np.arange(num_samples), train_fraction)

    # Then divide what is left between the validation and test sets
    val_samples, test_samples = vector_split(val_test_samples, val_fraction / (val_fraction + test_fraction))

    return training_samples, val_samples, test_samples


def check_split_fractions(val_fraction: float, test_fraction: float) -> None:
    """Check the validation and test fractions of a random split leave room for every set

    Parameters
    ----------
    val_fraction, test_fraction : float
        Fractions of the samples for the validation and test sets

    Raises
    ------
    ValueError
        Unless each is greater than 0 and together they are less than 1 (the training set gets the rest)
    """
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError('The validation and test fractions must each be greater than 0, and add up to less than 1 '
                         f'(the training set gets the rest); got {val_fraction} and {test_fraction}')


def read_split_file(split_file: str, num_samples: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read in a split_file

    Parameters
    ----------
    split_file : str
        Path to a split-file: three lines of whitespace-separated indices for
        the training, validation and test sets
    num_samples : int, optional
        Number of sequences in the datafile the split-file refers to. If
        provided, every index must lie in the range [0, num_samples).

    Returns
    -------
    tuple of numpy int arrays
        (training, validation, test) indices

    Raises
    ------
    ValueError
        If the file does not have exactly three lines (blank lines after them
        aside), if anything in it is not a whole number, if any index appears
        in more than one set (data leakage), or if any index is out of range
    """

    with open(split_file, encoding=TEXT_ENCODING) as f:
        lines = [line.split() for line in f]

    # Blank lines after the third (such as a final empty line) are not a set; a blank line among the first three
    # is an empty set
    while len(lines) > 3 and not lines[-1]:
        lines.pop()
    if len(lines) != 3:
        raise ValueError(f'Split-file {split_file} must have exactly three lines, the training, validation and test '
                         f'sets, but has {len(lines)}')

    training_samples, val_samples, test_samples = (split_file_indices(split_file, line_number, line)
                                                   for line_number, line in enumerate(lines, start=1))

    # The same sample must never appear in more than one set
    all_samples = np.concatenate([training_samples, val_samples, test_samples])
    if len(np.unique(all_samples)) != len(all_samples):
        raise ValueError(f'Split-file {split_file} assigns at least one sample index to more than one set (or repeats an index).')

    if num_samples is not None:
        if np.any(all_samples < 0) or np.any(all_samples >= num_samples):
            raise ValueError(f'Split-file {split_file} contains indices outside the range 0 to {num_samples - 1}.')

    return training_samples, val_samples, test_samples


def split_file_indices(split_file: str, line_number: int, tokens: list[str]) -> np.ndarray:
    """The datafile line numbers on one line of a split-file

    Parameters
    ----------
    split_file : str
        The split-file (for error messages)
    line_number : int
        Which line of it (from 1)
    tokens : list of str
        The line, split on whitespace

    Returns
    -------
    numpy int array

    Raises
    ------
    ValueError
        If a token is not a whole number, naming the file and line
    """
    for token in tokens:
        if not SPLIT_FILE_NUMBER.fullmatch(token):
            raise ValueError(f"Line {line_number} of the split-file {split_file} holds '{token}', which is not a "
                             'whole number (a split-file lists datafile line numbers, counting from 0; is this a '
                             'datafile?)')
    return np.array([int(token) for token in tokens], dtype=int)


def write_split_file(split_file: str, training_samples: np.ndarray, val_samples: np.ndarray,
                     test_samples: np.ndarray) -> None:
    """Write training, validation and test indices to a split-file

    Parameters
    ----------
    split_file : str
        Path to write to
    training_samples, val_samples, test_samples : numpy int arrays
        Indices of each set (written in sorted order)
    """

    with open(split_file, 'w') as out:
        for indices in (training_samples, val_samples, test_samples):
            out.write(" ".join(np.sort(indices).astype('str')) + "\n")


def check_sets_not_empty(training_samples: np.ndarray, val_samples: np.ndarray, test_samples: np.ndarray,
                         source: str) -> None:
    """Raise if the training, validation or test set has no sequences

    Training needs all three: the training set to learn from, the validation set
    to choose the best epoch, and the test set to measure performance.

    Parameters
    ----------
    training_samples, val_samples, test_samples : numpy int arrays
        Indices of each set
    source : str
        Where the split came from, ending the error message (e.g. 'in split-file x.txt')

    Raises
    ------
    ValueError
        If any set is empty
    """
    empty = [name for name, samples in (('training', training_samples), ('validation', val_samples),
                                        ('test', test_samples)) if len(samples) == 0]
    if empty:
        sets = f'The {empty[0]} set is' if len(empty) == 1 else f"The {' and '.join(empty)} sets are"
        raise ValueError(f'{sets} empty {source}')


def load_and_split(data_file: str, task: Task, exclude_seq_id: bool = False, split_file: str | None = None,
                   percent_val: float = DEFAULT_SET_FRACTIONS[1], percent_test: float = DEFAULT_SET_FRACTIONS[2],
                   ignore_warnings: bool = False, save_splits_output: str | None = None,
                   matrix_file: str | None = None, assign_sets: SetAssigner | None = None
                   ) -> tuple[list[Sample], np.ndarray, np.ndarray, np.ndarray]:
    """Parse a datafile and decide which samples go in each set

    Parameters
    ----------
    data_file : str
        Path to the datafile
    task : Task
        The task the data is for
    exclude_seq_id : bool, optional
        True if the datafile has no sequence ID column
    split_file : str, optional
        Split-file assigning samples to sets. If None (default) samples are
        assigned randomly using `percent_val` and `percent_test`.
    percent_val, percent_test : float, optional
        Fractions (not percentages; the names are kept from earlier versions of
        PARROT) of the data assigned to the validation and test sets when no
        split-file is given (default 0.15 each)
    ignore_warnings : bool, optional
        If True, do not print dataset warnings
    save_splits_output : str, optional
        If given (and no split-file is used), write the split (random, or made
        by `assign_sets`) to this path
    matrix_file : str, optional
        Matrix tasks only: the .npz file holding each sequence's matrix (see parse_file())
    assign_sets : callable, optional
        If given (and no split-file is), decides the sets instead of a random
        split: it receives the parsed data and returns the (training,
        validation, test) indices, e.g. a split that keeps similar sequences
        together (see scripts/data_split.py). A sample may be left out of
        every set.

    Returns
    -------
    tuple
        (parsed data, training indices, validation indices, test indices)

    Raises
    ------
    IOExceptionParrot
        If the datafile (or matrix file) cannot be parsed (see parse_file())
    ValueError
        If the validation and test fractions are not usable (see
        check_split_fractions), the split-file is not valid (see
        read_split_file()), or the split-file or random split leaves the
        training, validation or test set empty
    """

    if split_file is None and assign_sets is None:
        check_split_fractions(percent_val, percent_test)
    data = parse_file(data_file, task, exclude_seq_id=exclude_seq_id, ignore_warnings=ignore_warnings,
                      matrix_file=matrix_file)

    if split_file is not None:
        training_samples, val_samples, test_samples = read_split_file(split_file, len(data))
        check_sets_not_empty(training_samples, val_samples, test_samples, f'in split-file {split_file}')
        return data, training_samples, val_samples, test_samples

    if assign_sets is not None:
        training_samples, val_samples, test_samples = assign_sets(data)
    else:
        training_samples, val_samples, test_samples = random_split_indices(len(data), percent_val, percent_test)
        check_sets_not_empty(training_samples, val_samples, test_samples,
                             f'when {len(data)} sequences are split with validation and test fractions of '
                             f'{percent_val} and {percent_test}. Use more data, larger fractions or a split-file.')
    if save_splits_output is not None:
        write_split_file(save_splits_output, training_samples, val_samples, test_samples)

    return data, training_samples, val_samples, test_samples


def split_data(data_file: str, task: Task, encoder: SequenceEncoder | None = None, exclude_seq_id: bool = False,
               split_file: str | None = None, percent_val: float = DEFAULT_SET_FRACTIONS[1],
               percent_test: float = DEFAULT_SET_FRACTIONS[2], ignore_warnings: bool = False,
               save_splits_output: str | None = None, matrix_file: str | None = None,
               assign_sets: SetAssigner | None = None) -> tuple[SequenceDataset, SequenceDataset, SequenceDataset]:
    """Divide a datafile into training, validation, and test datasets

    Parameters
    ----------
    data_file : str
        Path to the datafile
    task : Task
        The task the data is for
    encoder : SequenceEncoder, optional
        How to encode sequences (default one-hot)
    exclude_seq_id, split_file, percent_val, percent_test, ignore_warnings
        See load_and_split()
    save_splits_output, matrix_file, assign_sets
        See load_and_split()

    Returns
    -------
    tuple of SequenceDataset
        (training set, validation set, test set)

    Raises
    ------
    IOExceptionParrot
        If the datafile cannot be parsed (see load_and_split())
    ValueError
        If the split is not usable (see load_and_split())
    """

    data, training_samples, val_samples, test_samples = load_and_split(
        data_file, task, exclude_seq_id=exclude_seq_id, split_file=split_file, percent_val=percent_val,
        percent_test=percent_test, ignore_warnings=ignore_warnings, save_splits_output=save_splits_output,
        matrix_file=matrix_file, assign_sets=assign_sets)

    return (SequenceDataset(data, training_samples, encoder),
            SequenceDataset(data, val_samples, encoder),
            SequenceDataset(data, test_samples, encoder))


def share_out_groups(groups: Sequence[Any] | np.ndarray, fractions: Sequence[float]) -> np.ndarray:
    """Divide samples at random into parts of the given fractions, keeping each group's samples in one part

    Groups are shared out largest first (in random order among groups of the
    same size), each to the part furthest below its target size, so the parts
    are as close to their fractions as the groups allow.

    Parameters
    ----------
    groups : sequence
        The group of each sample (any values that can be compared, e.g. sequences)
    fractions : sequence of float
        Target fraction of the samples in each part

    Returns
    -------
    numpy int array
        The part (0, 1, ...) of each sample
    """
    labels = np.unique(np.asarray(groups), return_inverse=True)[1].reshape(-1)
    sizes = np.bincount(labels)
    order = np.random.permutation(len(sizes))
    order = order[np.argsort(-sizes[order], kind='stable')]

    targets = np.asarray(fractions, dtype=float) * len(labels)
    filled = np.zeros(len(targets))
    part_of_group = np.empty(len(sizes), dtype=int)
    for group in order:
        part = int(np.argmax(targets - filled))
        part_of_group[group] = part
        filled[part] += sizes[group]
    parts: np.ndarray = part_of_group[labels]
    return parts


def cross_validation_folds(samples: np.ndarray, n_folds: int,
                           groups: Sequence[Any] | np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Randomly divide sample indices into cross-validation folds, keeping each group in one fold

    Parameters
    ----------
    samples : numpy int array
        The sample indices to divide
    n_folds : int
        Number of folds, at least 2
    groups : sequence, optional
        The group of each sample: samples of a group are always held out
        together (e.g. their sequences, so identical sequences are never on
        both sides of a fold). By default every sample is its own group.

    Returns
    -------
    list of tuples of numpy int arrays
        For each fold, (training indices, held-out indices). Every sample is
        held out in exactly one fold.

    Raises
    ------
    ValueError
        If there are fewer than two folds, or fewer groups than folds
    """
    samples = np.asarray(samples)
    if n_folds < 2:
        raise ValueError(f'Cross-validation needs at least 2 folds, got {n_folds}')
    if groups is None:
        groups = np.arange(len(samples))
    n_groups = len(np.unique(np.asarray(groups)))
    if n_folds > n_groups:
        raise ValueError(f'Cannot make {n_folds} cross-validation folds from {n_groups} distinct sequences')

    fold_of_sample = share_out_groups(groups, [1 / n_folds] * n_folds)
    return [(np.sort(samples[fold_of_sample != fold]), np.sort(samples[fold_of_sample == fold]))
            for fold in range(n_folds)]


def identical_sequence_folds(data: list[Sample], samples: np.ndarray,
                             n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds that keep identical sequences in the same fold (see cross_validation_folds)

    Parameters
    ----------
    data : list
        Every parsed line of the datafile
    samples : numpy int array
        The sample indices to divide
    n_folds : int
        Number of folds, at least 2

    Returns
    -------
    list of tuples of numpy int arrays
        For each fold, (training indices, held-out indices)

    Raises
    ------
    ValueError
        If there are fewer than two folds, or fewer distinct sequences than folds
    """
    # An object array, as a NumPy string array pads every sequence to the length of the longest
    sequences = np.array([data[index][1] for index in samples], dtype=object)
    return cross_validation_folds(samples, n_folds, groups=sequences)


def split_data_cv(data_file: str, task: Task, encoder: SequenceEncoder | None = None, exclude_seq_id: bool = False,
                  split_file: str | None = None, percent_val: float = DEFAULT_SET_FRACTIONS[1],
                  percent_test: float = DEFAULT_SET_FRACTIONS[2], n_folds: int = 5, ignore_warnings: bool = False,
                  save_splits_output: str | None = None, matrix_file: str | None = None,
                  assign_sets: SetAssigner | None = None, assign_folds: FoldAssigner | None = None
                  ) -> tuple[list[tuple[SequenceDataset, SequenceDataset]], SequenceDataset, SequenceDataset,
                             SequenceDataset]:
    """Divide a datafile into training, validation and test sets plus cross-validation folds

    The cross-validation folds are made from the combined training and
    validation data; the test set is never part of any fold.

    Parameters
    ----------
    data_file, task, encoder, exclude_seq_id, split_file, percent_val, percent_test
        See split_data()
    ignore_warnings, save_splits_output, matrix_file, assign_sets
        See split_data()
    n_folds : int, optional
        Number of cross-validation folds (default 5)
    assign_folds : callable, optional
        Divides the training and validation samples into folds (see
        FoldAssigner); by default identical_sequence_folds(), which keeps
        identical sequences in the same fold

    Returns
    -------
    tuple
        (list of (fold training set, fold held-out set) pairs, training set,
        validation set, test set)

    Raises
    ------
    IOExceptionParrot
        If the datafile cannot be parsed (see load_and_split())
    ValueError
        If there are fewer than two folds, or more folds than training and
        validation sequences (or, with the default `assign_folds`, than
        distinct sequences among them), or the split is not usable (see
        load_and_split())
    """

    if n_folds < 2:
        raise ValueError(f'Cross-validation needs at least 2 folds, got {n_folds}')
    data, training_samples, val_samples, test_samples = load_and_split(
        data_file, task, exclude_seq_id=exclude_seq_id, split_file=split_file, percent_val=percent_val,
        percent_test=percent_test, ignore_warnings=ignore_warnings, save_splits_output=save_splits_output,
        matrix_file=matrix_file, assign_sets=assign_sets)

    cv_samples = np.append(training_samples, val_samples)
    if n_folds > len(cv_samples):
        raise ValueError(f'Cannot make {n_folds} cross-validation folds from {len(cv_samples)} training and '
                         'validation sequences')

    folds = (assign_folds or identical_sequence_folds)(data, cv_samples, n_folds)
    cv_sets = []
    for fold_training, fold_held_out in folds:
        cv_sets.append((SequenceDataset(data, fold_training, encoder), SequenceDataset(data, fold_held_out, encoder)))

    return (cv_sets, SequenceDataset(data, training_samples, encoder), SequenceDataset(data, val_samples, encoder),
            SequenceDataset(data, test_samples, encoder))
