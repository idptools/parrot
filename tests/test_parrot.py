"""
Unit and regression tests for the PARROT package. Note that these tests are by no means comprehensive.
For unexplained issues, please reach out on the GitHub page:
https://github.com/idptools/parrot/issues
"""

from __future__ import annotations

import pathlib
import sys
from typing import Callable, List

import pytest

# Import package, test suite, and other packages as needed
import parrot
from parrot import process_input_data as pid
from parrot.scripts import parrot_optimize, parrot_preprocess, parrot_train
from parrot.tools import class_balancing

# The example datasets that ship with the repo. We find them relative to this
# file (not the working directory) so the tests pass however pytest is invoked.
DATA_DIR = pathlib.Path(__file__).parent.parent.absolute() / "data"
SEQ_CLASS_DATASET = str(DATA_DIR / "seq_class_dataset.tsv")
RES_CLASS_DATASET = str(DATA_DIR / "res_class_dataset.tsv")


def run_cli(monkeypatch: pytest.MonkeyPatch, main_function: Callable[[], None], argv: List[str]) -> None:
    """Run one of PARROT's command-line tools in-process, as if called from the shell.

    We call the tool's ``main()`` directly with ``sys.argv`` swapped out, which is
    exactly what the installed console script does. (Reading the installed script
    and ``exec``-ing it doesn't work, because modern pip/uv scripts only call
    ``main()`` under ``if __name__ == "__main__":``, which is never true here.)

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        pytest's monkeypatch fixture, used so ``sys.argv`` is restored after the test.
    main_function : Callable[[], None]
        The tool's entry point, e.g. ``parrot_train.main``.
    argv : list of str
        The full command line, including the program name as the first element.

    Returns
    -------
    None
    """
    monkeypatch.setattr(sys, "argv", argv)
    main_function()


def test_parrot_imported() -> None:
    """Sample test, will always pass so long as import statement worked"""
    assert "parrot" in sys.modules


def test_noarg_train_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling parrot-train with no arguments should return an error"""
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, parrot_train.main, ["parrot-train"])


def test_train_invalid_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Calling parrot-train with invalid datatype arg should return an error"""
    argv = ["parrot-train", SEQ_CLASS_DATASET, str(tmp_path / "output_network.pt"),
            "-d", "gibberish", "-c", "4"]

    with pytest.raises(ValueError, match="--datatype"):
        run_cli(monkeypatch, parrot_train.main, argv)


def test_train_invalid_numclasses(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Calling parrot-train with invalid number of classes should return an error

    The dataset has classes 0, 1 and 2, so with ``-c 2`` the valid labels are 0 and 1.
    """
    argv = ["parrot-train", SEQ_CLASS_DATASET, str(tmp_path / "output_network.pt"),
            "-d", "sequence", "-c", "2"]

    with pytest.raises(ValueError, match="must be between 0 and 1"):
        run_cli(monkeypatch, parrot_train.main, argv)


def test_train_invalid_setFractions(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Calling parrot-train with --setFractions not summing to 1 should return an error"""
    argv = ["parrot-train", SEQ_CLASS_DATASET, str(tmp_path / "output_network.pt"),
            "-d", "sequence", "-c", "3", "--set-fractions", "0.8", "0.15", "0.15"]

    with pytest.raises(ValueError, match="Set fractions must sum to 1"):
        run_cli(monkeypatch, parrot_train.main, argv)


def test_noarg_optimize_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling parrot-optimize with no arguments should return an error"""
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, parrot_optimize.main, ["parrot-optimize"])


def test_optimize_invalid_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Calling parrot-optimize with invalid datatype arg should return an error"""
    argv = ["parrot-optimize", SEQ_CLASS_DATASET, str(tmp_path / "output_network.pt"),
            "-d", "gibberish", "-c", "4"]

    with pytest.raises(ValueError, match="--datatype"):
        run_cli(monkeypatch, parrot_optimize.main, argv)


def test_optimize_invalid_numclasses(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Calling parrot-optimize with invalid number of classes should return an error"""
    argv = ["parrot-optimize", SEQ_CLASS_DATASET, str(tmp_path / "output_network.pt"),
            "-d", "sequence", "-c", "2"]

    with pytest.raises(ValueError, match="must be between 0 and 1"):
        run_cli(monkeypatch, parrot_optimize.main, argv)


@pytest.mark.parametrize("extra_flags, expected_shuffle_data", [
    ([], True),                   # shuffling is on by default...
    (["--cb-shuffle-off"], False),  # ...and --cb-shuffle-off turns it off
])
def test_preprocess_cb_shuffle_off(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
                                   extra_flags: List[str], expected_shuffle_data: bool) -> None:
    """parrot-preprocess should only skip shuffling for residue class balancing if --cb-shuffle-off is passed"""
    received_kwargs = {}

    def fake_run_class_balance_residues(lines, **kwargs):
        # Record what parrot-preprocess asked for and hand the data back untouched,
        # in the same (lines, tracker) form the real function returns
        received_kwargs.update(kwargs)
        return lines, [1.0]

    monkeypatch.setattr(class_balancing, "run_class_balance_residues", fake_run_class_balance_residues)

    # parrot-preprocess writes class_balance_trace.csv into the working directory
    monkeypatch.chdir(tmp_path)

    argv = ["parrot-preprocess", RES_CLASS_DATASET, str(tmp_path / "balanced_dataset.tsv"),
            "-d", "residues", "-m", "classification", "--class-balance"] + extra_flags
    run_cli(monkeypatch, parrot_preprocess.main, argv)

    assert received_kwargs["shuffle_data"] is expected_shuffle_data


def test_split_data() -> None:
    """Test that split_data() function is working as intended"""
    train, val, test = pid.split_data(SEQ_CLASS_DATASET, datatype='sequence',
                                      problem_type='classification', num_classes=3)

    assert (len(train) == 210) and (len(val) == 45) and (len(test) == 45) and (len(train[0]) == 3)


def test_split_data_cv() -> None:
    """Test that split_data_cv() function is working as intended"""
    cvs, train, val, test = pid.split_data_cv(SEQ_CLASS_DATASET, datatype='sequence',
                                              problem_type='classification', num_classes=3)

    assert (len(train) == 210) and (len(val) == 45) and (len(test) == 45) and (
        len(train[0]) == 3) and (len(cvs) == 5) and (len(cvs[0]) == 2)
