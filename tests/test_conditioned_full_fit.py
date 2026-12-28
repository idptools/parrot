"""Standalone full-data training accepts explicit settings and never opens study artifacts."""

import csv
import json

import numpy as np
import pytest
import torch

from parrot import conditioned_blending as blending, conditioned_kernels as kernels, nested_cv as cv
from parrot import process_input_data as pid
from parrot.checkpoint import load_network
from parrot.parrot_exceptions import IOExceptionParrot
from parrot.py_predictor import Predictor
from parrot.scripts import conditioned_refit, parrot_cvsplit, parrot_train, training_parser
from parrot.tasks import Task


TASK = Task('sequence', 1, target_names=('y1', 'y2'))


def csv_data(tmp_path):
    path = tmp_path/'measurements.csv'
    rng = np.random.default_rng(91)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sequence', 'y1', 'y2'])
        for i in range(24):
            sequence = ''.join(rng.choice(list('AKDEFGLM'), size=12+i % 5))
            writer.writerow([sequence, i/24, (24-i)/24])
    return path


def command(path, output):
    return ['parrot-train', 'conditioned_mlp_blend', '--input-file', path, '--output-network', output,
            '--fit-all', '--regression', '--target-names', 'y1', 'y2', '--hidden-size', '8', '--dropout', '.12',
            '--learning-rate', '.0008', '--epochs', '3', '--batch', '8', '--optimizer', 'adamw',
            '--weight-decay', '.02', '--kernel-alpha', '.3', '--kernel-gamma', '.7', '--kernel-link', 'logit',
            '--blend-weights', '.2', '.8', '--seed', '824', '--device', 'cpu', '--silent']


def test_standalone_fit_uses_all_csv_rows_and_fixed_weights(tmp_path, run_cli, monkeypatch):
    path = csv_data(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail('Standalone full-data fitting must not read a study, split, search or calibrate')

    monkeypatch.setattr(conditioned_refit, 'read_recipe', forbidden)
    monkeypatch.setattr(cv, 'select_recipe', forbidden)
    monkeypatch.setattr(blending, 'select_recipe', forbidden)
    monkeypatch.setattr(kernels, 'select_weights', forbidden)
    monkeypatch.setattr(pid, 'split_data', forbidden)
    fitted_rows = []
    original = blending.fit_locked

    def record(data, samples, *args, **kwargs):
        fitted_rows.append(samples.tolist())
        return original(data, samples, *args, **kwargs)

    monkeypatch.setattr(blending, 'fit_locked', record)
    run_cli(parrot_train.main, command(path, tmp_path/'model.pt'))
    assert fitted_rows == [list(range(24))]
    model, _ = load_network(str(tmp_path/'model.pt'))
    np.testing.assert_allclose(model.target_mean, [np.mean(np.arange(24)/24), np.mean((24-np.arange(24))/24)])
    np.testing.assert_array_equal(model.kernel_state['neural_weights'], [.2, .8])
    assert len(model.kernel_state['reference']) == 24
    assert all(choice == dict(alpha=.3, gamma=.7, neural_weight=weight)
               for choice, weight in zip(model.kernel_state['choices'], [.2, .8]))
    record = json.loads((tmp_path/'model_fit.json').read_text())
    assert record['settings_source'] == 'explicit_cli_arguments'
    assert record['training_options']['optimizer'] == 'adamw'
    assert record['training_options']['weight_decay'] == .02
    assert record['recipe']['learning_rates'] == [.0008]*3
    assert record['recipe']['calibration_folds'] == []
    assert record['recipe']['kernel_options']['kernel_search'] is False
    history = list(csv.DictReader((tmp_path/'model_training_history.tsv').open(), delimiter='\t'))
    assert len(history) == 3 and all(int(row['training_rows']) == 24 for row in history)
    info = (tmp_path/'model_info.txt').read_text()
    assert 'Command: parrot-train ' in info and 'Device: CPU' in info
    assert 'Precision: float32 (TF32 turned off on NVIDIA GPUs)' in info and 'AMP dtype' not in info
    assert not (tmp_path/'model_nested_cv').exists()
    assert not (tmp_path/'model_performance_stats.txt').exists()

    # Identical settings reproduce the full fit; no old checkpoint is needed for a new fit.
    run_cli(parrot_train.main, command(path, tmp_path/'again.pt'))
    again, _ = load_network(str(tmp_path/'again.pt'))
    torch.testing.assert_close(again.neural.state_dict(), model.neural.state_dict(), rtol=0, atol=0)
    path.unlink()
    assert Predictor(str(tmp_path/'model.pt'), device='cpu').predict('AKDEG').shape == (2,)


@pytest.mark.parametrize('extra', [[], ['--blend-weights', '-.1', '.5'], ['--blend-weights', '.5', '1.1'],
    ['--blend-weights', 'nan', '.5'], ['--blend-weights', '.5', '.5', '--stop', 'auto'],
    ['--blend-weights', '.5', '.5', '--lr-schedule', 'plateau'],
    ['--blend-weights', '.5', '.5', '--lr-warmup-epochs', '1'],
    ['--blend-weights', '.5', '.5', '--set-fractions', '.7', '.15', '.15'],
    ['--blend-weights', '.5', '.5', '--checkpoint'], ['--blend-weights', '.5', '.5', '--recover-nonfinite']])
def test_full_fit_rejects_unevaluable_or_invalid_settings(tmp_path, run_cli, extra):
    with pytest.raises(ValueError):
        run_cli(parrot_train.main, ['parrot-train', 'conditioned_mlp_blend', '--input-file', 'nonexistent.tsv',
            '--output-network', tmp_path/'model.pt', '--fit-all', '--regression', *extra])
    assert not list(tmp_path.iterdir())


def test_full_fit_is_an_explicit_alternative_to_split_or_replay():
    base = ['conditioned_mlp_blend', '--input-file', 'data.tsv', '--output-network', 'model.pt', '--regression']
    for flags in [['--fit-all', '--split', 'random'], ['--fit-all', '--refit-from', 'study'],
                  ['--split', 'random', '--blend-weights', '.5', '.5']]:
        with pytest.raises(SystemExit):
            training_parser.parse_arguments(parrot_train.build_parser(), [*base, *flags])


@pytest.mark.parametrize('body', ['sequence,y1,y1\nAKDE,.1,.2\n', 'sequence,y1\nAKDE,.1\n',
                                'sequence,y1,y2\nAKDE,.1\n', 'sequence,y1,y2\nAKDE,,.2\n',
                                'sequence,y1,y2\nAKDE,nan,.2\n'])
def test_paired_csv_rejects_ambiguous_or_missing_values(tmp_path, body):
    path = tmp_path/'data.csv'
    path.write_text(body)
    with pytest.raises(ValueError):
        pid.parse_file(str(path), TASK, ignore_warnings=True)


def test_paired_csv_names_the_row_without_a_sequence(tmp_path):
    path = tmp_path/'data.csv'
    path.write_text('sequence,y1,y2\nAKDE,1,2\n,3,4\n')
    with pytest.raises(IOExceptionParrot, match='CSV data row 2 has no sequence'):
        pid.parse_file(str(path), TASK, ignore_warnings=True)


def test_cvsplit_reads_the_same_rows_of_a_paired_csv(tmp_path, run_cli):
    path = csv_data(tmp_path)
    run_cli(parrot_cvsplit.main, ['parrot-cvsplit', path, tmp_path/'folds', '-k', '3', '--seed', '1'])
    data = pid.parse_file(str(path), TASK, ignore_warnings=True)
    held_out = [pid.read_split_file(str(tmp_path/f'folds_cv{fold}.txt'), len(data))[2] for fold in range(3)]
    assert sorted(np.concatenate(held_out)) == list(range(len(data)))
    assert parrot_cvsplit.datafile_sequences(str(path), False) == [row[1] for row in data]


def test_paired_csv_uses_named_target_order_and_optional_ids(tmp_path):
    path = tmp_path/'data.csv'
    path.write_text('\ufeffID,y2,sequence,y1,notes\n"protein,one",.8,AKDE,.2,"a,b"\n')
    rows = pid.parse_file(str(path), TASK, ignore_warnings=True)
    assert rows[0][:2] == ['protein,one', 'AKDE']
    np.testing.assert_array_equal(rows[0][2], [.2, .8])
    assert pid.parse_file(str(path), TASK, exclude_seq_id=True, ignore_warnings=True)[0][0] == ''
    path.write_text('p1 AKDE .2 .8\n')
    assert pid.parse_file(str(path), TASK, ignore_warnings=True)[0][:2] == ['p1', 'AKDE']
