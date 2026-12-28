"""Repeated group CV excludes outer labels from all selection, then refits every measurement."""

import csv
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from parrot import nested_cv as cv
from parrot import train_network
from parrot.checkpoint import load_network
from parrot.encode_sequence import get_encoder
from parrot.metrics import performance_metrics
from parrot.scripts import parrot_optimize, training_artifacts, training_parser
from parrot.scripts import nested_cv as cli
from parrot.tasks import Task
from parrot.training_control import TrainingOptions


TASK = Task('sequence', 1, target_names=('PBS', 'Triton'))


def samples():
    rng = np.random.default_rng(91)
    sequences = [''.join(rng.choice(list('AKDEFGLM'), size=12 + i % 5)) for i in range(24)]
    return [[f'p{i}', seq, np.array([i / 24, 5 + 2 * seq.count('K')])] for i, seq in enumerate(sequences)]


def files(tmp_path, classification=False):
    rows = samples()
    path = tmp_path / 'data.tsv'
    path.write_text(''.join(f'{row[0]} {row[1]} '
                            + (str(i % 3) if classification else ' '.join(map(str, row[2]))) + '\n'
                            for i, row in enumerate(rows)))
    groups = tmp_path / 'groups.txt'
    groups.write_text('# one label per data row\n' + ''.join(f'parent{i // 2}\n' for i in range(len(rows))))
    return path, groups


def command(tmp_path, classification=False):
    path, groups = files(tmp_path, classification)
    arch = 'linear' if classification else 'conditioned_mlp'
    task = ['--classification', '--num-classes', '3'] if classification else [
        '--regression', '--target-names', 'PBS', 'Triton', '--hidden-size', '8', '--dropout', '0']
    datatype = ['-d', 'sequence'] if classification else []
    return ['parrot-optimize', arch, '--input-file', path, '--output-network', tmp_path / 'final.pt',
            '--split', 'groups', '--group-file', groups, '--nested-cv', '3', '--cv-folds', '2', '--cv-repeats', '2',
            '--trials', '1', '--seed', '824', '--silent', *datatype, *task,
            *([] if classification else ['--epochs', '3', '--min-epochs', '1'])]


def test_nested_plans_preserve_groups_cover_every_row_and_are_reproducible():
    groups = np.repeat(np.arange(12), 2)
    plan, final, seed = cv.nested_plan(groups, 3, 2, 3, 824)
    again, _, same_seed = cv.nested_plan(groups, 3, 2, 3, 824)
    assert json.dumps(cli.json_value([asdict(f) for f in plan])) == json.dumps(
        cli.json_value([asdict(f) for f in again]))
    assert seed == same_seed
    for repeat in range(1, 4):
        held = []
        for fold in (f for f in plan if f.repeat == repeat):
            assert not set(groups[fold.train]) & set(groups[fold.test])
            assert set(fold.train) | set(fold.test) == set(range(24))
            for train, val in fold.inner:
                assert set(train) | set(val) == set(fold.train)
                assert not set(groups[train]) & set(groups[val])
                assert not (set(train) | set(val)) & set(fold.test)
            held.extend(fold.test)
        assert sorted(held) == list(range(24))
    assert not np.array_equal(plan[0].test, plan[3].test)
    assert len(final) == 2
    _, other_final, other_seed = cv.nested_plan(groups, 4, 2, 1, 824)
    assert other_seed == seed
    assert all(np.array_equal(train, other_train) and np.array_equal(held, other_held)
               for (train, held), (other_train, other_held) in zip(final, other_final))


@pytest.mark.parametrize('outer,inner,repeats', [(1, 2, 1), (3, 1, 1), (3, 2, 0), (20, 2, 1), (3, 12, 1)])
def test_invalid_fold_counts_fail_before_training(outer, inner, repeats):
    with pytest.raises(ValueError):
        cv.nested_plan(np.repeat(np.arange(12), 2), outer, inner, repeats, 824)


def test_repeats_randomize_membership_even_with_distinct_group_sizes():
    groups = np.repeat(np.arange(12), np.arange(1, 13))
    samples = np.arange(len(groups))
    first = cv.group_folds(samples, groups, 3, np.random.default_rng(824))
    second = cv.group_folds(samples, groups, 3, np.random.default_rng(825))
    assert {tuple(held) for _, held in first} != {tuple(held) for _, held in second}


def test_groups_merge_parents_and_duplicates_transitively(tmp_path):
    data = samples()
    data[2][1] = data[0][1]
    group_file = tmp_path / 'groups.txt'
    group_file.write_text(''.join(f'g{i // 2}\n' for i in range(24)))
    groups, _ = cli.make_groups(data, 'groups', str(group_file))
    assert len(set(groups[:4])) == 1  # duplicate links two parent groups, keeping both variants together
    assert len(set(groups)) == 11


def test_similarity_links_form_full_components_without_dropping_rows(monkeypatch):
    def search(sequences):
        return [SimpleNamespace(query=0, target=1, linked=True),
                SimpleNamespace(query=1, target=2, linked=True)]
    search.describe = lambda: 'mock sequence criterion'
    monkeypatch.setattr(cli, 'similarity_search', lambda method: search)
    groups, description = cli.make_groups(samples(), 'kmer', None)
    assert groups[0] == groups[1] == groups[2]
    assert len(groups) == 24 and len(set(groups)) == 22
    assert 'connected components' in description


@pytest.mark.parametrize('text', ['g\n', '\n', 'a b\n' * 24])
def test_group_file_requires_one_label_per_measurement(tmp_path, text):
    path = tmp_path / 'groups'
    path.write_text(text)
    with pytest.raises(ValueError, match='one nonempty group label'):
        cli.make_groups(samples(), 'groups', str(path))


def select(data, tmp_path, name):
    groups = np.repeat(np.arange(12), 2)
    folds = cv.group_folds(np.arange(16), groups, 2, np.random.default_rng(824))
    return cv.select_recipe(data, folds, get_encoder('onehot'), TASK, 'conditioned_mlp',
                            {'hidden_size': 8, 'dropout': 0.}, torch.device('cpu'), 1, 3, 1, 3, 8, 'length', {}, 824,
                            str(tmp_path / name), True)[0]


def test_outer_test_labels_cannot_affect_selection_or_locked_weights(tmp_path):
    original = samples()
    perturbed = [[row[0], row[1], row[2].copy()] for row in original]
    for row in perturbed[16:]:
        row[2] += 1e6
    recipe = select(original, tmp_path, 'first.tsv')
    other = select(perturbed, tmp_path, 'second.tsv')
    assert asdict(recipe) == asdict(other)
    kwargs = dict(samples=np.arange(16), encoder=get_encoder('onehot'), task=TASK, architecture='conditioned_mlp',
                  recipe=recipe, device=torch.device('cpu'), batch_size=8, batching='length', options={}, seed=825)
    net, history = cv.fit_locked(original, **kwargs)
    changed, _ = cv.fit_locked(perturbed, **kwargs)
    assert all(torch.equal(value, changed.state_dict()[key]) for key, value in net.state_dict().items())
    assert len(history) == recipe.epochs
    torch.testing.assert_close(net.target_mean, torch.tensor(np.asarray([row[2] for row in original[:16]]).mean(0),
                                                            dtype=torch.float32))


def test_locked_refit_consumes_all_rows_and_never_uses_validation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('A locked refit must not use validation for epoch selection')
    monkeypatch.setattr(train_network, 'validation_loss', forbidden)
    rows = samples()
    recipe = cv.LockedRecipe({'hidden_size': 8, 'dropout': 0.}, 2, [.001, .0001], [1, 2])
    net, history = cv.fit_locked(rows, np.arange(24), get_encoder('onehot'), TASK, 'conditioned_mlp', recipe,
                                 torch.device('cpu'), 7, 'length', {}, 824)
    assert [row['training_rows'] for row in history] == [24, 24]
    assert [row['learning_rate'] for row in history] == recipe.learning_rates
    torch.testing.assert_close(net.target_mean, torch.tensor(np.asarray([row[2] for row in rows]).mean(0),
                                                            dtype=torch.float32))


def test_nested_cli_accuracy_and_final_refit_are_separate(tmp_path, run_cli):
    run_cli(parrot_optimize.main, command(tmp_path))
    folder = tmp_path / 'final_nested_cv'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['status'] == 'complete' and manifest['rows'] == 24
    assert manifest['independent_groups'] == 12 and len(manifest['fold_plan']) == 6
    with (folder / 'oof_predictions.tsv').open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    assert len(rows) == 48
    summary = json.loads((folder / 'accuracy_summary.json').read_text())
    repeated = []
    for repeat in (1, 2):
        predictions = sorted([row for row in rows if int(row['repeat']) == repeat],
                             key=lambda row: int(row['data_row']))
        assert [int(row['data_row']) for row in predictions] == list(range(1, 25))
        metric = performance_metrics([np.asarray(json.loads(row['true_values'])) for row in predictions],
                                      [np.asarray(json.loads(row['predicted_values'])) for row in predictions], TASK)
        repeated.append(metric['PBS MAE'])
    assert summary['metrics']['PBS MAE']['mean'] == pytest.approx(np.mean(repeated))
    assert summary['metrics']['PBS MAE']['repeat_sd'] == pytest.approx(np.std(repeated, ddof=1))
    net, _ = load_network(str(tmp_path / 'final.pt'))
    torch.testing.assert_close(net.target_mean, torch.tensor(np.asarray([row[2] for row in samples()]).mean(0),
                                                            dtype=torch.float32))
    saved = torch.load(tmp_path / 'final.pt', weights_only=True)
    assert saved['metadata']['role'] == 'all_data_refit_no_independent_test_score'
    assert saved['metadata']['training_rows'] == 24
    info = (tmp_path / 'final_info.txt').read_text()
    assert 'no independent test score' in info
    # The provenance every info file carries: what was run, where, and in what precision
    assert 'Command: parrot-optimize ' in info and 'Device: CPU' in info
    assert 'Precision: float32 (TF32 turned off on NVIDIA GPUs)' in info and 'AMP dtype' not in info
    assert not (tmp_path / 'final_performance_stats.txt').exists()
    assert (folder / 'repeat_1' / 'oof_predictions.tsv').is_file()
    for fold in manifest['fold_plan']:
        model, _ = load_network(str(folder / f'repeat_{fold["repeat"]}' / f'fold_{fold["fold"]}' / 'model.pt'))
        expected = np.asarray([samples()[i][2] for i in fold['train']]).mean(0)
        torch.testing.assert_close(model.target_mean, torch.tensor(expected, dtype=torch.float32))


def test_classical_classification_nested_workflow(tmp_path, run_cli):
    run_cli(parrot_optimize.main, command(tmp_path, classification=True))
    summary = json.loads((tmp_path / 'final_nested_cv' / 'accuracy_summary.json').read_text())
    assert 0 <= summary['metrics']['Accuracy']['mean'] <= 1
    model, _ = load_network(str(tmp_path / 'final.pt'))
    assert model.task.is_classification


@pytest.mark.parametrize('flags,match', [(['--nested-cv', '1'], 'outer folds'),
                                       (['--cv-repeats', '0'], 'at least 1'),
                                       (['--set-fractions', '.7', '.15', '.15'], 'all rows'),
                                       (['--checkpoint'], 'checkpoint/resume'),
                                       (['--recover-nonfinite', '1'], 'recover-nonfinite'),
                                       (['--split', 'groups', '--group-file', 'missing'], 'Group file')])
def test_nested_incompatible_options_fail_early(tmp_path, run_cli, flags, match):
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        run_cli(parrot_optimize.main, [*command(tmp_path), *flags])
    assert not (tmp_path / 'final.pt').exists()
    assert not (tmp_path / 'final_nested_cv').exists()


def test_new_options_leave_ordinary_search_checkpoint_arguments_compatible():
    args = training_parser.parse_arguments(parrot_optimize.build_parser(), [
        'brnn', '--input-file', 'data', '--output-network', 'net', '--split', 'random', '-d', 'sequence',
        '--regression'])
    normalized = training_artifacts.normalized_arguments(args)
    assert not {'nested_cv', 'cv_repeats', 'group_file'} & set(normalized)


def test_lr_schedule_is_selected_inside_folds_and_replayed(tmp_path):
    rows = samples()
    groups = np.repeat(np.arange(12), 2)
    folds = cv.group_folds(np.arange(24), groups, 2, np.random.default_rng(824))
    policy = TrainingOptions(lr_schedule='exponential', lr_gamma=.5)
    recipe, history = cv.select_recipe(rows, folds, get_encoder('onehot'), TASK, 'conditioned_mlp',
                                       {'hidden_size': 8, 'dropout': 0.}, torch.device('cpu'), 1, 3, 1, 3, 8, 'length',
                                       {'training_options': policy}, 824, str(tmp_path / 'trials.tsv'), True)
    assert recipe.learning_rates == pytest.approx([.001 * .5**i for i in range(recipe.epochs)])
    assert history


def test_residue_regression_nested_workflow(tmp_path, run_cli):
    path, groups = files(tmp_path)
    path.write_text(''.join(f'{row[0]} {row[1]} ' + ' '.join(['0.2'] * len(row[1])) + '\n' for row in samples()))
    run_cli(parrot_optimize.main, ['parrot-optimize', 'composition', '--input-file', path,
                                  '--output-network', tmp_path / 'final.pt', '--split', 'groups',
                                  '--group-file', groups, '-d', 'residues', '--regression', '--nested-cv', '2',
                                  '--cv-folds', '2', '--trials', '1', '--epochs', '2', '--min-epochs', '1',
                                  '--hidden-size', '8', '--silent', '--seed', '824', '--equal-protein-weighting'])
    summary = json.loads((tmp_path / 'final_nested_cv' / 'accuracy_summary.json').read_text())
    assert summary['metrics']['MAE']['mean'] is not None


def test_nested_failure_is_recorded_without_publishing_final_model(tmp_path, run_cli, monkeypatch):
    def failed(*args, **kwargs):
        raise ValueError('simulated failed inner search')
    monkeypatch.setattr(cv, 'select_recipe', failed)
    with pytest.raises(ValueError, match='simulated failed'):
        run_cli(parrot_optimize.main, command(tmp_path))
    manifest = json.loads((tmp_path / 'final_nested_cv' / 'manifest.json').read_text())
    assert manifest['status'] == 'failed' and 'simulated failed' in manifest['failure']
    assert not (tmp_path / 'final.pt').exists()
    assert not (tmp_path / 'final_nested_cv' / 'accuracy_summary.json').exists()


def test_interrupted_study_is_not_left_marked_as_running(tmp_path, run_cli, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(cv, 'select_recipe', interrupted)
    with pytest.raises((KeyboardInterrupt, SystemExit)):
        run_cli(parrot_optimize.main, command(tmp_path))
    manifest = json.loads((tmp_path/'final_nested_cv'/'manifest.json').read_text())
    assert manifest['status'] == 'failed' and 'KeyboardInterrupt' in manifest['failure']


def test_nested_refuses_existing_results(tmp_path, run_cli):
    args = command(tmp_path)
    run_cli(parrot_optimize.main, args)
    original = (tmp_path / 'final_nested_cv' / 'manifest.json').read_bytes()
    with pytest.raises(ValueError, match='output already exists'):
        run_cli(parrot_optimize.main, args)
    assert original == (tmp_path / 'final_nested_cv' / 'manifest.json').read_bytes()
