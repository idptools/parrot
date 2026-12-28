"""Staged paired regression, independent kernel checks, safe persistence, and leakage isolation."""
from dataclasses import asdict
import json
import shutil

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge
import torch

from parrot import conditioned_blending as blending
from parrot import conditioned_kernels as kernels
from parrot import nested_cv as cv
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.checkpoint import load_network, save_network
from parrot.encode_sequence import get_encoder
from parrot.py_predictor import Predictor
from parrot.scripts import parrot_optimize, parrot_train
from parrot.scripts import common, conditioned_refit, training_parser
from parrot.tasks import Task

from tests.test_nested_cv import command as nested_command, samples


TASK = Task('sequence', 1, target_names=('y1', 'y2'))
ENCODER = get_encoder('onehot')
CHOICES = [dict(alpha=.1, gamma=.5, neural_weight=.3), dict(alpha=.1, gamma=.5, neural_weight=.7)]
OPTIONS = dict(kernel_alpha=.1, kernel_gamma=.5, kernel_link='identity', kernel_search=False)


def fitted():
    rows = samples()
    recipe = cv.LockedRecipe({'hidden_size': 8, 'dropout': 0.}, 2, [.001, .001], [2, 2])
    neural, _ = cv.fit_locked(rows, np.arange(16), ENCODER, TASK, 'conditioned_mlp', recipe,
                              torch.device('cpu'), 8, 'length', {}, 824)
    x = blending.pooled_features(rows, np.arange(16), ENCODER, TASK, 8)
    return blending.assemble(neural, x, blending.targets(rows, np.arange(16)), CHOICES, OPTIONS)


def test_kernel_predictions_agree_with_independent_sklearn_solver():
    rng = np.random.default_rng(17)
    x, query, y = rng.normal(size=(15, 5)), rng.normal(size=(7, 5)), rng.normal(size=(15, 2))
    state = kernels.fit_state(x, y, CHOICES, 'identity')
    reference = (x-x.mean(0))/x.std(0)
    normalized_y = (y-y.mean(0))/y.std(0)
    other = KernelRidge(alpha=.1, kernel='rbf', gamma=.5/x.shape[1]).fit(reference, normalized_y)
    expected = other.predict((query-x.mean(0))/x.std(0))*y.std(0)+y.mean(0)
    np.testing.assert_allclose(kernels.predict_state(state, query, batch_size=3), expected, atol=1e-10)
    np.testing.assert_allclose(state['feature_mean'], x.mean(0))
    np.testing.assert_allclose(state['target_center'], y.mean(0))


def test_logit_boundaries_and_generic_identity_are_distinct():
    y = np.asarray([[0., 1.], [.25, .75], [.5, .5]])
    np.testing.assert_allclose(kernels.inverse_targets(kernels.linked_targets(y, 'logit'), 'logit'), y, atol=1e-12)
    with pytest.raises(ValueError, match='fractions'):
        kernels.linked_targets(y+1, 'logit')
    np.testing.assert_array_equal(kernels.inverse_targets(y+2, 'identity'), y+2)


def test_blend_weights_can_choose_different_endpoints_per_target():
    neural = np.array([[0., .2], [.3, .4], [.6, .9]])
    kernel = np.array([[.1, .3], [.2, .5], [.8, .7]])
    truth = np.column_stack((neural[:, 0], kernel[:, 1]))
    choices = kernels.select_weights(truth, neural, [kernel], [(.1, .5)])
    assert choices[0]['neural_weight'] == pytest.approx(1.)
    assert choices[1]['neural_weight'] == pytest.approx(0.)
    truth = .3*neural+.7*kernel
    choices = kernels.select_weights(truth, neural, [kernel], [(.1, .5)])
    assert all(choice['neural_weight'] == pytest.approx(.3) for choice in choices)


def test_equal_components_default_to_neural_only():
    y = np.array([[0., 1.], [.5, .2]])
    choices = kernels.select_weights(y, y, [y], [(.1, .5)])
    assert [c['neural_weight'] for c in choices] == [1., 1.]


def test_empty_unfitted_and_malformed_states_fail_clearly():
    net = build_network('conditioned_mlp_blend', 20, TASK)
    with pytest.raises(ValueError, match='Fit both'):
        net(torch.zeros(1, 2, 20))
    with pytest.raises(ValueError, match='staged fitting'):
        net.prepare_training(None)
    with pytest.raises(ValueError, match='one valid'):
        kernels.fit_state(np.ones((3, 4)), np.ones((3, 2)), CHOICES[:1], 'identity')
    with pytest.raises(ValueError, match='reference features'):
        net.set_extra_state(dict(version=1, link='identity', reference=torch.zeros(3, 99)))


def test_wrapper_keeps_conditioned_neural_path_and_blends_final_outputs():
    model = fitted()
    raw = ENCODER.encode('AKDEG').float().unsqueeze(0)
    with torch.inference_mode():
        neural = model.neural(raw)
        features = model.neural.pooled_features(raw).numpy()
        kernel = kernels.predict_state(model.kernel_state, features)
        predicted = model(raw).numpy()
    expected = np.array([.3, .7])*neural.numpy() + np.array([.7, .3])*kernel
    np.testing.assert_allclose(predicted, expected, atol=2e-6)
    assert predicted[0, 1] > 1  # identity link retains arbitrary regression units
    padded = torch.cat((raw, torch.full((1, 7, 20), float('nan'))), dim=1)
    torch.testing.assert_close(model(raw), model(padded, torch.tensor([5])))


def test_checkpoint_weights_only_and_standard_predictor_roundtrip(tmp_path):
    model = fitted()
    path = str(tmp_path/'blend.pt')
    save_network(path, model, ENCODER)
    saved = torch.load(path, weights_only=True)
    assert saved['architecture'] == 'conditioned_mlp_blend'
    assert saved['state_dict']['_extra_state']['reference'].dtype == torch.float64
    restored, _ = load_network(path)
    raw = ENCODER.encode('AKDEG').float().unsqueeze(0)
    torch.testing.assert_close(model(raw), restored(raw), rtol=0, atol=0)
    predictor = Predictor(path, device='cpu')
    np.testing.assert_allclose(predictor.predict('AKDEG'), model(raw).detach().numpy()[0], atol=2e-6)
    restored.to('meta')
    assert restored.kernel_state['reference'].device.type == 'cpu'


def select(rows, tmp_path, name):
    groups = np.repeat(np.arange(12), 2)
    folds = cv.group_folds(np.arange(16), groups, 2, np.random.default_rng(824))
    return cv.select_recipe(rows, folds, ENCODER, TASK, 'conditioned_mlp_blend',
        {'hidden_size': 8, 'dropout': 0., 'kernel_search': False}, torch.device('cpu'),
        1, 3, 1, 3, 8, 'length', {}, 824, str(tmp_path/name), True)[0]


def test_outer_labels_do_not_affect_neural_kernel_or_calibration(tmp_path):
    rows = samples()
    changed = [[row[0], row[1], row[2].copy()] for row in rows]
    for row in changed[16:]:
        row[2] += 1e6
    first, second = select(rows, tmp_path, 'a.tsv'), select(changed, tmp_path, 'b.tsv')
    assert asdict(first) == asdict(second)
    assert all(not set(fold['held_indices']) & set(range(16, 24)) for fold in first.calibration_folds)
    a, _ = cv.fit_locked(rows, np.arange(16), ENCODER, TASK, 'conditioned_mlp_blend', first,
                         torch.device('cpu'), 8, 'length', {}, 825)
    b, _ = cv.fit_locked(changed, np.arange(16), ENCODER, TASK, 'conditioned_mlp_blend', second,
                         torch.device('cpu'), 8, 'length', {}, 825)
    assert all(torch.equal(value, b.neural.state_dict()[key]) for key, value in a.neural.state_dict().items())
    for key in ['reference', 'coefficients', 'neural_weights', 'target_center']:
        torch.testing.assert_close(a.kernel_state[key], b.kernel_state[key], rtol=0, atol=0)
    np.testing.assert_allclose(a.target_mean, blending.targets(rows, np.arange(16)).mean(0), atol=1e-6)


def test_neural_component_matches_unblended_locked_fit(tmp_path):
    rows = samples()
    recipe = select(rows, tmp_path, 'select.tsv')
    neural_recipe = cv.LockedRecipe(recipe.values, recipe.epochs, recipe.learning_rates, recipe.inner_best_epochs)
    pure, _ = cv.fit_locked(rows, np.arange(16), ENCODER, TASK, 'conditioned_mlp', neural_recipe,
                            torch.device('cpu'), 8, 'length', {}, 825)
    blend, _ = cv.fit_locked(rows, np.arange(16), ENCODER, TASK, 'conditioned_mlp_blend', recipe,
                             torch.device('cpu'), 8, 'length', {}, 825)
    assert all(torch.equal(value, blend.neural.state_dict()[key]) for key, value in pure.state_dict().items())


@pytest.mark.parametrize('program,extra', [(parrot_train, []),
                                         (parrot_train, ['--recover-nonfinite', '2']),
                                         (parrot_optimize, ['--trials', '1', '--min-epochs', '1']),
                                         (parrot_optimize, ['--trials', '1', '--min-epochs', '1', '--cv-folds', '2'])])
def test_ordinary_cli_staged_fit_and_predictions(tmp_path, run_cli, program, extra):
    path = tmp_path/'data.tsv'
    rows = samples()
    path.write_text(''.join(f'{r[0]} {r[1]} {r[2][0]} {r[2][1]}\n' for r in rows))
    split = tmp_path/'split.txt'
    pid.write_split_file(str(split), np.arange(16), np.arange(16, 20), np.arange(20, 24))
    run_cli(program.main, [program.PROGRAM_NAME, 'conditioned_mlp_blend', '--input-file', path,
        '--output-network', tmp_path/'model.pt', '--split', split, '--regression', '--target-names', 'y1', 'y2',
        '--epochs', '2', '--hidden-size', '8', '--kernel-search-off', '--silent', '--seed', '824', *extra])
    model, _ = load_network(str(tmp_path/'model.pt'))
    expected_rows = 16 if program == parrot_train else 20
    assert len(model.kernel_state['reference']) == expected_rows
    assert (tmp_path/'model_blend_selection.json').exists()
    assert 'y1 MAE' in (tmp_path/'model_performance_stats.txt').read_text()
    # The info file is as complete as other architectures', and lists every file written
    info = (tmp_path/'model_info.txt').read_text()
    for entry in ('command ', 'input file SHA-256', 'PARROT version', 'optimizer ', 'y1 blend', 'test y1 MAE',
                  'fitting time'):
        assert f'\n{entry}' in info
    files = [path for path in tmp_path.iterdir() if path.name.startswith('model')]
    assert all(str(path) in info for path in files if path.name != 'model_info.txt')
    assert Predictor(str(tmp_path/'model.pt'), device='cpu').predict('AKDEG').shape == (2,)


@pytest.mark.parametrize('folds', [[], ['--cv-folds', '2']])
@pytest.mark.parametrize('recovery', [['--recover-nonfinite'], ['--recover-nonfinite', '2']])
def test_ordinary_optimization_rejects_recovery_before_preparing_data(tmp_path, run_cli, monkeypatch, folds, recovery):
    def unexpected(*args, **kwargs):
        pytest.fail('Unsupported recovery must be rejected before preparing data or encodings')

    monkeypatch.setattr(common, 'prepare_training_run', unexpected)
    with pytest.raises(ValueError, match='locked refits do not support --recover-nonfinite'):
        run_cli(parrot_optimize.main, ['parrot-optimize', 'conditioned_mlp_blend', '--input-file', 'missing.tsv',
            '--output-network', tmp_path/'model.pt', '--split', 'random', '--regression', '--silent',
            *folds, *recovery])
    assert not list(tmp_path.iterdir())


def test_nested_cli_blend_and_single_production_refit(tmp_path, run_cli, monkeypatch):
    args = nested_command(tmp_path)
    args[1] = 'conditioned_mlp_blend'
    run_cli(parrot_optimize.main, [*args, '--kernel-search-off', '--optimizer', 'adamw',
                                  '--weight-decay', '.02', '--batch', '8', '--check-finite-gradients'])
    manifest = json.loads((tmp_path/'final_nested_cv'/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert manifest['architecture'] == 'conditioned_mlp_blend'
    recipe = json.loads((tmp_path/'final_nested_cv'/'final_refit'/'selection.json').read_text())
    assert len(recipe['kernel_choices']) == 2 and len(recipe['calibration_folds']) == 2
    model, _ = load_network(str(tmp_path/'final.pt'))
    assert len(model.kernel_state['reference']) == 24

    # Paths saved during selection can become obsolete when a study is moved.
    directory = tmp_path/'moved_study'
    shutil.move(tmp_path/'final_nested_cv', directory)
    data_file = tmp_path/'relocated_data.tsv'
    (tmp_path/'data.tsv').rename(data_file)

    def no_selection(*args, **kwargs):
        pytest.fail('Production replay must not run search or calibration')

    monkeypatch.setattr(cv, 'select_recipe', no_selection)
    monkeypatch.setattr(blending, 'select_recipe', no_selection)
    original_fit = blending.fit_locked
    fitted_rows = []

    def record_fit(data, samples, *args, **kwargs):
        fitted_rows.append(samples.tolist())
        return original_fit(data, samples, *args, **kwargs)

    monkeypatch.setattr(blending, 'fit_locked', record_fit)
    command = ['parrot-train', 'conditioned_mlp_blend', '--input-file', data_file,
               '--output-network', tmp_path/'retrained.pt', '--refit-from', directory, '--regression', '--silent']
    run_cli(parrot_train.main, command)
    replay, _ = load_network(str(tmp_path/'retrained.pt'))
    assert fitted_rows == [list(range(24))]
    # The saved seed, AdamW settings, batching, schedule and kernel weights are replayed exactly.
    torch.testing.assert_close(replay.neural.state_dict(), model.neural.state_dict(), rtol=0, atol=0)
    for key, value in model.kernel_state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(replay.kernel_state[key], value, rtol=0, atol=0)
        else:
            assert replay.kernel_state[key] == value
    record = json.loads((tmp_path/'retrained_refit.json').read_text())
    assert record['training_options']['optimizer'] == 'adamw'
    assert record['training_options']['weight_decay'] == .02
    assert record['batch'] == 8 and record['training_rows'] == 24
    assert Predictor(str(tmp_path/'retrained.pt'), device='cpu').predict('AKDEG').shape == (2,)
    info = (tmp_path/'retrained_info.txt').read_text()
    assert 'Command: parrot-train ' in info and 'Device: CPU' in info
    assert 'Precision: float32 (TF32 turned off on NVIDIA GPUs)' in info and 'AMP dtype' not in info
    assert not (tmp_path/'retrained_nested_cv').exists()
    assert not (tmp_path/'retrained_performance_stats.txt').exists()
    with pytest.raises(ValueError, match='output already exists'):
        run_cli(parrot_train.main, command)
    data_file.write_text(data_file.read_text()+'new AKDE 0.2 0.5\n')
    command[command.index('--output-network')+1] = tmp_path/'changed.pt'
    with pytest.raises(ValueError, match='Input differs'):
        run_cli(parrot_train.main, command)
    assert not (tmp_path/'changed.pt').exists()


@pytest.mark.parametrize('extra', [['--epochs', '24'], ['--kernel-link', 'logit'], ['--encode', 'onehot'],
                                 ['--batch', '32'], ['--checkpoint'], ['--optimizer', 'adamw'],
                                 ['--epochs=24'], ['--epo=24'], ['-e24']])
def test_production_refit_rejects_settings_that_would_be_ignored(extra):
    with pytest.raises(SystemExit):
        training_parser.parse_arguments(parrot_train.build_parser(), ['conditioned_mlp_blend', '--input-file',
            'data.tsv', '--output-network', 'final.pt', '--refit-from', 'study', '--regression', *extra])


@pytest.mark.parametrize('program,architecture,extra', [(parrot_optimize, 'conditioned_mlp_blend', []),
    (parrot_train, 'conditioned_mlp', []), (parrot_train, 'brnn', ['-d', 'sequence'])])
def test_refit_option_is_specific_to_blended_training(program, architecture, extra):
    with pytest.raises(SystemExit):
        training_parser.parse_arguments(program.build_parser(), [architecture, '--input-file', 'data.tsv',
            '--output-network', 'model.pt', '--split', 'random', '--regression', '--refit-from', 'study', *extra])


def test_refit_accepts_the_options_of_the_new_run():
    args = training_parser.parse_arguments(parrot_train.build_parser(), ['conditioned_mlp_blend', '--input-file',
        'data.tsv', '--output-network', 'final.pt', '--refit-from', 'study', '--regression', '--seed', '5',
        '--device', 'cpu', '--embedding-cache', 'cache', '-w', '-v'])
    assert args.refit_from == 'study' and args.seed == 5


def test_refit_error_names_every_refused_option(capsys):
    with pytest.raises(SystemExit):
        training_parser.parse_arguments(parrot_train.build_parser(), ['conditioned_mlp_blend', '--input-file',
            'data.tsv', '--output-network', 'final.pt', '--refit-from', 'study', '--regression', '-e24',
            '--kernel-search-off'])
    assert '--epochs, --kernel-search-off cannot be combined with --refit-from' in capsys.readouterr().err


def test_training_writes_the_learning_rate_history(tmp_path, run_cli):
    path = tmp_path/'data.tsv'
    path.write_text(''.join(f'{r[0]} {r[1]} {r[2][0]} {r[2][1]}\n' for r in samples()))
    run_cli(parrot_train.main, ['parrot-train', 'conditioned_mlp_blend', '--input-file', path, '--output-network',
        tmp_path/'model.pt', '--split', 'random', '--regression', '--epochs', '3', '--hidden-size', '8',
        '--lr-schedule', 'exponential', '--lr-gamma', '.5', '--silent', '--seed', '824'])
    header, *rows = (tmp_path/'model_training_history.tsv').read_text().splitlines()
    rates = [float(row.split('\t')[header.split('\t').index('learning_rate')]) for row in rows]
    assert rates == pytest.approx([.001, .0005, .00025])


def test_refit_cannot_split_or_accept_an_incomplete_study(tmp_path):
    with pytest.raises(SystemExit):
        training_parser.parse_arguments(parrot_train.build_parser(), ['conditioned_mlp_blend', '--input-file',
            'data.tsv', '--output-network', 'model.pt', '--split', 'random', '--regression', '--refit-from', 'study'])
    (tmp_path/'final_refit').mkdir()
    (tmp_path/'manifest.json').write_text(json.dumps(dict(status='failed')))
    (tmp_path/'final_refit'/'selection.json').write_text(json.dumps(dict(role='all_data_selection')))
    with pytest.raises(ValueError, match='completed nested-CV study'):
        conditioned_refit.read_recipe(tmp_path, 'conditioned_mlp_blend')
