"""Joint regression behavior, isolated CLI options, and compatibility with the standard pipeline."""

import numpy as np
import pytest
import torch

from parrot import encode_sequence, prediction, train_network
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.checkpoint import load_network, save_network
from parrot.metrics import performance_metrics
from parrot.parrot_exceptions import IOExceptionParrot
from parrot.py_predictor import Predictor
from parrot.scripts import parrot_optimize, parrot_predict, parrot_train, training_parser
from parrot.tasks import Task


TASK = Task('sequence', 1, target_names=('PBS', 'Triton'))


def loader(values=None, *, shuffle=False):
    rows = [['a', 'AK', [0., 10.]], ['b', 'KAA', [1., 30.]], ['c', 'AAA', [2., 50.]]]
    if values is not None:
        for row, target in zip(rows, values):
            row[2] = target
    dataset = pid.SequenceDataset(rows, encoder=encode_sequence.get_encoder('onehot'))
    return pid.make_dataloader(dataset, TASK, 3, shuffle=shuffle)


def network(data=None, **kwargs):
    net = build_network('conditioned_mlp', 20, TASK, {'dropout': 0., **kwargs})
    net.prepare_training(loader() if data is None else data)
    return net


def test_task_config_preserves_existing_defaults_and_roundtrips():
    assert Task('sequence', 1).to_config() == {'datatype': 'sequence', 'num_classes': 1}
    assert Task('sequence', 1).loss_name == 'mae'
    assert TASK.num_outputs == 2 and not TASK.is_classification and TASK.loss_name == 'mse'
    assert Task.from_config(TASK.to_config()) == TASK


@pytest.mark.parametrize('settings', [dict(datatype='residues'), dict(datatype='matrix'), dict(num_classes=2),
                                     dict(uncertainties=True), dict(regression_loss='mae'),
                                     dict(regression_loss='huber'), dict(target_names=('same', 'same')),
                                     dict(target_names=('PBS', 'pbs')),
                                     dict(target_names=('PBS', '../escape')), dict(target_names=('one',)),
                                     dict(target_names='ab')])
def test_invalid_joint_tasks(settings):
    with pytest.raises(ValueError):
        Task(**dict(dict(datatype='sequence', num_classes=1, target_names=('PBS', 'Triton')), **settings))


def test_architecture_scope_is_explicit():
    with pytest.raises(ValueError, match='does not support two-target'):
        build_network('brnn', 20, TASK)
    with pytest.raises(ValueError, match='requires two-target'):
        build_network('conditioned_mlp', 20, Task('sequence', 1))


def test_preprocessing_uses_training_values_and_is_retained():
    data = loader()
    net = network(data)
    batch = next(iter(data))
    pooled = net.pooled_features(batch.vectors, batch.lengths)
    torch.testing.assert_close(net.feature_mean, pooled.mean(0))
    torch.testing.assert_close(net.target_mean, torch.tensor([1., 30.]))
    torch.testing.assert_close(net.target_scale, batch.targets.std(0, correction=0))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    net.prepare_training(loader([[999., 999.]] * 3))
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_population_std_pooling_and_padding_invariance():
    net = network().eval()
    x = torch.tensor([[[1.] * 20, [3.] * 20]])
    features = net.pooled_features(x)
    torch.testing.assert_close(features[0, :20], torch.full((20,), 2.))
    torch.testing.assert_close(features[0, 20:40], torch.ones(20))
    padded = torch.cat((x, torch.full((1, 6, 20), float('nan'))), dim=1)
    torch.testing.assert_close(net(x), net(padded, torch.tensor([2])))
    assert torch.isfinite(net(torch.ones(1, 1, 20))).all()


def test_constant_targets_have_finite_floor_and_forward_requires_fit():
    net = build_network('conditioned_mlp', 20, TASK)
    batch = next(iter(loader()))
    with pytest.raises(ValueError, match='Fit conditioned_mlp preprocessing'):
        net(batch.vectors, batch.lengths)
    net.prepare_training(loader([[2., 200.]] * 3))
    torch.testing.assert_close(net.target_scale, torch.full((2,), .01))
    assert torch.isfinite(net(batch.vectors, batch.lengths)).all()


def test_both_losses_train_shared_trunk_and_second_loss_trains_first_head():
    net = network()
    batch = next(iter(loader()))
    for index in (0, 1):
        net.zero_grad()
        net(batch.vectors, batch.lengths)[:, index].sum().backward()
        assert net.trunk[0].weight.grad.abs().sum() > 0
        assert net.first_head.weight.grad.abs().sum() > 0
        if index == 1:
            assert net.second_head[-1].weight.grad.abs().sum() > 0


def test_joint_loss_and_predictions_keep_both_targets():
    net = network()
    batch = next(iter(loader()))
    loss, outputs = train_network.compute_batch_loss(net, batch, TASK, train_network.build_loss_criterion(TASK), 'cpu')
    expected = (((outputs - batch.targets) / net.target_scale).square().mean(1)).sum()
    torch.testing.assert_close(loss, expected)
    np.testing.assert_array_equal(prediction.output_to_prediction(outputs.detach().numpy()[0], TASK),
                                  outputs.detach().numpy()[0])
    assert performance_metrics([np.array([1., 30.])], [np.array([2., 35.])], TASK)['PBS MAE'] == 1.
    assert performance_metrics([np.array([1., 30.])], [np.array([2., 35.])], TASK)['Triton MAE'] == 5.


def test_training_learns_both_targets():
    data = loader()
    net = network(data, hidden_size=16)
    batch = next(iter(data))
    with torch.no_grad():
        before = ((net(batch.vectors, batch.lengths) - batch.targets) / net.target_scale).square().mean(0)
    train_network.train(net, data, data, TASK, 'cpu', .02, 100, silent=True)
    with torch.no_grad():
        after = ((net(batch.vectors, batch.lengths) - batch.targets) / net.target_scale).square().mean(0)
    assert bool((after < before * .1).all())


@pytest.mark.parametrize('targets', ['1', '1 2 3', 'nan 2', '1 inf', '1,0.1 2'])
def test_input_requires_two_finite_targets(write_lines, targets):
    path = write_lines('bad.tsv', [f'a AKL {targets}'])
    with pytest.raises(IOExceptionParrot, match='two target|finite|could not convert'):
        pid.parse_file(path, TASK)


def test_two_columns_require_explicit_task(write_lines):
    path = write_lines('pair.tsv', ['a AKL 1 2'])
    assert pid.parse_file(path, TASK)[0][2].tolist() == [1., 2.]
    with pytest.raises(IOExceptionParrot, match='expected one value'):
        pid.parse_file(path, Task('sequence', 1))


def test_paired_values_without_ids(write_lines):
    path = write_lines('noids.tsv', ['AKL 1 2'])
    row = pid.parse_file(path, TASK, exclude_seq_id=True)[0]
    assert row[0] == '' and row[1] == 'AKL' and row[2].tolist() == [1., 2.]


def test_checkpoint_python_and_cli_predictions(tmp_path, run_cli):
    net = network().eval()
    path = str(tmp_path / 'net.pt')
    save_network(path, net, encode_sequence.get_encoder('onehot'))
    restored, _ = load_network(path)
    assert restored.task == TASK
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in net.state_dict().items())
    predictor = Predictor(path)
    single = predictor.predict('AK')
    assert single.shape == (2,)
    np.testing.assert_allclose(predictor.predict_batch(['AK', 'AK', 'AAA'])[0], single, atol=1e-5)
    source = tmp_path / 'seq.txt'
    source.write_text('a AK\nb AAA\n')
    out = tmp_path / 'out.tsv'
    run_cli(parrot_predict.main, ['parrot-predict', source, path, out, '--silent'])
    assert out.read_text().splitlines()[0] == '# ID sequence PBS Triton'
    assert len(out.read_text().splitlines()[1].split()) == 4


def training_data(tmp_path):
    rng = np.random.default_rng(8)
    sequences = [''.join(rng.choice(list('AKDEFL'), size=int(rng.integers(4, 15)))) for _ in range(30)]
    path = tmp_path / 'paired.tsv'
    path.write_text(''.join(f'p{i} {s} {s.count("K") / len(s)} {2 + s.count("A") / len(s)}\n'
                            for i, s in enumerate(sequences)))
    split = tmp_path / 'split.txt'
    pid.write_split_file(str(split), np.arange(20), np.arange(20, 25), np.arange(25, 30))
    return path, split


def command(tmp_path, output='net', **options):
    path, split = training_data(tmp_path)
    return ['parrot-train', 'conditioned_mlp', '--input-file', path, '--output-network', tmp_path / output,
            '--split', split, '--regression', '--target-names', 'PBS', 'Triton', '--epochs', '3', '--silent',
            '--seed', '2020',
            *[item for flag, value in options.items() for item in ('--' + flag.replace('_', '-'), str(value))]]


def test_cli_training_reports_and_training_only_scaling(tmp_path, run_cli):
    run_cli(parrot_train.main, [*command(tmp_path), '--include-figs', '--checkpoint', '--training-log'])
    net, _ = load_network(str(tmp_path / 'net.pt'))
    rows = pid.parse_file(str(tmp_path / 'paired.tsv'), TASK)
    targets = torch.tensor(np.array([r[2] for r in rows[:20]]), dtype=torch.float32)
    torch.testing.assert_close(net.target_mean, targets.mean(0))
    info = (tmp_path / 'net_info.txt').read_text()
    assert 'two values per sequence' in info and 'training target scales' in info
    assert 'training SD squared' in info
    stats = (tmp_path / 'net_performance_stats.txt').read_text()
    assert 'PBS MAE' in stats and 'Triton MAE' in stats
    assert len(list(tmp_path.glob('net_*_seq_scatterplot.png'))) == 2
    assert (tmp_path / 'net_training_checkpoint.pt').is_file()
    assert (tmp_path / 'net_length_metrics.tsv').is_file()


def test_cli_resume_matches_continuous_training(tmp_path, run_cli):
    continuous = command(tmp_path, output='continuous')
    run_cli(parrot_train.main, [*continuous, '--epochs', '4'])
    run_cli(parrot_train.main, [*command(tmp_path, output='part'), '--epochs', '2', '--checkpoint'])
    run_cli(parrot_train.main, ['parrot-train', '--resume', tmp_path / 'part_training_checkpoint.pt', '--epochs', '4'])
    full, _ = load_network(str(tmp_path / 'continuous.pt'))
    resumed, _ = load_network(str(tmp_path / 'part.pt'))
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())


def test_default_target_names_resume_and_no_stats(tmp_path, run_cli):
    args = command(tmp_path)
    index = args.index('--target-names')
    del args[index:index + 3]
    run_cli(parrot_train.main, [*args, '--no-stats', '--checkpoint'])
    run_cli(parrot_train.main, ['parrot-train', '--resume', tmp_path / 'net_training_checkpoint.pt', '--epochs', '4'])
    net, _ = load_network(str(tmp_path / 'net.pt'))
    assert net.task.target_names == ('target1', 'target2')
    assert not list(tmp_path.glob('*metrics.tsv'))
    assert not (tmp_path / 'net_performance_stats.txt').exists()


def test_cli_search_with_cross_validation(tmp_path, run_cli):
    args = command(tmp_path)
    args[0] = 'parrot-optimize'
    run_cli(parrot_optimize.main, [*args, '--trials', '2', '--min-epochs', '1', '--cv-folds', '2'])
    net, _ = load_network(str(tmp_path / 'net.pt'))
    assert bool(net.preprocessing_fitted) and net.task == TASK


def test_cli_options_are_isolated():
    parser = parrot_train.build_parser()
    base = ['--input-file', 'data', '--output-network', 'net', '--split', 'random']
    args = training_parser.parse_arguments(parser, ['conditioned_mlp', *base, '--regression'])
    assert args.target_names == ['target1', 'target2']
    for flags in (['--classification', '--num-classes', '2'], ['--regression', '--uncertainties'],
                  ['--regression', '-d', 'residues']):
        with pytest.raises(SystemExit):
            parser.parse_args(['conditioned_mlp', *base, *flags])
    with pytest.raises(SystemExit):
        parser.parse_args(['brnn', *base, '-d', 'sequence', '--regression', '--target-names', 'a', 'b'])
