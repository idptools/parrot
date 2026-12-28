"""
Tests for protein language model (PLM) encodings (parrot/plm.py).

Most tests replace the PLM with a fake model that gives each amino acid a fixed
random vector, so they are fast and exact. test_real_esm2_model runs the
smallest real ESM-2 model, and is skipped unless its weights are already
downloaded (tests never download anything).
"""

import importlib.metadata
import importlib.util
import inspect
import io
import re
import subprocess
import sys
import tempfile
import threading
from collections import namedtuple

import numpy as np
import pytest
import torch
from tqdm import tqdm

from parrot import encode_sequence, plm
from parrot import process_input_data as pid
from parrot.architectures import build_network
from parrot.checkpoint import load_network
from parrot.py_predictor import Predictor
from parrot.scripts import parrot_predict, parrot_preprocess, parrot_train
from parrot.tasks import Task

from tests.helpers import EXAMPLE_TASKS, FULL_PRECISION, TF32_EVERYWHERE, data_path, tf32_settings, training_command

MODEL = 'esm2_t6_8M_UR50D'
EMBEDDING_SIZE = plm.PLM_MODELS[MODEL].embedding_size
BYTES_PER_VALUE = 2

# The fake model's vector for each amino acid
FAKE_TABLE = {amino_acid: np.random.default_rng(index).normal(size=EMBEDDING_SIZE).astype(np.float32)
              for index, amino_acid in enumerate('ACDEFGHIKLMNPQRSTVWY')}


def fake_run_model(self: plm.PLMEncoder, chunks: list[str]) -> list[np.ndarray]:
    """Stand-in for PLMEncoder._run_model: each residue's vector depends only on its amino acid."""
    fake_run_model.calls += 1
    return [np.stack([FAKE_TABLE[residue] for residue in chunk]) for chunk in chunks]


fake_run_model.calls = 0

# Shape of the value returned by shutil.disk_usage
DiskUsage = namedtuple('DiskUsage', 'total used free')


@pytest.fixture
def fake_plm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the real PLM with the fake one (nothing is loaded or downloaded)."""
    fake_run_model.calls = 0
    monkeypatch.setattr(plm.PLMEncoder, '_run_model', fake_run_model)
    monkeypatch.setattr(plm.PLMEncoder, '_load_model', lambda self: (None, None))


def fake_embedding(sequence: str) -> np.ndarray:
    """What the fake PLM should give a sequence, after rounding to the storage type."""
    return np.stack([FAKE_TABLE[residue] for residue in sequence]).astype(plm.STORAGE_DTYPE)


# ..........................................................................................
# Windows and batches

@pytest.mark.parametrize('length', [1, 100, 1022, 1023, 2000, 2044, 5654])
def test_windows_cover_every_residue(length):
    starts = plm.window_starts(length, 1022, 256)
    covered = np.zeros(length, dtype=int)
    for start in starts:
        covered[start:start + 1022] += 1

    assert starts[0] == 0
    assert covered.min() >= 1
    assert starts[-1] + min(1022, length) == length
    assert all(later - earlier <= 1022 - 256 for earlier, later in zip(starts, starts[1:]))


def test_short_sequences_have_one_window():
    assert plm.window_starts(500, 1022, 256) == [0]


def test_cache_write_groups_hold_every_sequence_in_length_order():
    sequences = ['A' * length for length in (5, 1, 8, 3, 2, 9)]
    groups = plm.cache_write_groups(sequences, residues_per_group=10)

    assert [sequence for group in groups for sequence in group] == sorted(sequences, key=len)
    # A group closes as soon as it reaches 10 residues (1 + 2 + 3 + 5), and the last holds what is left (8 + 9)
    assert [sum(len(sequence) for sequence in group) for group in groups] == [11, 17]


def test_token_batches_respect_the_budget():
    pieces = [('s', 0, 'A' * length) for length in sorted([5, 7, 7, 10, 30, 31, 60, 200])]
    batches = plm.token_batches(pieces, max_tokens=64)

    assert [piece for batch in batches for piece in batch] == pieces
    for batch in batches:
        assert len(batch) == 1 or len(batch) * max(len(piece[2]) for piece in batch) <= 64


# ..........................................................................................
# Embedding

def test_embed_gives_float16_per_residue_embeddings(fake_plm):
    encoder = plm.PLMEncoder(MODEL)
    embeddings = encoder.embed(['ACDEF', 'KKK', 'ACDEF'])

    assert list(embeddings) == ['ACDEF', 'KKK']
    assert embeddings['ACDEF'].shape == (5, EMBEDDING_SIZE) and embeddings['ACDEF'].dtype == plm.STORAGE_DTYPE
    np.testing.assert_array_equal(embeddings['KKK'], fake_embedding('KKK'))


def test_long_sequences_are_stitched_from_windows(fake_plm):
    sequence = ''.join(np.random.default_rng(1).choice(list(FAKE_TABLE), size=2500))
    encoder = plm.PLMEncoder(MODEL)

    embedding = encoder.embed([sequence])[sequence]

    # The fake model ignores context, so averaging overlapping windows must give back each residue's vector
    np.testing.assert_allclose(embedding.astype(np.float32), fake_embedding(sequence).astype(np.float32),
                               atol=1e-3)


def test_overlapping_windows_are_averaged(monkeypatch):
    # A fake model whose output is each residue's position within its window
    def positions(self, chunks):
        return [np.repeat(np.arange(len(chunk), dtype=np.float32)[:, None], EMBEDDING_SIZE, axis=1)
                for chunk in chunks]
    monkeypatch.setattr(plm.PLMEncoder, '_run_model', positions)
    encoder = plm.PLMEncoder(MODEL, window=10, overlap=4)

    embedding = encoder.embed(['A' * 16])['A' * 16][:, 0].astype(np.float32)

    # Windows start at 0 and 6: residues 6-9 are positions 6-9 of the first window and 0-3 of the second
    np.testing.assert_allclose(embedding[:6], np.arange(6))
    np.testing.assert_allclose(embedding[6:10], (np.arange(6, 10) + np.arange(4)) / 2)
    np.testing.assert_allclose(embedding[10:], np.arange(4, 10))


# ..........................................................................................
# The cache

def test_cache_round_trip(tmp_path):
    cache = plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE)
    assert cache.missing(['ACD', 'EF', 'ACD']) == ['ACD', 'EF']

    cache.write({'ACD': fake_embedding('ACD'), 'EF': fake_embedding('EF')})

    assert cache.missing(['ACD', 'EF', 'GH']) == ['GH']
    np.testing.assert_array_equal(cache.get('ACD'), fake_embedding('ACD'))
    assert cache.summary()[:2] == (2, 5)
    with pytest.raises(KeyError):
        cache.get('GH')


def test_cache_rejects_a_different_model(tmp_path):
    plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE).write({'ACD': fake_embedding('ACD')})
    renamed = tmp_path / 'esm2_t12_35M_UR50D.h5'
    (tmp_path / f'{MODEL}.h5').rename(renamed)

    with pytest.raises(ValueError, match='different model'):
        plm.EmbeddingCache(tmp_path, 'esm2_t12_35M_UR50D', 480).write({'EF': np.zeros((2, 480))})


def test_two_caches_in_one_process_can_share_a_file(tmp_path):
    # As two Predictors given the same embedding_cache do: each keeps the file open for reading
    first, second = (plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE) for _ in range(2))
    first.write({'ACD': fake_embedding('ACD')})
    first.get('ACD')
    second.write({'EF': fake_embedding('EF')})
    second.get('EF')
    first.write({'GH': fake_embedding('GH')})

    for cache in (first, second):
        assert cache.missing(['ACD', 'EF', 'GH']) == []
        np.testing.assert_array_equal(cache.get('EF'), fake_embedding('EF'))


def test_a_complete_cache_is_only_read(fake_plm, tmp_path):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path)
    encoder.prepare(['ACD'], 'first command', silent=True)
    readme = (tmp_path / 'README.md').read_bytes()

    encoder.prepare(['ACD'], 'second command', silent=True)

    assert (tmp_path / 'README.md').read_bytes() == readme


def test_a_lock_left_on_another_models_cache_does_not_stop_a_run(fake_plm, tmp_path, monkeypatch):
    monkeypatch.setattr(plm, 'CACHE_WAIT_SECONDS', 0.3)
    other = 'esm2_t12_35M_UR50D'
    plm.EmbeddingCache(tmp_path, other, 480).write({'ACD': np.zeros((3, 480), dtype=np.float16)})
    (tmp_path / f'{other}.h5.lock').write_text('pid 1\n')
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path)

    encoder.prepare(['ACD'], 'a command', silent=True)

    readme = (tmp_path / 'README.md').read_text()
    assert f'| `{other}.h5` | {other} | (was being written) |' in readme and f'`{MODEL}.h5`' in readme


def test_other_windows_have_their_own_cache_file():
    assert plm.PLMEncoder(MODEL).cache_name == MODEL
    assert plm.PLMEncoder(MODEL, window=1022, overlap=256).cache_name == MODEL
    assert plm.PLMEncoder(MODEL, window=50, overlap=10).cache_name == f'{MODEL}.window50-10'


def test_cache_writer_waits_for_another_writer(tmp_path, capsys):
    lock = tmp_path / f'{MODEL}.h5.lock'
    lock.write_text('pid 1\n')
    threading.Timer(0.5, lock.unlink).start()  # the other writer finishes after half a second

    plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE).write({'ACD': fake_embedding('ACD')})

    assert 'Waiting for another PARROT process' in capsys.readouterr().out
    assert plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE).missing(['ACD']) == []


def test_cache_gives_up_on_a_lock_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(plm, 'CACHE_WAIT_SECONDS', 0.3)
    (tmp_path / f'{MODEL}.h5.lock').write_text('pid 1\n')
    with pytest.raises(RuntimeError, match='delete that lock file'):
        plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE).write({'ACD': fake_embedding('ACD')})


# Run in another process: hold the cache open for reading (as a training run does), say so, then wait to be told
# that the main process has written a new embedding, and read it
CACHE_READER_SCRIPT = """
import sys
from parrot import plm
cache = plm.EmbeddingCache(sys.argv[1], sys.argv[2], int(sys.argv[3]))
cache.get('ACD')
print('reading', flush=True)
sys.stdin.readline()
print(cache.get('EF').shape, flush=True)
"""


def test_cache_can_be_written_while_another_process_reads_it(tmp_path):
    # A training run holds the cache open for as long as it trains; another run must still be able to add to it
    cache = plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE)
    cache.write({'ACD': fake_embedding('ACD')})
    reader = subprocess.Popen([sys.executable, '-c', CACHE_READER_SCRIPT, str(tmp_path), MODEL, str(EMBEDDING_SIZE)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert reader.stdout.readline().strip() == 'reading'
        cache.write({'EF': fake_embedding('EF')})
        output, _ = reader.communicate('written\n', timeout=60)
    finally:
        reader.kill()
    assert reader.returncode == 0 and output.strip() == f'(2, {EMBEDDING_SIZE})'



def test_prepare_reports_size_and_embeds_each_sequence_once(fake_plm, tmp_path, capsys):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path / 'cache')
    sequences = ['ACDEFGHIK', 'KLMNPQ', 'ACDEFGHIK']

    encoder.prepare(sequences, 'parrot-train')

    expected_bytes = 15 * EMBEDDING_SIZE * BYTES_PER_VALUE
    assert f'about {plm.human_size(expected_bytes)}' in capsys.readouterr().out
    calls = fake_run_model.calls
    encoder.prepare(sequences, 'parrot-train')
    assert fake_run_model.calls == calls
    assert 'Every sequence is already embedded' in capsys.readouterr().out

    readme = (tmp_path / 'cache' / 'README.md').read_text()
    assert f'| `{MODEL}.h5` | {MODEL} | {EMBEDDING_SIZE} per residue | 2 | 15 |' in readme
    assert 'last updated by `parrot-train`' in readme


def recording_progress_bar(monkeypatch: pytest.MonkeyPatch, module) -> list[tqdm]:
    """Make `module`'s progress bars draw to a string, and return the list each bar made is added to."""
    bars: list[tqdm] = []

    def make_bar(total, unit, description, silent):
        bar = tqdm(total=total, unit=f' {unit}', desc=description, file=io.StringIO())
        bars.append(bar)
        return bar

    monkeypatch.setattr(module, 'progress_bar', make_bar)
    return bars


def test_window_residues_counts_overlapping_window_residues_once_per_window():
    # 25 residues in windows of 10 overlapping by 4: windows start at 0, 6, 12 and 15
    assert plm.window_starts(25, 10, 4) == [0, 6, 12, 15]
    assert plm.window_residues(['A' * 25], 10, 4) == 40
    # Shorter sequences count once each, however often they are given
    assert plm.window_residues(['ACD', 'EF', 'ACD'], 10, 4) == 5


def test_the_progress_bar_reaches_its_total_when_embedding_into_the_cache(fake_plm, tmp_path, monkeypatch):
    bars = recording_progress_bar(monkeypatch, plm)
    encoder = plm.PLMEncoder(MODEL, window=10, overlap=4)
    encoder.use_cache(tmp_path / 'cache')

    encoder.prepare(['A' * 25, 'ACDEFG', 'KLM', 'ACDEFG'], 'parrot-train')

    assert len(bars) == 1
    assert bars[0].total == 40 + 6 + 3 and bars[0].n == bars[0].total


class FakeStderr(io.StringIO):
    """Stands in for stderr, on a terminal or not."""

    def __init__(self, on_terminal: bool) -> None:
        super().__init__()
        self.on_terminal = on_terminal

    def isatty(self) -> bool:
        return self.on_terminal


@pytest.mark.parametrize('on_terminal, interval', [(True, plm.TERMINAL_PROGRESS_INTERVAL_SECONDS),
                                                   (False, plm.LOG_PROGRESS_INTERVAL_SECONDS)])
def test_the_progress_bar_is_redrawn_every_half_minute_in_a_log(monkeypatch, on_terminal, interval):
    # tqdm's monitor thread redraws a bar that has not been redrawn for maxinterval seconds (10 by default), so in a
    # log the bar used to be redrawn every 10-30 seconds rather than every 30
    assert inspect.signature(tqdm.__init__).parameters['maxinterval'].default == plm.TQDM_DEFAULT_MAXINTERVAL_SECONDS
    monkeypatch.setattr(sys, 'stderr', FakeStderr(on_terminal))
    bar = plm.progress_bar(10, 'residues', 'Embedding', silent=False)
    bar.close()
    assert bar.mininterval == interval
    assert bar.maxinterval == max(interval, plm.TQDM_DEFAULT_MAXINTERVAL_SECONDS)


def test_the_progress_bar_is_shown_unless_silent(fake_plm, tmp_path, capsys):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path / 'cache')
    encoder.prepare(['ACDEFGHIK'], 'parrot-train', silent=True)
    assert capsys.readouterr().err == ''

    encoder.prepare(['KLMNPQ'], 'parrot-train')
    shown = capsys.readouterr().err
    assert 'Embedding: 100%' in shown and 'residues/s' in shown


def test_prepare_checks_disk_space(fake_plm, tmp_path, monkeypatch):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path)
    monkeypatch.setattr(plm.shutil, 'disk_usage', lambda path: DiskUsage(total=1000, used=900, free=100))

    with pytest.raises(RuntimeError, match='Not enough disk space'):
        encoder.prepare(['ACDEFGHIK'], 'parrot-train')


def test_encoding_is_the_same_with_and_without_a_cache(fake_plm, tmp_path):
    without_cache = plm.PLMEncoder(MODEL)
    with_cache = plm.PLMEncoder(MODEL)
    with_cache.use_cache(tmp_path)

    first = without_cache.encode('MKWVTF')
    np.testing.assert_array_equal(with_cache.encode('MKWVTF').numpy(), first.numpy())
    np.testing.assert_array_equal(with_cache.encode('MKWVTF').numpy(), first.numpy())  # now read from the cache
    assert first.dtype == torch.float32


def test_an_encoder_can_stop_using_its_cache(fake_plm, tmp_path):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path)
    encoder.encode('MKWVTF')

    encoder.use_cache(None)
    assert encoder.cache is None and encoder.context_cache is None
    encoder.encode('ACDEF')
    # The cache is left as it was: holding the first sequence, and not the second
    assert plm.EmbeddingCache(tmp_path, MODEL, EMBEDDING_SIZE).missing(['MKWVTF', 'ACDEF']) == ['ACDEF']


# ..........................................................................................
# Choosing and saving the encoding

@pytest.mark.parametrize('sequence', ['mkwvtf', 'MKWvTF', 'MKJWTF', 'MK-WTF', 'MK1WTF'])
def test_residues_the_model_cannot_read_are_rejected(fake_plm, sequence):
    # The tokenizers read these as unknown tokens (and ESM-2 reads a run of lowercase letters as a
    # single token), which would silently give wrong or misaligned embeddings
    with pytest.raises(ValueError, match='Invalid amino acid detected'):
        plm.PLMEncoder(MODEL).embed(['ACDEF', sequence])


def test_prepare_checks_every_sequence_before_embedding(fake_plm, tmp_path):
    encoder = plm.PLMEncoder(MODEL)
    encoder.use_cache(tmp_path)
    with pytest.raises(ValueError, match='Invalid amino acid detected: x'):
        encoder.prepare(['ACDEF', 'ACDEFGHIK', 'ACDxF'], 'test', silent=True)
    assert fake_run_model.calls == 0
    assert not (tmp_path / f'{MODEL}.h5').exists()


def test_embedding_runs_in_full_precision(fake_plm, tf32_allowed, monkeypatch):
    seen = []
    monkeypatch.setattr(plm.PLMEncoder, '_run_model',
                        lambda self, chunks: seen.append(tf32_settings()) or fake_run_model(self, chunks))
    plm.PLMEncoder(MODEL).embed(['ACDEF', 'GHIKLMN'])
    assert seen and all(settings == FULL_PRECISION for settings in seen)
    assert tf32_settings() == TF32_EVERYWHERE


def test_get_encoder_recognises_plm_names():
    encoder = encode_sequence.get_encoder(MODEL)
    assert isinstance(encoder, plm.PLMEncoder) and len(encoder) == EMBEDDING_SIZE


def test_plm_encodings_cannot_be_standardized():
    with pytest.raises(ValueError, match='cannot be used with a protein language model'):
        encode_sequence.get_encoder(MODEL, standardize=True)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match='Unknown protein language model'):
        plm.PLMEncoder('esm2_t99_1T_UR50D')


@pytest.mark.parametrize('model, size, window', [('esm2_t12_35M_UR50D', 480, 1022), ('esmc_300m', 960, 2046),
                                                 ('esmc_600m', 1152, 2046)])
def test_model_settings(model, size, window):
    encoder = encode_sequence.get_encoder(model)
    assert (encoder.input_size, encoder.window) == (size, window)
    rebuilt = encode_sequence.encoder_from_config(encoder.to_config())
    assert (rebuilt.name, rebuilt.input_size, rebuilt.window) == (model, size, window)


def test_plm_config_round_trip():
    encoder = plm.PLMEncoder(MODEL, window=500, overlap=100)
    rebuilt = encode_sequence.encoder_from_config(encoder.to_config())

    assert isinstance(rebuilt, plm.PLMEncoder)
    assert (rebuilt.name, rebuilt.window, rebuilt.overlap) == (MODEL, 500, 100)


def test_dipeptide_features_need_a_small_encoding():
    with pytest.raises(ValueError, match='dipeptides'):
        build_network('linear', EMBEDDING_SIZE, Task('sequence', 1), {'features': 'dipeptides'})


# ..........................................................................................
# Layers

NUM_LAYERS = plm.PLM_MODELS[MODEL].num_layers


@pytest.mark.parametrize('layer, expected', [(None, NUM_LAYERS), (-1, NUM_LAYERS), (NUM_LAYERS, NUM_LAYERS),
                                             (1, 1), (3, 3), (-2, NUM_LAYERS - 1), (-NUM_LAYERS, 1)])
def test_layers_are_numbered_from_the_first_transformer_layer(layer, expected):
    encoder = plm.PLMEncoder(MODEL, layer=layer)
    assert encoder.layer == expected and encoder.final_layer == (expected == NUM_LAYERS)


@pytest.mark.parametrize('layer', [0, NUM_LAYERS + 1, -NUM_LAYERS - 1, 2.5, True])
def test_layers_the_model_does_not_have_are_refused(layer):
    with pytest.raises(ValueError, match='embedding layer must be'):
        plm.PLMEncoder(MODEL, layer=layer)


def test_earlier_layers_have_cache_files_of_their_own():
    assert plm.PLMEncoder(MODEL, layer=NUM_LAYERS).cache_name == MODEL
    assert plm.PLMEncoder(MODEL, layer=3).cache_name == f'{MODEL}.layer3'
    assert plm.PLMEncoder(MODEL, layer=3, mean_subtracted=True).cache_name == f'{MODEL}.layer3.mean_subtracted'


def test_earlier_layer_embeddings_never_mix_with_final_layer_ones(fake_plm, tmp_path):
    earlier = plm.PLMEncoder(MODEL, layer=3)
    earlier.use_cache(tmp_path)
    earlier.prepare(['ACDEF'], 'test', silent=True)

    final = plm.PLMEncoder(MODEL)
    final.use_cache(tmp_path)
    assert final.cache.missing(['ACDEF']) == ['ACDEF']
    assert (tmp_path / f'{MODEL}.layer3.h5').is_file() and not (tmp_path / f'{MODEL}.h5').exists()


def test_the_layer_is_saved_with_the_network_only_if_it_is_not_the_final_one():
    final = plm.PLMEncoder(MODEL).to_config()
    assert plm.LAYER_CONFIG_KEY not in final and final['representation'].startswith('final layer')

    config = plm.PLMEncoder(MODEL, layer=3).to_config()
    assert config[plm.LAYER_CONFIG_KEY] == 3 and 'hidden_states[3]' in config['representation']
    assert encode_sequence.encoder_from_config(config).layer == 3
    # Networks saved before --embedding-layer existed used the final layer
    assert encode_sequence.encoder_from_config(final).layer == NUM_LAYERS


def test_get_encoder_takes_a_layer_for_plms_only():
    assert encode_sequence.get_encoder(MODEL, embedding_layer=2).layer == 2
    with pytest.raises(ValueError, match='--embedding-layer only applies to protein language model'):
        encode_sequence.get_encoder('onehot', embedding_layer=2)


def test_embeddings_too_large_to_store_are_refused():
    encoder = plm.PLMEncoder(MODEL, layer=3)
    largest = float(np.finfo(plm.STORAGE_DTYPE).max)
    assert encoder.to_storage(np.full((2, 4), largest, dtype=np.float32), 'AC').dtype == plm.STORAGE_DTYPE
    with pytest.raises(ValueError, match='beyond the largest float16'):
        encoder.to_storage(np.full((2, 4), 2 * largest, dtype=np.float32), 'AC')


def tiny_esm2_model(num_layers: int) -> torch.nn.Module:
    """A small, randomly initialised ESM-2 model (transformers' EsmModel), built without downloading anything."""
    transformers = pytest.importorskip('transformers')
    config = transformers.EsmConfig(vocab_size=33, hidden_size=16, num_hidden_layers=num_layers, num_attention_heads=2,
                                    intermediate_size=32, pad_token_id=1, mask_token_id=32,
                                    position_embedding_type='rotary', token_dropout=True, emb_layer_norm_before=False)
    torch.manual_seed(0)
    return transformers.EsmModel(config, add_pooling_layer=False).eval()


@pytest.mark.parametrize('layer', [1, 2, 3])
def test_an_esm2_model_kept_to_a_layer_gives_that_layers_hidden_state(layer):
    full = tiny_esm2_model(3)
    tokens = torch.tensor([[0, 5, 8, 11, 6, 2]])
    with torch.no_grad():
        hidden_states = full(input_ids=tokens, output_hidden_states=True).hidden_states

    truncated = tiny_esm2_model(3)
    plm.truncate_to_layer(truncated, plm.ESM2_FAMILY, layer)
    with torch.no_grad():
        output = truncated(input_ids=tokens).last_hidden_state

    assert len(truncated.encoder.layer) == layer
    # The final layer's hidden state is after the final layer norm, as the model's own output is
    torch.testing.assert_close(output, hidden_states[layer], rtol=0, atol=0)


def tiny_esmc_model(num_layers: int) -> torch.nn.Module:
    """A small, randomly initialised ESM C model, built without downloading anything."""
    pytest.importorskip('esm.models.esmc')
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    torch.manual_seed(0)
    return ESMC(d_model=64, n_heads=2, n_layers=num_layers, tokenizer=get_esmc_model_tokenizers(),
                use_flash_attn=False).eval()


@pytest.mark.parametrize('layer', [1, 2, 3])
def test_an_esmc_model_kept_to_a_layer_gives_that_layers_hidden_state(layer):
    full = tiny_esmc_model(3)
    tokens = torch.tensor([[0, 5, 8, 11, 6, 2]])
    with torch.no_grad():
        output = full(sequence_tokens=tokens)
    expected = output.embeddings if layer == 3 else output.hidden_states[layer - 1]

    truncated = tiny_esmc_model(3)
    plm.truncate_to_layer(truncated, plm.ESMC_FAMILY, layer)
    with torch.no_grad():
        embeddings = truncated(sequence_tokens=tokens).embeddings

    assert len(truncated.transformer.blocks) == layer
    torch.testing.assert_close(embeddings, expected, rtol=0, atol=0)


# ..........................................................................................
# Commands

def train(run_cli, network_file, *extra):
    """Train briefly on the residue-regression example data with the PLM encoding."""
    filename, datatype, num_classes = EXAMPLE_TASKS['res_regress']
    run_cli(parrot_train.main, training_command('parrot-train', 'brnn', data_path(filename), network_file, datatype,
                                                num_classes, '-e', '2', '--encode', MODEL, '--seed', '1', '--silent',
                                                *extra))


def test_train_and_predict_with_a_plm(fake_plm, run_cli, tmp_path):
    (tmp_path / 'train').mkdir()
    train(run_cli, tmp_path / 'train' / 'net.pt')

    train_cache = tmp_path / 'train' / plm.TRAIN_CACHE_DIRECTORY
    assert (train_cache / f'{MODEL}.h5').is_file() and (train_cache / 'README.md').is_file()
    network, encoder = load_network(str(tmp_path / 'train' / 'net.pt'))
    assert isinstance(encoder, plm.PLMEncoder) and network.input_size == EMBEDDING_SIZE

    # parrot-predict embeds into its own cache next to its output, and reproduces the test-set predictions
    lines = (tmp_path / 'train' / 'net_predictions.tsv').read_text().splitlines()
    sequences = [line.split()[1] for line in lines[1::2]]
    expected = [np.array(line.split()[2:], dtype=float) for line in lines[1::2]]
    seq_file = tmp_path / 'sequences.txt'
    seq_file.write_text(''.join(f's{i} {sequence}\n' for i, sequence in enumerate(sequences)))
    (tmp_path / 'predict').mkdir()
    run_cli(parrot_predict.main, ['parrot-predict', seq_file, tmp_path / 'train' / 'net.pt',
                                  tmp_path / 'predict' / 'out.txt', '--silent'])

    assert (tmp_path / 'predict' / plm.PREDICT_CACHE_DIRECTORY / f'{MODEL}.h5').is_file()
    predicted = [np.array(line.split()[2:], dtype=float) for line in
                 (tmp_path / 'predict' / 'out.txt').read_text().splitlines()]
    for found, wanted in zip(predicted, expected):
        np.testing.assert_allclose(found, wanted, atol=1e-4)

    # Predictor embeds on the fly by default, and agrees
    np.testing.assert_allclose(Predictor(tmp_path / 'train' / 'net.pt').predict(sequences[0]).ravel(), expected[0],
                               atol=1e-4)


def test_embedding_cache_can_be_shared(fake_plm, run_cli, tmp_path):
    shared = tmp_path / 'shared_cache'
    train(run_cli, tmp_path / 'net1.pt', '--embedding-cache', shared)
    calls = fake_run_model.calls
    train(run_cli, tmp_path / 'net2.pt', '--embedding-cache', shared)

    assert fake_run_model.calls == calls  # the second run embedded nothing
    assert not (tmp_path / plm.TRAIN_CACHE_DIRECTORY).exists()


# Sequences for Predictor.predict_batch(): of different lengths, with one repeated
BATCH_SEQUENCES = ['MKVLAAGIVGLLLA', 'ACDEFGHIKLMNPQRSTVWY', 'MKVLAAGIVGLLLA', 'GSGSYGQQ']


def test_predict_batch_embeds_every_sequence_at_once_and_keeps_nothing(fake_plm, run_cli, tmp_path, monkeypatch):
    train(run_cli, tmp_path / 'net.pt')
    # Temporary directories are made here, so it can be checked that the temporary cache is deleted
    temporary = tmp_path / 'temporary'
    temporary.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(temporary))
    predictor = Predictor(tmp_path / 'net.pt')

    fake_run_model.calls = 0
    batch = predictor.predict_batch(BATCH_SEQUENCES)

    # The three distinct sequences are embedded together, in one run of the model (predict() runs it for each)
    assert fake_run_model.calls == 1
    assert list(temporary.iterdir()) == []
    assert predictor.encoder.cache is None and predictor.encoder.context_cache is None
    for sequence, predicted in zip(BATCH_SEQUENCES, batch):
        np.testing.assert_allclose(predicted, predictor.predict(sequence), rtol=1e-5, atol=1e-6)


def test_predict_batch_fills_the_predictors_embedding_cache(fake_plm, run_cli, tmp_path):
    train(run_cli, tmp_path / 'net.pt')
    cache = tmp_path / 'predict_cache'
    predictor = Predictor(tmp_path / 'net.pt', embedding_cache=cache)

    first = predictor.predict_batch(BATCH_SEQUENCES)
    calls = fake_run_model.calls
    again = predictor.predict_batch(BATCH_SEQUENCES)

    assert (cache / f'{MODEL}.h5').is_file()
    assert fake_run_model.calls == calls  # the second batch was read from the cache
    for first_prediction, second_prediction in zip(first, again):
        np.testing.assert_array_equal(first_prediction, second_prediction)


def test_predict_batch_prints_nothing_unless_asked(fake_plm, run_cli, tmp_path, capsys):
    train(run_cli, tmp_path / 'net.pt')
    predictor = Predictor(tmp_path / 'net.pt')
    capsys.readouterr()

    predictor.predict_batch(BATCH_SEQUENCES)
    assert capsys.readouterr() == ('', '')
    predictor.predict_batch(BATCH_SEQUENCES, show_progress=True)
    assert 'PLM encoding' in capsys.readouterr().out


def test_no_cache_for_other_encodings(run_cli, tmp_path):
    filename, datatype, num_classes = EXAMPLE_TASKS['res_regress']
    run_cli(parrot_train.main, training_command('parrot-train', 'brnn', data_path(filename), tmp_path / 'net.pt',
                                                datatype, num_classes, '-e', '1', '--silent'))
    assert not (tmp_path / plm.TRAIN_CACHE_DIRECTORY).exists()

    with pytest.raises(ValueError, match='only applies to protein language model'):
        run_cli(parrot_train.main, training_command('parrot-train', 'brnn', data_path(filename), tmp_path / 'net2.pt',
                                                    datatype, num_classes, '-e', '1', '--silent', '--embedding-cache',
                                                    tmp_path / 'c'))
    with pytest.raises(ValueError, match='only applies to protein language model'):
        run_cli(parrot_predict.main, ['parrot-predict', data_path('seqfile.txt'), tmp_path / 'net.pt',
                                      tmp_path / 'out.txt', '--silent', '--embedding-cache', tmp_path / 'c'])


def preprocess(run_cli, output_file, *extra):
    """Split the residue-regression example data with parrot-preprocess, embedding every sequence ahead of time."""
    filename, datatype, _ = EXAMPLE_TASKS['res_regress']
    run_cli(parrot_preprocess.main, ['parrot-preprocess', data_path(filename), output_file, '-d', datatype, '-m',
                                     'regression', '--split', 'random', '--seed', '1', '--encode', MODEL, *extra])


def train_on_preprocessed(run_cli, output_file, network_file, *extra):
    """Train briefly on what preprocess() wrote, on its split."""
    split_file = output_file.with_name(output_file.stem + '_split_file.txt')
    run_cli(parrot_train.main, training_command('parrot-train', 'brnn', output_file, network_file, 'residues', 1,
                                                '--split', split_file, '-e', '1', '--encode', MODEL, '--seed', '1',
                                                '--silent', *extra))


def test_preprocess_embeds_every_sequence_of_its_output_for_training(fake_plm, run_cli, tmp_path):
    output_file = tmp_path / 'clean.tsv'
    cache = tmp_path / 'cache'
    preprocess(run_cli, output_file, '--embedding-cache', cache)

    sequences = [line[1] for line in pid.read_tsv_raw(str(output_file))]
    assert plm.EmbeddingCache(cache, MODEL, EMBEDDING_SIZE).missing(sequences) == []
    assert 'parrot-preprocess' in (cache / 'README.md').read_text()
    report = (tmp_path / 'clean_preprocess_report.txt').read_text()
    assert 'Encoding ahead of time' in report and f'--embedding-cache {cache}' in report
    assert report.rstrip().endswith('COMPLETED: preprocessing and encoding finished; '
                                   'review any warnings above before training.')

    # Training on the output finds every sequence in the cache, so embeds nothing
    calls = fake_run_model.calls
    train_on_preprocessed(run_cli, output_file, tmp_path / 'net.pt', '--embedding-cache', cache)
    assert fake_run_model.calls == calls


def test_preprocess_cache_is_where_training_looks_by_default(fake_plm, run_cli, tmp_path):
    output_file = tmp_path / 'clean.tsv'
    preprocess(run_cli, output_file)
    assert (tmp_path / plm.TRAIN_CACHE_DIRECTORY / f'{MODEL}.h5').is_file()

    # A network saved next to the output looks in the same default directory
    calls = fake_run_model.calls
    train_on_preprocessed(run_cli, output_file, tmp_path / 'net.pt')
    assert fake_run_model.calls == calls


def test_train_and_predict_with_an_earlier_layer(fake_plm, run_cli, tmp_path):
    (tmp_path / 'train').mkdir()
    train(run_cli, tmp_path / 'train' / 'net.pt', '--embedding-layer', '3')

    assert (tmp_path / 'train' / plm.TRAIN_CACHE_DIRECTORY / f'{MODEL}.layer3.h5').is_file()
    _, encoder = load_network(str(tmp_path / 'train' / 'net.pt'))
    assert encoder.layer == 3
    assert re.search(r'^layer +: 3$', (tmp_path / 'train' / 'net_info.txt').read_text(), re.MULTILINE)

    # parrot-predict embeds from the network's layer, and --encode need not give it
    seq_file = tmp_path / 'sequences.txt'
    seq_file.write_text('s1 ACDEFGHIK\n')
    run_cli(parrot_predict.main, ['parrot-predict', seq_file, tmp_path / 'train' / 'net.pt', tmp_path / 'out.txt',
                                  '--silent', '--encode', MODEL])
    assert (tmp_path / plm.PREDICT_CACHE_DIRECTORY / f'{MODEL}.layer3.h5').is_file()


def test_the_embedding_layer_needs_a_plm(run_cli, tmp_path):
    filename, datatype, num_classes = EXAMPLE_TASKS['res_regress']
    with pytest.raises(ValueError, match='--embedding-layer only applies to protein language model'):
        run_cli(parrot_train.main, training_command('parrot-train', 'brnn', data_path(filename), tmp_path / 'net.pt',
                                                    datatype, num_classes, '-e', '1', '--silent',
                                                    '--embedding-layer', '2'))


def test_preprocess_embeds_from_an_earlier_layer(fake_plm, run_cli, tmp_path):
    output_file = tmp_path / 'clean.tsv'
    cache = tmp_path / 'cache'
    preprocess(run_cli, output_file, '--embedding-cache', cache, '--embedding-layer', '-2')

    assert (cache / f'{MODEL}.layer{NUM_LAYERS - 1}.h5').is_file()
    report = (tmp_path / 'clean_preprocess_report.txt').read_text()
    assert f'--embedding-layer {NUM_LAYERS - 1}' in report and f'(layer {NUM_LAYERS - 1} of {NUM_LAYERS})' in report

    # Training from the same layer finds every sequence in the cache
    calls = fake_run_model.calls
    train_on_preprocessed(run_cli, output_file, tmp_path / 'net.pt', '--embedding-cache', cache,
                          '--embedding-layer', str(NUM_LAYERS - 1))
    assert fake_run_model.calls == calls


def test_preprocess_needs_encode_for_an_embedding_layer(run_cli, tmp_path):
    filename, datatype, _ = EXAMPLE_TASKS['res_regress']
    with pytest.raises(ValueError, match='--embedding-layer only applies with --encode'):
        run_cli(parrot_preprocess.main, ['parrot-preprocess', data_path(filename), tmp_path / 'out.tsv', '-d',
                                         datatype, '-m', 'regression', '--embedding-layer', '2'])


def test_preprocess_checks_sequences_before_writing_anything(fake_plm, run_cli, tmp_path, write_lines):
    data_file = write_lines('data.tsv', ['a ACDEF 1.0', 'b acdef 2.0'])
    with pytest.raises(ValueError, match='upper case'):
        run_cli(parrot_preprocess.main, ['parrot-preprocess', data_file, tmp_path / 'out.tsv', '-d', 'sequence', '-m',
                                         'regression', '--encode', MODEL])

    assert not (tmp_path / 'out.tsv').exists()
    assert not (tmp_path / plm.TRAIN_CACHE_DIRECTORY).exists()
    assert fake_run_model.calls == 0
    report = (tmp_path / 'out_preprocess_report.txt').read_text()
    assert 'FAILED: preprocessing did not complete' in report and 'upper case' in report
    assert 'No processed datafile or split-file was written by this run' in report


@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_encoding_failure_report_preserves_written_preprocessing(fake_plm, run_cli, tmp_path, monkeypatch,
                                                                error_type):
    output = tmp_path / 'clean.tsv'
    report_file = tmp_path / 'clean_preprocess_report.txt'
    split_file = tmp_path / 'clean_split_file.txt'

    def fail_encoding(*args, **kwargs):
        assert output.exists() and split_file.exists()
        pending_report = report_file.read_text()
        assert 'PREPROCESSED:' in pending_report and 'COMPLETED:' not in pending_report
        raise error_type('encoding stopped for test')

    monkeypatch.setattr(parrot_preprocess, 'prepare_encoding', fail_encoding)
    with pytest.raises(error_type, match='encoding stopped for test'):
        preprocess(run_cli, output, '--embedding-cache', tmp_path / 'cache')
    report = report_file.read_text()
    assert 'FAILED: encoding did not complete' in report and 'encoding stopped for test' in report
    assert 'have already been written' in report and 'cache retains encodings already stored' in report
    assert 'COMPLETED:' not in report and 'No processed datafile' not in report
    assert output.exists() and split_file.exists()


# ..........................................................................................
# The real model

def real_model_available() -> bool:
    """True if transformers is installed and the smallest ESM-2 model is already downloaded."""
    if importlib.util.find_spec('transformers') is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(f'facebook/{MODEL}', 'config.json'), str)


@pytest.mark.skipif(not real_model_available(), reason=f'{MODEL} is not downloaded')
def test_real_esm2_model(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    encoder = plm.PLMEncoder(MODEL)
    long_sequence = 'MKWVTFISLLFLFSSAYS' * 70  # 1,260 residues: two windows

    embeddings = encoder.embed(['ACDEFGHIKLMNPQRSTVWY', long_sequence])

    assert embeddings['ACDEFGHIKLMNPQRSTVWY'].shape == (20, EMBEDDING_SIZE)
    assert embeddings[long_sequence].shape == (1260, EMBEDDING_SIZE)
    assert np.all(np.isfinite(embeddings[long_sequence].astype(np.float32)))

    # Embedding a sequence alone or in a batch with others gives the same result
    alone = encoder.embed(['ACDEFGHIKLMNPQRSTVWY'])['ACDEFGHIKLMNPQRSTVWY'].astype(np.float32)
    np.testing.assert_allclose(alone, embeddings['ACDEFGHIKLMNPQRSTVWY'].astype(np.float32), atol=2e-2)

    # An earlier layer's embeddings are the full model's hidden state after that layer
    model, tokenizer = encoder._load_model()
    tokens = tokenizer(['ACDEFGHIKLMNPQRSTVWY'], return_tensors='pt')['input_ids']
    with torch.no_grad():
        hidden_states = model(input_ids=tokens, output_hidden_states=True).hidden_states
    earlier = plm.PLMEncoder(MODEL, layer=3).embed(['ACDEFGHIKLMNPQRSTVWY'])['ACDEFGHIKLMNPQRSTVWY']
    np.testing.assert_allclose(earlier.astype(np.float32), hidden_states[3][0, 1:21].numpy(), rtol=1e-3, atol=1e-3)


def esm_package_release() -> tuple[int, ...]:
    """The installed esm package's release numbers, e.g. (3, 5, 1) for '3.5.1'

    Returns
    -------
    tuple of int
        Empty if the version cannot be read, which includes Meta's fair-esm
        shadowing EvolutionaryScale's esm under the same import name.
    """
    try:
        release = re.match(r'\d+(\.\d+)*', importlib.metadata.version('esm'))
    except importlib.metadata.PackageNotFoundError:
        return ()
    return tuple(int(part) for part in release.group().split('.')) if release is not None else ()


def esmc_available() -> bool:
    """True if EvolutionaryScale's esm package is installed and ESM C 300M is already downloaded."""
    if importlib.util.find_spec('esm') is None or importlib.util.find_spec('esm.pretrained') is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    release = esm_package_release()
    if not release:
        return False
    # esm 3.5 moved ESM C's weights from EvolutionaryScale's own data root onto the Hugging Face Hub, so which
    # repository has to be cached depends on the installed esm. test_real_esmc_model runs with HF_HUB_OFFLINE=1,
    # so checking the wrong one makes the test fail to load the model instead of skipping.
    if release >= (3, 5):
        weights = try_to_load_from_cache('biohub/ESMC-300M', 'model.safetensors')
    else:
        weights = try_to_load_from_cache('EvolutionaryScale/esmc-300m-2024-12',
                                         'data/weights/esmc_300m_2024_12_v0.pth')
    return isinstance(weights, str)


@pytest.mark.skipif(not esmc_available(), reason='ESM C 300M is not downloaded')
def test_real_esmc_model(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    encoder = plm.PLMEncoder('esmc_300m')
    short, medium = 'ACDEFGHIKLMNPQRSTVWY', 'MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPF'

    embeddings = encoder.embed([short, medium])

    assert embeddings[short].shape == (20, 960) and embeddings[medium].shape == (len(medium), 960)

    # Embedding in a padded batch matches EvolutionaryScale's own forward pass on each sequence alone
    model, tokenizer = encoder._load_model()
    for sequence in (short, medium):
        tokens = tokenizer([sequence], return_tensors='pt')['input_ids']
        with torch.no_grad():
            alone = model(sequence_tokens=tokens).embeddings[0, 1:len(sequence) + 1].numpy()
        np.testing.assert_allclose(embeddings[sequence].astype(np.float32), alone, rtol=1e-2, atol=2e-2)

    # An earlier layer's embeddings are the full model's hidden state after that layer
    tokens = tokenizer([short], return_tensors='pt')['input_ids']
    with torch.no_grad():
        hidden_states = model(sequence_tokens=tokens).hidden_states
    earlier = plm.PLMEncoder('esmc_300m', layer=10).embed([short])[short]
    np.testing.assert_allclose(earlier.astype(np.float32), hidden_states[9][0, 1:21].numpy(), rtol=1e-2, atol=2e-2)

