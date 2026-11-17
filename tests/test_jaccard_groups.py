"""Exact binary k-mer grouping agrees with an independent all-pairs set implementation."""

import csv
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from parrot.checkpoint import load_network
from parrot.scripts import nested_cv as cli, parrot_optimize, training_parser
from parrot.tools.jaccard_groups import component_labels

from tests.test_nested_cv import command


def independent_components(sequences, k, threshold):
    words = [{seq[i:i+k] for i in range(len(seq)-k+1)} for seq in sequences]
    groups = [{i} for i in range(len(sequences))]
    for i in range(len(sequences)):
        for j in range(i):
            union = words[i] | words[j]
            if union and len(words[i] & words[j])/len(union) >= threshold:
                combined = groups[i] | groups[j]
                for member in combined:
                    groups[member] = combined
    return np.asarray([min(group) for group in groups])


@pytest.mark.parametrize('k,threshold,batch', [(2, .5, 1), (2, .500001, 4), (3, .3, 7), (3, 1., 128)])
def test_group_membership_is_exact_and_independent_of_query_batches(k, threshold, batch, monkeypatch):
    rng = np.random.default_rng(832)
    sequences = ['ACDE', 'CDEF', 'DEFG', 'AAAAAA', 'AA', 'ACDE']
    sequences += [''.join(rng.choice(list('ACDEFGKL'), size=17)) for _ in range(24)]

    def no_dense(*args, **kwargs):
        pytest.fail('Jaccard grouping must not allocate a dense all-pairs matrix')

    monkeypatch.setattr(csr_matrix, 'toarray', no_dense)
    np.testing.assert_array_equal(component_labels(sequences, k, threshold, batch),
                                  independent_components(sequences, k, threshold))


def test_binary_counts_and_transitive_components_are_preserved():
    labels = component_labels(['ACDE', 'CDEF', 'DEFG', 'AAAAAA', 'AA'], 2, .5)
    np.testing.assert_array_equal(labels, [0, 0, 0, 3, 3])


@pytest.mark.parametrize('k,threshold', [(0, .3), (9, .3), (True, .3), (2.5, .3),
    (3, 0.), (3, 1.1), (3, float('nan')), (3, float('inf'))])
def test_invalid_criteria_fail(k, threshold):
    with pytest.raises(ValueError):
        component_labels(['ACDE'], k, threshold)


def test_jaccard_merges_parent_groups_and_exact_short_duplicates(tmp_path):
    sequences = ['ACDE', 'CDEF', 'DEFG', 'KKKK', 'A', 'A']
    rows = [[str(i), sequence, [0., 1.]] for i, sequence in enumerate(sequences)]
    groups, description = cli.make_groups(rows, 'jaccard', None, jaccard_k=2, jaccard_threshold=.5)
    assert len(set(groups[:3])) == 1 and groups[4] == groups[5]
    assert len(set(groups)) == 3 and 'binary 2-mer Jaccard >= 0.5' in description
    path = tmp_path/'groups.txt'
    path.write_text('parent\na\nb\nparent\nx\ny\n')
    groups, _ = cli.make_groups(rows, 'jaccard', str(path), jaccard_k=2, jaccard_threshold=.5)
    assert len(set(groups[:4])) == 1 and groups[4] == groups[5]
    assert len(set(groups)) == 2


def test_nested_csv_cli_derives_groups_and_trains_final_model(tmp_path, run_cli):
    args = command(tmp_path)
    args[1] = 'conditioned_mlp_blend'
    args[args.index('--split')+1] = 'jaccard'
    index = args.index('--group-file')
    del args[index:index+2]
    original = tmp_path/'data.tsv'
    path = tmp_path/'data.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ID', 'sequence', 'PBS', 'Triton'])
        writer.writerows(line.split() for line in original.read_text().splitlines())
    original.unlink()
    (tmp_path/'groups.txt').unlink()
    args[args.index('--input-file')+1] = path
    run_cli(parrot_optimize.main, [*args, '--jaccard-k', '3', '--jaccard-threshold', '.9', '--kernel-search-off'])
    folder = tmp_path/'final_nested_cv'
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['status'] == 'complete' and manifest['group_file_sha256'] is None
    assert manifest['rows'] == 24 and 'binary 3-mer Jaccard >= 0.9' in manifest['grouping']
    assert len(manifest['fold_plan']) == 6
    with (folder/'oof_predictions.tsv').open() as handle:
        assert len(list(csv.DictReader(handle, delimiter='\t'))) == 48
    model, _ = load_network(str(tmp_path/'final.pt'))
    assert len(model.kernel_state['reference']) == 24


@pytest.mark.parametrize('split,nested', [('random', True), ('kmer', True), ('jaccard', False)])
def test_jaccard_flags_require_matching_nested_mode(split, nested):
    args = training_parser.parse_arguments(parrot_optimize.build_parser(), ['conditioned_mlp',
        '--input-file', 'data.tsv', '--output-network', 'model.pt', '--regression', '--split', split,
        '--jaccard-k', '3', *(['--nested-cv', '3'] if nested else [])])
    with pytest.raises(ValueError, match='require --nested-cv with --split jaccard'):
        parrot_optimize.check_search_arguments(args)
