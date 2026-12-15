"""Pure-function tests for E5 (self-certainty scoring) and E6 (judge clustering)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import judge_agreement as ja  # noqa: E402
import score_certainty as sc  # noqa: E402


def test_completion_positions_predict_completion_tokens():
    # prompt of 4 tokens, completion of 3: logits at positions 3, 4, 5 predict tokens 4, 5, 6
    assert sc.completion_positions(4, 3) == slice(3, 6)


def test_within_group_auroc_skips_single_class_and_masked():
    cert = np.array([[1, 2, 3, 4, 5, 6, 7, 8.], [1] * 8, [8, 7, 6, 5, 4, 3, 2, 1.]])
    y = np.array([[0, 0, 0, 0, 1, 1, 1, 1], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1]], bool)
    mean, per_q = sc.within_group_auroc(cert, y)
    assert np.isnan(per_q[1]) and per_q[0] == 1.0 and per_q[2] == 0.0 and mean == 0.5
    keep = np.ones_like(y)
    keep[0, 4:] = False  # leaves only wrong answers in question 0
    _, per_q = sc.within_group_auroc(cert, y, keep)
    assert np.isnan(per_q[0])


def test_within_group_auroc_ignores_nan_certainty():
    cert = np.array([[np.nan, 2, 3, 4, 5, 6, 7, 8.]])
    y = np.array([[1, 0, 0, 0, 1, 1, 1, 1]], bool)
    _, per_q = sc.within_group_auroc(cert, y)
    assert per_q[0] == 1.0


def test_majority_first_seen_wins_ties():
    assert sc.majority(['B', None, 'A', 'A', 'B']) == ('B', 2)
    assert sc.majority([None, None]) == (None, 0)


def test_cluster_groups_judged_equivalent_and_keeps_unreadable_apart():
    keys = ['george iii', 'king george iii', None, 'paris', 'george iii', None]
    same = lambda a, b: {a, b} == {'george iii', 'king george iii'}
    clusters = ja.cluster(keys, same)
    assert clusters == [[0, 1, 4], [2], [3], [5]]


def test_group_outcome_uses_most_frequent_member_for_correctness():
    keys = ['king george iii', 'george iii', 'george iii', 'paris', None, None, None, None]
    same = lambda a, b: {a, b} == {'george iii', 'king george iii'}
    agree, maj, anyc = ja.group_outcome(keys, {'george iii'}, same)
    assert agree == 3 / 8 and maj and anyc
    agree, maj, anyc = ja.group_outcome(keys, {'george iii'}, lambda a, b: False)
    assert agree == 2 / 8 and maj  # exact match: 'george iii' x2 is the largest cluster


def test_pair_key_is_order_free():
    assert ja.pair_key('q', 'a', 'b') == ja.pair_key('q', 'b', 'a')


def test_distinct_pairs_only_readable_distinct_keys():
    groups = [({'qid': 'q1', 'question': 'Q?'}, ['a', 'b', 'a', None], ['A', 'B', 'a', None])]
    pairs = ja.distinct_pairs(groups)
    assert list(pairs.values()) == [('Q?', 'a', 'b', 'A', 'B')]


def test_kappa_perfect_and_chance():
    y = np.array([1, 0, 1, 0])
    assert ja.kappa(y, y) == 1.0
    assert ja.kappa(y, np.array([1, 1, 0, 0])) == 0.0


def test_exact_match_replays_sweep_seeded_ties_and_unreadable_answers():
    from local_baseline import score_group
    item = dict(qid='q1', task='trivia', gold=['oslo'])
    for keys in ([None] * 8, [None, 'oslo'] + [None] * 6, [None, 'oslo', 'rome', 'oslo', 'rome', None, None, None]):
        samples = [dict(text=r'\boxed{' + k + '}' if k else '', n_tokens=1, truncated=False) for k in keys]
        for seed in range(5):
            old = score_group(item, samples, seed)
            new = ja.group_outcome(keys, {'oslo'}, lambda a, b: False, item['qid'], seed)
            assert new[:2] == (old['agreement'], old['majority_correct'])


def test_threshold_can_reject_all_dev_pairs():
    f1 = np.array([.2, .3, .7])
    assert ja.fit_threshold(f1, np.zeros(3)) > f1.max()


def test_e5_does_not_silently_pair_incomplete_or_duplicate_groups():
    import pytest
    rows = [dict(qid='q', sample=i) for i in range(8)]
    items = [dict(qid='q')]
    sc.validate_pass(rows, items)
    sc.validate_pass(rows[:4], items, limit=4)
    for bad in [rows[:-1], rows[:-1] + [rows[1]], rows + [dict(qid='q2', sample=0)]]:
        with pytest.raises(ValueError):
            sc.validate_pass(bad, items)


def test_e5_uses_dev_share_and_strict_readability_boundary():
    import e5_training_report as report
    assert report.collapse(dict(top_share=.90, readable=1))
    assert report.collapse(dict(top_share=.30, readable=.495))
    assert not report.collapse(dict(top_share=.25, readable=.50))
    assert report.outcomes(5, 3) == 'still collapses at 3B'
    assert report.outcomes(5, 2) == 'collapse weakens with size'
    assert report.outcomes(3, 1) == 'mixed'
    assert report.interval([.2]*5, [.2]*5) == dict(mean=0, low=0, high=0)


def test_e5_train_script_isolates_smoke_and_propagates_failure(tmp_path):
    import os
    import subprocess
    sh = Path(__file__).resolve().parents[1] / 'scripts/e5_train_one.sh'
    stub = tmp_path / 'python'
    stub.write_text('#!/bin/bash\necho "$@"\nexit 7\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ['PATH'], ENV_SH='/dev/null',
               E5_OUT=str(tmp_path/'job'), STEPS='1')
    failed = subprocess.run(['bash', str(sh), '3B', '0'], cwd=tmp_path, env=env)
    assert failed.returncode == 7
    assert 'smoke/arc4-certainty-3b-s0' in (tmp_path/'job/smoke/logs/3b-0.log').read_text()
    assert not (tmp_path/'job/logs').exists()
