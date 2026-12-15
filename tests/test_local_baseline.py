import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('local_baseline',Path(__file__).parents[1]/'scripts/local_baseline.py')
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)


def records(answers):
    return [{'sample':i,'qid':'q','text':r'\boxed{'+a+'}','truncated':False,'n_tokens':5} for i,a in enumerate(answers)]


def test_multi_alias_ties_are_scored_without_gold_selection():
    item={'qid':'q','task':'trivia','gold':['NYC','New York City']}
    out=baseline.score_group(item,records(['NYC']*4+['New York City']*4),0)
    assert out['majority_expected']==1 and out['majority_correct']
    assert out['tie'] and out['agreement']==.5
    wrong=baseline.score_group({**item,'gold':['Boston']},records(['NYC']*4+['New York City']*4),0)
    assert out['majority_key']==wrong['majority_key'] and not wrong['majority_correct']


def test_all_invalid_group_is_retained_wrong():
    item={'qid':'q','task':'arc','gold':'A'}
    rs=[{**r,'text':'no answer'} for r in records(['A']*8)]
    out=baseline.score_group(item,rs,0)
    assert out['agreement']==0 and not out['majority_correct'] and out['readable']==0


def test_pilot_summary_handles_single_class_and_expected_tie_accuracy():
    item={'qid':'q','task':'arc','gold':'A'}
    sampled={'q':records(['A']*4+['B']*4)}
    greedy={'q':records(['A'])}
    summary,rows=baseline.summarize([item],sampled,greedy,0,n_boot=20)
    assert summary['majority_expected']==.5
    assert summary['auroc'] is None and summary['no_ties_auroc'] is None
    assert summary['vote_minus_greedy']==-.5
