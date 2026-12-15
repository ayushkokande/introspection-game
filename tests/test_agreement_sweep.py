import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import agreement_sweep as sweep


@pytest.mark.parametrize('temperature',[.3,.7,1.])
def test_temperature_check_accepts_only_requested_transform(temperature):
    class Batch(dict):
        def to(self, device): return self
    class Tokenizer:
        pad_token_id=0
        def __call__(self,*a,**k): return Batch(input_ids=torch.tensor([[1,2]]))
    class Model:
        device='cpu'
        generation_config=SimpleNamespace(temperature=1.)
        bad=False
        def generate(self,**kwargs):
            raw=torch.tensor([[1.,2.,3.]])
            scores=raw/self.generation_config.temperature
            if self.bad: scores[0,0]=-float('inf')
            return SimpleNamespace(logits=[raw],scores=[scores])
    model=Model()
    sweep.verify_temperature(Tokenizer(),model,'prompt',temperature,True)
    model.bad=True
    with pytest.raises(ValueError,match='unexpected'):
        sweep.verify_temperature(Tokenizer(),model,'prompt',temperature,True)


def test_config_output_count_and_greedy_not_repeated():
    cfg=json.loads((ROOT/'configs/agreement_sweep.json').read_text())
    sweep.validate_config(cfg)
    assert len(cfg['models'])*len(cfg['tasks'])*cfg['questions_per_task']*len(cfg['temperatures'])*8==28800
    assert len(cfg['models'])*len(cfg['tasks'])*cfg['questions_per_task']==1200
    assert sweep.temperature_name(.3)=='t0.3'


def test_selection_is_nested_and_identical_across_temperatures():
    rows=[{'qid':str(i),'question':str(i)} for i in range(300)]
    small=sweep.select_questions(rows,50,0)
    full=sweep.select_questions(rows,100,0)
    assert {r['qid'] for r in small} <= {r['qid'] for r in full}
    assert full==sweep.select_questions(rows,100,0)
