"""Data leakage regressions and independent checks of the one-step trainer."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from introspect.integrity import deduplicate_trivia, validate_disjoint, validate_unique
from introspect.lora import add_lora, lora_disabled

ROOT = Path(__file__).parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grpo = script('grpo')


def test_trivia_dedup_is_order_independent_merges_aliases_and_text():
    rows = [{'qid': q, 'question': 'Who?', 'gold': [g], 'task': 'trivia'}
            for q, g in [('a', 'X'), ('a', 'Y'), ('b', 'Z')]]
    unique = deduplicate_trivia(rows)
    assert unique == deduplicate_trivia(rows[::-1])
    assert len(unique) == 1 and unique[0]['gold'] == ['X', 'Y', 'Z']
    conflict = rows + [{'qid': 'a', 'question': 'Different?', 'gold': ['X']}]
    with pytest.raises(ValueError, match='conflicting'):
        deduplicate_trivia(conflict)
    assert [r['qid'] for r in deduplicate_trivia(conflict, True)] == ['b']


def test_split_guards_ids_text_and_duplicate_predictions():
    row = {'qid': 'a', 'question': 'How many?', 'gold': '1'}
    with pytest.raises(ValueError, match='overlap'):
        validate_disjoint([row], [{**row, 'qid': 'b'}], 'task')
    with pytest.raises(ValueError, match='duplicate'):
        validate_unique([{'qid': 'a'}, {'qid': 'a'}], 'predictions', questions=False)
    with pytest.raises(ValueError):
        grpo.split_dev(10, 10)


def test_no_ties_mask_is_independent_of_gold(tmp_path):
    analysis = script('auroc_groups')
    d = tmp_path / 'model'; d.mkdir()
    path = d / 'gsm8k_test.per_question.npz'
    arr = dict(qids=np.array(['a', 'b', 'c', 'd']), top_count=np.array([[4, 4, 8, 0]]),
               maj_correct=np.array([[1, 0, 1, 0]]), tie=np.array([[1, 1, 0, 0]]),
               maj_expected=np.array([[.5, 0, 1, 0]]))
    np.savez(path, **arr)
    assert analysis.load(tmp_path, 'model', 'gsm8k_test', 'all')['keep'].all()
    mask = analysis.load(tmp_path, 'model', 'gsm8k_test', 'no-ties')['keep']
    assert mask.tolist() == [[False, False, True, False]]
    arr['maj_expected'] = 1 - arr['maj_expected']
    np.savez(path, **arr)
    assert np.array_equal(mask, analysis.load(tmp_path, 'model', 'gsm8k_test', 'no-ties')['keep'])


def test_vote_gold_diagnostics_distinguish_harmful_and_zero_groups():
    keys = ['A', 'A', 'B', 'B', 'B', 'A', 'C', 'C', 'C']
    correct = [True, True, False, False, False, True, True, True, True]
    stats = grpo.reward_diagnostics(keys, correct, 3)
    assert stats['vote_gold_aligned_groups'] == pytest.approx(1/3)
    assert stats['vote_gold_opposed_groups'] == pytest.approx(1/3)
    assert stats['vote_signal_groups'] == pytest.approx(2/3)


def test_logp_objective_gradient_matches_on_policy_ratio_with_kl():
    torch.manual_seed(2)
    logits = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
    tokens = torch.randint(0, 7, (3, 4))
    lp = logits.log_softmax(-1).gather(-1, tokens[..., None]).squeeze(-1)
    ref = lp.detach() + .1 * torch.randn_like(lp)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]])
    adv = torch.tensor([1., -1., .5])
    loss, _ = grpo.policy_loss(lp, ref, adv, mask, mask.sum(), .04)
    actual = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    ratio = (lp - lp.detach()).exp()
    kl = (ref - lp).exp() - (ref - lp) - 1
    oracle = ((-ratio * adv[:, None] + .04 * kl) * mask).sum() / mask.sum()
    expected = torch.autograd.grad(oracle, logits)[0]
    torch.testing.assert_close(actual, expected)
    assert actual[0, 2:].abs().sum() == 0


def tiny_model():
    # Local random weights: exercises the actual HF forward path, no download or GPU.
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(5)
    config = Qwen2Config(vocab_size=31, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=64, attention_dropout=0.0)
    config._attn_implementation = 'eager'
    return Qwen2ForCausalLM(config).eval()


def test_token_logps_match_full_logits_and_left_padding():
    model = tiny_model()
    ids = torch.tensor([[0, 0, 5, 6, 7, 8], [0, 2, 3, 4, 5, 6]])
    mask = ids.ne(0).long()
    actual = grpo.token_logps(model, ids, mask, 4, 2)
    for i, start in enumerate([2, 1]):
        seq = ids[i:i+1, start:]
        logits = model(seq, use_cache=False).logits
        full = logits[:, -3:-1].log_softmax(-1).gather(-1, seq[:, -2:, None]).squeeze(-1)
        torch.testing.assert_close(actual[i:i+1], full, atol=1e-6, rtol=1e-5)


def test_lora_microbatch_checkpointing_and_zero_reward():
    model = tiny_model()
    params = add_lora(model, 2, 4)
    ids = torch.tensor([[0, 3, 4, 5, 6], [2, 3, 4, 7, 0], [0, 2, 3, 9, 8]])
    attn = ids.ne(0).long()
    completion_mask = attn[:, 3:].float()
    advantages = torch.tensor([1., -1., .5])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    def gradient(micro, adv):
        model.zero_grad(set_to_none=True)
        for b in range(0, 3, micro):
            sl = slice(b, b + micro)
            length = int(completion_mask[sl].sum(1).max())
            batch = ids[sl, :3+length]; am = attn[sl, :3+length]
            with torch.no_grad(), lora_disabled(model):
                ref = grpo.token_logps(model, batch, am, 3, length)
            lp = grpo.token_logps(model, batch, am, 3, length)
            loss, _ = grpo.policy_loss(lp, ref, adv[sl], completion_mask[sl, :length],
                                       completion_mask.sum(), .04)
            loss.backward()
        return [p.grad.clone() for p in params]

    whole = gradient(3, advantages)
    micro = gradient(1, advantages)
    for a, b in zip(whole, micro):
        torch.testing.assert_close(a, b, atol=2e-7, rtol=1e-4)
    zero = gradient(1, torch.zeros(3))
    assert all(torch.count_nonzero(g) == 0 for g in zero)
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0)
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(before, params))


def test_generation_eos_mask_excludes_all_padding():
    class Tokenizer:
        pad_token_id = 0
        def __call__(self, *args, **kwargs):
            class Batch(dict):
                def to(self, device): return self
            return Batch(input_ids=torch.tensor([[2, 3], [2, 3]]), attention_mask=torch.ones(2, 2).long())
        def decode(self, tokens, **kwargs): return ','.join(map(str, tokens.tolist()))
    class Model:
        device = 'cpu'
        def eval(self): pass
        def generate(self, **kwargs): return torch.tensor([[2, 3, 5, 1, 0, 0], [2, 3, 6, 7, 8, 9]])
    _, _, _, mask, trunc, texts = grpo.generate(Model(), Tokenizer(), ['a', 'b'], 1, 4, True, [1])
    assert mask.tolist() == [[True, True, False, False], [True]*4]
    assert trunc.tolist() == [False, True]
    assert texts == ['5', '6,7,8,9']


def test_old_arrays_recover_all_ties_from_raw_without_gold(tmp_path):
    import json
    analysis = script('auroc_groups')
    folder = tmp_path / 'model'; folder.mkdir()
    np.savez(folder / 'gsm8k_test.per_question.npz', qids=np.array(['q']),
             top_count=np.array([[4]]), maj_expected=np.array([[0.]]), maj_correct=np.array([[0.]]))
    with (folder / 'gsm8k_test.seed0.jsonl').open('w') as f:
        for i in range(8):
            f.write(json.dumps({'qid': 'q', 'sample': i, 'text': r'\boxed{' + str(i//4 + 1) + '}'}) + '\n')
    assert not analysis.load(tmp_path, 'model', 'gsm8k_test', 'no-ties')['keep'].any()


def test_prepared_commands_do_not_evaluate_test_in_pilot():
    import json
    launcher = script('run_prepared')
    config = json.loads((ROOT / 'configs/review_runs.json').read_text())
    for run in config['runs']:
        cmd = launcher.command(config, run)
        if run['stage'] in ('pilot', 'validate'):
            assert cmd[cmd.index('--eval-n')+1] == '0'
        if run['cmd'] == 'eval':
            assert '--reward' not in cmd and '--lr' not in cmd


def test_train_resume_matches_uninterrupted_and_refuses_changed_data(tmp_path, monkeypatch):
    """Actual optimizer, checkpoints, loss and probes; fixed toy rollouts, no model download."""
    import json
    import introspect.generate as generation
    from introspect.lora import lora_state

    data = tmp_path / 'data'; data.mkdir()
    rows = [{'qid': str(i), 'question': f'Question {i}', 'gold': 'A', 'task': 'arc'} for i in range(6)]
    for name, selected in [('arc_train', rows[:5]), ('arc_eval', rows[5:])]:
        (data / f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    monkeypatch.setattr(generation, 'load_model', lambda *a: (None, tiny_model()))
    monkeypatch.setattr(generation, 'pick_device', lambda: 'cpu')
    monkeypatch.setattr(generation, 'build_prompts', lambda tok, qs, *a: qs)
    monkeypatch.setattr(generation, 'check_plain_decoding', lambda *a, **k: None)
    monkeypatch.setattr(grpo, 'eos_ids', lambda *a: [1])

    def rollout(model, tokenizer, prompts, n, max_new, do_sample, eos):
        size = len(prompts)*n
        ids = torch.tensor([[2, 3]]*size)
        comp = torch.tensor([[4 + i%2, 1] for i in range(size)])
        texts = [r'\boxed{A}' if i%2 == 0 else r'\boxed{B}' for i in range(size)]
        return ids, torch.ones_like(ids), comp, torch.ones_like(comp, dtype=torch.bool), torch.zeros(size, dtype=torch.bool), texts
    monkeypatch.setattr(grpo, 'generate', rollout)
    args = SimpleNamespace(task='arc', reward='gold', model='tiny', seed=0, lr=3e-5, beta=.001,
                           batch_q=2, group=2, micro=1, lora_r=2, lora_alpha=4, dev_n=1,
                           max_new_tokens=2, data=str(data), steps=2, ckpt_every=1,
                           probe_every=1, eval_batch=2, eval_n=0, out=str(tmp_path/'whole'))
    grpo.cmd_train(args)
    whole = torch.load(Path(args.out)/'ckpt.pt', weights_only=True)
    args.out = str(tmp_path/'resumed'); args.steps=1
    grpo.cmd_train(args)
    # Simulate a partial JSON write following the saved checkpoint.
    with (Path(args.out)/'train_log.jsonl').open('a') as f: f.write('{"step":')
    args.steps=2
    grpo.cmd_train(args)
    resumed = torch.load(Path(args.out)/'ckpt.pt', weights_only=True)
    for k in whole['lora']:
        torch.testing.assert_close(whole['lora'][k], resumed['lora'][k], rtol=0, atol=0)
    assert [json.loads(l)['step'] for l in (Path(args.out)/'train_log.jsonl').read_text().splitlines()] == [1,2]
    with (data/'arc_train.jsonl').open('a') as f: f.write('\n')
    with pytest.raises(SystemExit, match='changed'):
        grpo.cmd_train(args)
