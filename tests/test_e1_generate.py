"""CPU-only E1 contract and requeue tests; no Hub or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import e1_generate as worker
import e1_jobs

MODELS = json.loads(e1_jobs.PINS.read_text())
QWEN = next(iter(MODELS))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def setup_pass(tmp_path, stage="dev", name="seed0", n_test=300, task="arc"):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    args = argparse.Namespace(model=QWEN, revision=MODELS[QWEN], stage=stage, name=name,
                              task=task, n_test=n_test, data=data, out=tmp_path / "out")
    rows = [{"qid": f"q{i}", "question": f"Question {i}", "task": task,
             "gold": "B" if task == "arc" else "yes"} for i in range(200 if stage == "dev" else 300)]
    write_rows(data / f"{task}_{stage}.jsonl", rows)
    return args


def path_for(args):
    return args.out / args.model.split("/")[-1] / f"{args.task}_{args.stage}.{args.name}.jsonl"


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("stage,index,n_test", [("dev", 19, 300), ("test", 59, 250)])
def test_worker_cli_accepts_exact_jobs_command(monkeypatch, tmp_path, stage, index, n_test):
    model, revision, task, name = e1_jobs.passes(stage)[index]
    args = setup_pass(tmp_path, stage=stage, task=task)
    monkeypatch.setattr(sys, "argv", ["e1_jobs.py", "worker", "--index", str(index),
                        "--stage", stage, "--n-test", str(n_test), "--data", str(args.data),
                        "--out", str(args.out)])
    calls = []

    def execv(executable, cmd):
        assert executable == cmd[0] == sys.executable
        assert Path(cmd[1]).resolve() == Path(worker.__file__).resolve()
        worker.main(cmd[2:])

    def run(parsed):
        items, meta = worker.prepare(parsed)
        assert (meta["model"], meta["revision"], meta["task"], meta["pass"]) == (
            model, revision, task, name)
        assert [r["qid"] for r in items] == [f"q{i}" for i in range(200 if stage == "dev" else n_test)]
        calls.append(parsed.out)

    monkeypatch.setattr(e1_jobs.os, "execv", execv)
    monkeypatch.setattr(worker, "run", run)
    e1_jobs.main()
    assert calls == [args.out]


def test_every_frozen_recipe(tmp_path):
    args = setup_pass(tmp_path, stage="test")
    setup_pass(tmp_path, stage="test", task="yesno")
    batches = dict(zip(MODELS, [(256, 48), (192, 32), (128, 16), (160, 24), (64, 8)]))
    prefix = (r'Please reason step by step, and put your final answer within \boxed{}. Important: '
              r'the last line of your response must be "The final answer is \boxed{X}", where X is ')
    ids = set()
    for args.model, args.revision, args.task, args.name in e1_jobs.passes("test"):
        items, recipe = worker.prepare(args)
        sampled = args.name != "greedy"
        assert len(items) == 300
        assert recipe["instruction"] == prefix + (
            "either yes or no." if args.task == "yesno"
            else "only the letter of the correct option (A, B, C or D).")
        assert recipe["template_kwargs"] == {"date_string": "26 Jul 2024"}
        assert recipe["batch_prompts"] == batches[args.model][int(sampled)]
        assert recipe["seed"] == (int(args.name[4:]) if sampled else 0)
        assert recipe["decoding"] == dict(do_sample=sampled, n=8 if sampled else 1, max_new_tokens=1024)
        assert recipe["sampling"] == dict(temperature=1., top_k=0, top_p=1., repetition_penalty=1.)
        ids.add(recipe["pass_id"])
    assert len(ids) == 60


def test_preparation_manifest_binds_order_before_first_pass(tmp_path):
    args = setup_pass(tmp_path)
    split = args.data / "arc_dev.jsonl"
    manifest = args.data / "MANIFEST"
    manifest.write_text(f"{hashlib.sha256(split.read_bytes()).hexdigest()}  {split.name}\n")
    _, meta = worker.prepare(args)
    assert meta["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    write_rows(split, reversed(list(map(json.loads, split.read_text().splitlines()))))
    with pytest.raises(ValueError, match="checksum"):
        worker.run(args)
    assert not args.out.exists()


@pytest.mark.parametrize("problem", ["no_data", "short", "duplicate_outside_prefix",
                                      "wrong_task", "bad_pass", "dev_seed1", "unpinned"])
def test_invalid_inputs_before_model_load(monkeypatch, tmp_path, problem):
    args = setup_pass(tmp_path, stage="test", n_test=250)
    path = args.data / "arc_test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if problem == "no_data":
        path.unlink()
    elif problem == "short":
        write_rows(path, rows[:250])
    elif problem == "duplicate_outside_prefix":
        write_rows(path, rows[:-1] + rows[:1])
    elif problem == "wrong_task":
        write_rows(path, [dict(rows[0], task="yesno"), *rows[1:]])
    elif problem == "bad_pass":
        args.name = "seed5"
    elif problem == "dev_seed1":
        args.stage, args.name = "dev", "seed1"
    else:
        args.revision = "main"
    monkeypatch.setattr(worker, "load_cached", lambda *_: pytest.fail("unexpected model load"))
    with pytest.raises((ValueError, FileNotFoundError)):
        worker.run(args)
    assert not args.out.exists()


@pytest.fixture
def engine(monkeypatch):
    """Run the real E0 batching, seeding, prompt rendering, plain check and JSONL writer."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("transformers")
    import torch
    from introspect import generate

    # E0 normally seeds every accelerator. These test tensors and RNG are CPU only.
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    state = SimpleNamespace(calls=0, fail_at=None, suffix="", filtered=False)

    class Encoding(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class Tokenizer:
        pad_token_id = eos_token_id = 0

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, date_string):
            assert not tokenize and add_generation_prompt and date_string == "26 Jul 2024"
            assert len(messages) == 1 and messages[0]["role"] == "user"
            return messages[0]["content"] + state.suffix

        def __call__(self, texts, return_tensors=None, **kw):
            # Vary lengths to exercise sorting and the persisted batch boundary.
            ids = [[1] * (len(t) % 7 + 1) for t in texts]
            if return_tensors is None:
                return {"input_ids": ids}
            size = max(map(len, ids))
            return Encoding(input_ids=torch.tensor([[0] * (size - len(i)) + i for i in ids]))

        def decode(self, ids, **kw):
            return str(ids)

    class Model:
        generation_config = SimpleNamespace(eos_token_id=0)
        name_or_path = "fake-cached-snapshot"
        device = "cpu"

        def generate(self, input_ids, do_sample, max_new_tokens, pad_token_id, **kw):
            if kw.get("return_dict_in_generate"):
                assert max_new_tokens == 8
                scores = torch.zeros(2) if state.filtered else torch.ones(2)
                return SimpleNamespace(logits=[torch.ones(2)], scores=[scores])
            assert max_new_tokens == 1024 and pad_token_id == 0
            n = kw["num_return_sequences"]
            assert n == (8 if do_sample else 1)
            state.calls += 1
            if state.calls == state.fail_at:
                raise InterruptedError("simulated requeue")
            prefix = input_ids.repeat_interleave(n, dim=0)
            token = torch.randint(1, 2000, (len(prefix), 1)) if do_sample else torch.ones_like(prefix[:, :1])
            return torch.cat([prefix, token, torch.zeros_like(token)], dim=1)

    def load(model, revision):
        assert MODELS[model] == revision
        return generate, Tokenizer(), Model(), {"test_backend": "cpu"}

    monkeypatch.setattr(worker, "load_cached", load)
    monkeypatch.setattr(generate, "environment", lambda: {"test_backend": "cpu"})
    return state


@pytest.mark.parametrize("name", ["greedy", "seed0"])
def test_nonplain_decoding_fails_before_batch_writes(tmp_path, engine, name):
    args = setup_pass(tmp_path, name=name)
    engine.filtered = True
    with pytest.raises(RuntimeError, match="decoding is not plain"):
        worker.run(args)
    assert engine.calls == 0 and not path_for(args).exists()
    assert not read(path_for(args).with_suffix(".timing.json"))["complete"]


def test_requeue_preserves_batches_rng_and_attempt_timing(tmp_path, engine, monkeypatch):
    args = setup_pass(tmp_path)
    output = path_for(args)
    work = output.parent / f".{output.stem}.work" / "rows.jsonl"
    timing_path = output.with_suffix(".timing.json")
    engine.fail_at = 2
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    with pytest.raises(InterruptedError):
        worker.run(args)
    timing = read(timing_path)
    assert not output.exists() and not timing["complete"]
    first, = timing["attempts"]
    assert first["complete"] is False and first["error"] == "InterruptedError"
    assert first["completions"] == 48 * 8 and first["tokens"] == 48 * 8
    assert first["slurm"]["SLURM_JOB_ID"] == "123"
    assert first["worker_seconds"] >= first["generation_seconds"] > 0
    qids_done = {json.loads(line)["qid"] for line in work.read_text().splitlines()}
    qid = next(f"q{i}" for i in range(200) if f"q{i}" not in qids_done)
    with work.open("ab") as f:
        f.write((json.dumps(dict(qid=qid, sample=0, n_tokens=1, truncated=False, text="partial"))
                 + "\n").encode() + b'{"text":"\xc3')
    engine.suffix = "changed template rendering"
    with pytest.raises(ValueError, match="rendered prompts"):
        worker.run(args)
    engine.suffix = ""
    assert worker.run(args) == output
    original = output.read_bytes()
    timing = read(timing_path)
    assert timing["pass_id"] == read(output.with_suffix(".meta.json"))["pass_id"]
    assert timing["complete"] and timing["output_sha256"] == hashlib.sha256(original).hexdigest()
    assert [a["complete"] for a in timing["attempts"]] == [False, False, True]
    assert [a["completions"] for a in timing["attempts"]] == [384, 0, (200 - 48) * 8]
    assert not work.exists()
    args.out = tmp_path / "uninterrupted"
    assert worker.run(args).read_bytes() == original


def test_commit_window_and_idempotent_retry(tmp_path, monkeypatch, engine):
    args = setup_pass(tmp_path, stage="test", name="seed4", n_test=250)
    output = path_for(args)
    replace = worker.os.replace

    def interrupt_publish(src, dst):
        if dst == output:
            raise InterruptedError("simulated kill after committing timing")
        replace(src, dst)

    monkeypatch.setattr(worker.os, "replace", interrupt_publish)
    with pytest.raises(InterruptedError):
        worker.run(args)
    assert not output.exists()
    timing_path = output.with_suffix(".timing.json")
    timing = timing_path.read_bytes()
    assert read(timing_path)["complete"]
    monkeypatch.setattr(worker.os, "replace", replace)
    monkeypatch.setattr(worker, "load_cached", lambda *_: pytest.fail("unexpected model load"))
    assert worker.run(args) == worker.run(args) == output
    meta, sealed = worker.verify_published(output, *worker.prepare(args))
    assert meta["pass_id"] == sealed["pass_id"] and sealed["complete"]
    assert timing_path.read_bytes() == timing
    pairs = [(r["qid"], r["sample"]) for r in map(json.loads, output.read_text().splitlines())]
    assert len(pairs) == 250 * 8
    assert set(pairs) == {(f"q{i}", s) for i in range(250) for s in range(8)}
    args.n_test = 300
    with pytest.raises(ValueError, match="provenance"):
        worker.run(args)


@pytest.mark.parametrize("change", ["qid_order", "gold", "revision", "batch", "lost_jsonl",
                                    "lost_meta", "lost_timing", "wrong_timing", "negative_time",
                                    "missing_qid", "foreign_qid", "invalid_sample", "changed_text",
                                    "broken_line"])
def test_reject_conflicting_or_damaged_published_files(tmp_path, monkeypatch, engine, change):
    args = setup_pass(tmp_path, name="greedy")
    output = worker.run(args)
    meta_path, timing_path = (output.with_suffix(s) for s in (".meta.json", ".timing.json"))
    assert read(meta_path)["n_items"] == 200 and read(meta_path)["decoding"]["n"] == 1
    monkeypatch.setattr(worker, "load_cached", lambda *_: pytest.fail("must not regenerate"))
    source = args.data / "arc_dev.jsonl"
    if change in {"qid_order", "gold"}:
        rows = list(map(json.loads, source.read_text().splitlines()))
        if change == "qid_order":
            rows.reverse()
        else:
            rows[0]["gold"] = "D"
        write_rows(source, rows)
    elif change == "revision":
        args.revision = "a" * 40
        pins = tmp_path / "new_pins.json"
        pins.write_text(json.dumps({args.model: args.revision}))
        monkeypatch.setattr(worker, "PINS", pins)
    elif change == "batch":
        cfg = tmp_path / "config.yaml"
        cfg.write_text(worker.CONFIG.read_text().replace("batch_greedy: 256", "batch_greedy: 128"))
        monkeypatch.setattr(worker, "CONFIG", cfg)
    elif change.startswith("lost_"):
        {"lost_jsonl": output, "lost_meta": meta_path, "lost_timing": timing_path}[change].unlink()
    elif change == "wrong_timing":
        timing_path.write_text(json.dumps(dict(read(timing_path), pass_id="different")))
    elif change == "negative_time":
        timing = read(timing_path)
        timing["attempts"][0]["worker_seconds"] = -10
        timing_path.write_text(json.dumps(timing))
    elif change == "broken_line":
        with output.open("a") as f:
            f.write("{")
    else:
        rows = list(map(json.loads, output.read_text().splitlines()))
        if change == "missing_qid":
            rows.pop()
        elif change == "foreign_qid":
            rows[0]["qid"] = "not-a-question"
        elif change == "invalid_sample":
            rows[0]["sample"] = 1
        else:
            rows[0]["text"] += "edited"
        write_rows(output, rows)
    before = output.read_bytes() if output.exists() else None
    with pytest.raises(ValueError):
        worker.run(args)
    assert (output.read_bytes() if output.exists() else None) == before


@pytest.mark.parametrize("damage", ["missing", "foreign"])
def test_incomplete_work_requires_matching_provenance(tmp_path, engine, damage):
    args = setup_pass(tmp_path)
    engine.fail_at = 2
    with pytest.raises(InterruptedError):
        worker.run(args)
    output = path_for(args)
    meta = output.parent / f".{output.stem}.work" / "rows.meta.json"
    if damage == "missing":
        meta.unlink()
    else:
        meta.write_text(json.dumps(dict(read(meta), pass_id="other-pass")))
    with pytest.raises(ValueError, match="private checkpoint"):
        worker.run(args)
    assert not output.exists()


@pytest.mark.parametrize("bad", [{"sample": 0}, {"sample": 2}, {"sample": -1}, {"sample": True},
                                 {"qid": "unknown"}, {"text": None}, {"n_tokens": 1025},
                                 {"truncated": 1}])
def test_reject_bad_partial_groups_even_when_count_matches(tmp_path, bad):
    path = tmp_path / "rows.jsonl"
    row = dict(qid="q", sample=0, text="", truncated=False, n_tokens=0)
    write_rows(path, [row, {**row, "sample": 1, **bad}])
    with pytest.raises(ValueError, match="invalid or duplicate"):
        worker.validate_rows(path, [{"qid": "q"}], 2, partial=True)


def test_concurrent_worker_does_not_touch_artifacts(tmp_path, monkeypatch):
    args = setup_pass(tmp_path)
    output = path_for(args)
    monkeypatch.setattr(worker, "load_cached", lambda *_: pytest.fail("lock was ignored"))
    with worker.pass_lock(output.parent / f".{output.stem}.work"):
        with pytest.raises(RuntimeError, match="another worker"):
            worker.run(args)
    assert not list(output.parent.glob("*.json*"))


def test_cache_only_loader_and_cuda_requirement(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import huggingface_hub
    import torch
    from introspect import generate

    args = setup_pass(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        worker.load_cached(args.model, args.revision)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    snapshot = tmp_path / args.revision

    def local_lookup(*, repo_id, revision, local_files_only):
        assert (repo_id, revision, local_files_only) == (args.model, args.revision, True)
        assert worker.os.environ["HF_HUB_OFFLINE"] == worker.os.environ["TRANSFORMERS_OFFLINE"] == "1"
        if not snapshot.is_dir():
            raise FileNotFoundError("cold cache")
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", local_lookup)
    with pytest.raises(FileNotFoundError, match="cache on CPU"):
        worker.run(args)
    timing = read(path_for(args).with_suffix(".timing.json"))
    assert not timing["complete"] and timing["attempts"][0]["error"] == "FileNotFoundError"
    assert timing["attempts"][0]["generation_seconds"] == 0 and not path_for(args).exists()
    snapshot.mkdir()
    cfg = SimpleNamespace(to_dict=lambda: {}, temperature=.6, top_p=.9, top_k=50,
                          repetition_penalty=1.2)
    model = SimpleNamespace(dtype=torch.bfloat16, device=SimpleNamespace(type="cuda"),
                            generation_config=cfg)
    tokenizer = SimpleNamespace(pad_token=None, eos_token="EOS")

    def local_tokenizer(path):
        assert path == str(snapshot.resolve())
        return tokenizer

    def local_model(path, *, dtype):
        assert path == str(snapshot.resolve()) and dtype == torch.bfloat16
        return model

    def to(device):
        assert device == "cuda"
        return model

    model.to, model.eval = to, lambda: model
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", local_tokenizer)
    monkeypatch.setattr(generate.AutoModelForCausalLM, "from_pretrained", local_model)
    monkeypatch.setattr(generate, "environment", lambda: {})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "fake")
    assert worker.load_cached(args.model, args.revision)[1:3] == (tokenizer, model)
    assert tokenizer.padding_side == "left" and tokenizer.pad_token == tokenizer.eos_token
    assert {k: getattr(cfg, k) for k in worker.PLAIN} == worker.PLAIN
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path))
    with pytest.raises(ValueError, match="local cache did not resolve"):
        worker.load_cached(args.model, args.revision)
