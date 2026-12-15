"""Describe the existing ARC verification rollouts, without running training or sampling."""
from collections import Counter
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "runs/arc_formats_rl_v1_ginkgo"


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def summarize(arm, seed):
    folder = BASE / f"arcyn-{arm}-s{seed}"
    args = json.loads((folder / "args.json").read_text())
    data = lines(folder / "samples.jsonl")
    log = lines(folder / "train_log.jsonl")
    assert args["reward"] == arm and args["seed"] == seed
    assert len(data) == len(log) == args["steps"] == 32
    width, batch = args["group"], args["batch_q"]
    assert (width, batch) == (8, 16)
    windows = [Counter() for _ in range(4)]
    for step, (row, logged) in enumerate(zip(data, log), 1):
        assert row["step"] == logged["step"] == step
        assert all(len(row[x]) == batch * width for x in ("all_keys", "all_correct", "all_rewards"))
        count = Counter()
        for start in range(0, batch * width, width):
            select = slice(start, start + width)
            keys = row["all_keys"][select]
            correct = row["all_correct"][select]
            reward = row["all_rewards"][select]
            freq = Counter(key for key in keys if key is not None)
            assert set(freq) <= {"yes", "no"}
            # Counter breaks ties by first occurrence, as the trainer does.
            winner = freq.most_common(1)[0][0] if freq else None
            vote = [k is not None and k == winner for k in keys]
            assert reward == (vote if arm == "vote" else correct)
            count["groups"] += 1
            count["variable_reward"] += len(set(reward)) > 1
            count["vote_matches"] += sum(vote)
            if all(vote):
                assert len(set(correct)) == 1 and len(set(reward)) == 1
                count["unanimous_correct" if correct[0] else "unanimous_wrong"] += 1
            elif None not in keys:
                assert len(set(correct)) == 2
                if vote == correct:
                    count["split_aligned"] += 1
                else:
                    assert all(x != y for x, y in zip(vote, correct))
                    count["split_opposed"] += 1
            else:
                count["any_unreadable"] += 1
        assert count["variable_reward"] / batch == logged["signal_groups"]
        assert count["vote_matches"] / (batch * width) == logged["agree"]
        windows[(step - 1) // 8].update(count)
    return windows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    report = {}
    for arm in ("vote", "gold"):
        by_seed = [summarize(arm, seed) for seed in range(5)]
        pooled = [sum(window, Counter()) for window in zip(*by_seed)]
        report[arm] = {"pooled": pooled, "by_seed": by_seed}
        print(arm, pooled[0], pooled[-1])
    (HERE / "group_counts.json").write_text(json.dumps(report, indent=2) + "\n")
