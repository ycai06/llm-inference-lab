"""Compare matched warm-request exports. Exit 1 on a threshold breach, 2 on invalid input."""

import argparse
import json
import math
import statistics
from pathlib import Path


def index(run):
    cfg = run["config"]
    meta = run["metadata"]
    env = meta["environment"]
    if run["status"] != "completed" or cfg["mode"] != "request_warm":
        raise ValueError("Expected a completed warm request experiment")
    model = meta["model"]["sha256"]
    if not model or cfg["repetitions"] < 3:
        raise ValueError("A model fingerprint and at least three repetitions are required")
    signature = (
        model,
        env["os"],
        env["architecture"],
        env.get("soc"),
        cfg["warmups"],
        cfg["cache_prompt"],
        cfg["repetitions"],
        meta["sampling"],
    )
    cases = {}
    for case in run["cases"]:
        if case["status"] != "completed":
            raise ValueError("Incomplete case")
        config = dict(case["config"])
        config["fixture"] = Path(config["fixture"]).name
        rows = case["request_samples"]
        if sorted(r["trial_index"] for r in rows) != list(range(cfg["repetitions"])):
            raise ValueError("Incomplete or duplicate trials")
        key = json.dumps(config, sort_keys=True)
        if key in cases:
            raise ValueError("Duplicate configuration")
        metrics = {}
        for row in rows:
            if row["generated_tokens"] != config["generation_tokens"] or row["early_stop"]:
                raise ValueError("Unexpected output length")
            if row["request"] != rows[0]["request"]:
                raise ValueError("Requests differ within a case")
            for metric in ("ttft_ms", "request_latency_ms"):
                value = row[metric]
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Invalid latency")
                metrics.setdefault(metric, []).append(value)
        cases[key] = (rows[0]["request"], metrics)
    if not cases:
        raise ValueError("No cases")
    return signature, cases


def compare(before, after, threshold):
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and nonnegative")
    left, a = index(before)
    right, b = index(after)
    if left != right or a.keys() != b.keys():
        raise ValueError("Workloads, model, or platform differ")
    results = []
    for key in sorted(a):
        if a[key][0] != b[key][0]:
            raise ValueError("Request payloads differ")
        for metric, values in a[key][1].items():
            old = statistics.median(values)
            new = statistics.median(b[key][1][metric])
            change = 100 * (new - old) / old
            results.append(
                dict(
                    config=json.loads(key),
                    metric=metric,
                    before=old,
                    after=new,
                    change_pct=change,
                    flag=change > threshold,
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--threshold", type=float, default=10)
    args = parser.parse_args()
    try:
        runs = [json.loads(path.read_text()) for path in (args.before, args.after)]
        rows = compare(*runs, args.threshold)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(rows, indent=2))
    return int(any(row["flag"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
