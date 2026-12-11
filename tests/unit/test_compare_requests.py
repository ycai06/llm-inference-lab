import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.compare_requests import compare


def load():
    return json.loads((Path(__file__).parents[2] / "reports/linux-cpu-1.json").read_text())


def test_threshold():
    a = load()
    b = deepcopy(a)
    for row in b["cases"][0]["request_samples"]:
        row["ttft_ms"] *= 1.5
    assert [x["flag"] for x in compare(a, b, 10)] == [True, False]
    assert not any(x["flag"] for x in compare(a, a, 0))


@pytest.mark.parametrize("fault", ["duplicate", "model", "nan", "prompt", "length"])
def test_unmatched(fault):
    a = load()
    b = deepcopy(a)
    rows = b["cases"][0]["request_samples"]
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "model":
        b["metadata"]["model"]["sha256"] = "different"
    elif fault == "nan":
        rows[0]["ttft_ms"] = float("nan")
    elif fault == "prompt":
        for row in rows:
            row["request"]["prompt"][0] += 1
    else:
        rows[0]["generated_tokens"] -= 1
    with pytest.raises(ValueError):
        compare(a, b, 10)
