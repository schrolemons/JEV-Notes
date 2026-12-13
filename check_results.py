"""Summarize recorded OpenJev runs without loading the model. Python 3.9+."""
import json
import math
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "docs" / "实跑-OpenJev-4B"


def read(name):
    return json.loads((RUNS / name).read_text(encoding="utf-8-sig"))


def check(name):
    record = read(name)
    runs = record["results"]
    print(f"\n{name}")
    print("path                    tokens   seconds   P(duplicate)    score")
    for key, result in runs.items():
        answers = result["answers"]
        route = answers["route"]["probabilities"]
        levels = answers["duplicate_evidence"]
        score = sum(int(k) * v for k, v in levels["probabilities"].items())
        if not math.isclose(score, levels["score"], abs_tol=1e-6):
            raise ValueError(f"{key}: score does not match the level probabilities")
        print(f"{key:24} {result['usage']['executed_input_tokens']:5} "
              f"{result['runtime']['seconds']:9.2f} "
              f"{route['duplicate_payment']:14.6f} {score:9.6f}")
    for path in ("expanded", "shared_prefix"):
        a, b = (runs[f"{path}_{order}"]["answers"]["route"]["probabilities"]
                for order in ("original", "reordered"))
        if a.keys() != b.keys():
            raise ValueError("Candidates changed between the two orders")
        diff = max(abs(a[k] - b[k]) for k in a)
        expected = record["max_abs_probability_difference_by_question"]["order_" + path]["route"]
        if not math.isclose(diff, expected, abs_tol=1e-12):
            raise ValueError(f"{path}: unexpected probability difference")
        print(f"{path} max route difference after reordering: {diff:.3g}")
    base, shared = (runs[k + "_original"]["usage"]["executed_input_tokens"]
                    for k in ("expanded", "shared_prefix"))
    print(f"Executed token reduction: {1 - shared / base:.1%}")


if __name__ == "__main__":
    for filename in ("comparison.json", "comparison-1212-recheck.json"):
        check(filename)
