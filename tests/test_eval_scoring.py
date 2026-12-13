import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_eval  # noqa: E402


def test_number_parsing():
    assert run_eval.numbers_in("$1.24M across 37 contracts in 2021") == [1.24e6, 37.0]
    assert run_eval.numbers_in("$365,278.72") == [365278.72]
    assert run_eval.close(1.24e6, 1_238_000)


def test_abstain_detection():
    assert run_eval.ABSTAIN_PATTERNS.search("I couldn't find a vendor by that name in the dataset.")
    assert not run_eval.ABSTAIN_PATTERNS.search("Boreal received $4.2M across 12 contracts.")


def test_committed_cases_shape():
    cases = [json.loads(x) for x in (Path(run_eval.HERE) / "cases.jsonl").read_text().splitlines()]
    assert len(cases) == 200
    assert len({c["id"] for c in cases}) == 200


def test_tool_level_eval_passes_on_sample():
    cases = [json.loads(x) for x in (Path(run_eval.HERE) / "cases.jsonl").read_text().splitlines()]
    results = [run_eval.run_tool_case(c) for c in cases]
    assert all(r["pass"] for r in results), [r["id"] for r in results if not r["pass"]]
