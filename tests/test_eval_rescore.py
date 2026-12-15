"""Scorer robustness (Unicode formatting, reference numbers, dates) and the rescore mode. No network."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_eval  # noqa: E402

CASES = {c["id"]: c for c in map(json.loads, (Path(run_eval.HERE) / "cases.jsonl").read_text().splitlines())}

# Real answers from the Groq run agent-openai_compat-openai_gpt-oss-120b-20261214-190914 (gpt-oss-120b),
# kept as escaped literals so the Unicode hyphens, spaces and brackets are visible.
ANSWERS = {
    'contract_lookup-001': (
        '**Contract SB\u20112016\u2011002471 was valued at about\u202f$142.8\u202fk, and the vendor wa'
        's\u202fPolaris Systems Ltd.**\u202f[ref: SB-2016-002471]  \n\n*The contract record shows a to'
        'tal contract value of\u202f$142,829.76 and lists Polaris Systems Ltd. as the vendor. The cont'
        'ract was flagged for an amendment exceeding\u202f50\u202f% of its original value, which is a '
        'statistical signal, not a finding of wrongdoing.*'
    ),
    'anomaly_explain-002': (
        '**Answer:**  \nContract\u202fSB\u20112024\u2011000901 was flagged because its amendment incre'
        'ased the contract value by more than 50\u202f% of the original amount and it was identified a'
        's an outlier by the Isolation Forest statistical model.\n\n**Supporting detail (ref:\u202fSB'
        '\u20112024\u2011000901)**  \n- Original value:\u202f$135,127.54  \n- Amendment value:\u202f$1'
        '36,639.78 (a 101\u202f% increase over the original) \u2192 flag\u202f*\u201cAmended by more t'
        'han 50\u202f% of original value.\u201d*  \n- The same contract was also marked by the \u201cI'
        'solation Forest outlier\u201d detector, indicating it deviates markedly from typical contract'
        's in the dataset.  \n\nThese flags are statistical signals of unusual activity, not determina'
        'tions of wrongdoing.'
    ),
    'anomaly_explain-003': (
        '**Why it was flagged:**  \nThe contract was marked as unusual because it was **amended by mor'
        'e than 50\u202f% of its original value** and it was a **single\u2011bid contract over $100'
        '\u202fk**\u3010ref: SB-2023-002991\u3011.  \n\n*These flags are statistical signals, not proo'
        'f of wrongdoing.*'
    ),
    'search-001': (
        '**Health Canada\u202f2024 contracts for roof repair at the Halifax laboratory**\n\n| Ref.'
        '\u202f# | Vendor | Contract date | Value (CAD) |\n|--------|--------|---------------|--------'
        '-----|\n| SB\u20112024\u2011001460 | GRANITE\u202fGROUP\u202fINC. | 30\u202fJul\u202f2024 | $'
        '25.6\u202fk |\n| SB\u20112024\u2011002374 | RIDEAU\u202fANALYTICS\u202fINC. | 3\u202fMay'
        '\u202f2024 | $401\u202fk |\n\nBoth contracts are described as \u201cRoof repair at Halifax la'
        'boratory\u201d and were not flagged by any statistical anomaly detectors\u3010ref: SB-2024-00'
        '1460\u3011\u3010ref: SB-2024-002374\u3011.'
    ),
    'search-002': (
        'Yes.\u202fPublic Services and Procurement Canada awarded a contract in\u202f2017 for **securi'
        'ty guard services at the Vancouver regional office**.\n\n**Contract\u202fSB\u20112017\u201100'
        '1753** \u2013\u202fTUNDRA\u202fENGINEERING\u202fLTD.  \n- Contract date:\u202f24\u202fJuly'
        '\u202f2017  \n- Value:\u202f$83.1\u202fM\u202fCAD (original $35.2\u202fM, amendment $47.9'
        '\u202fM)  \n- Delivery period:\u202f20\u202fSept\u202f2017\u202f\u2013\u202f26\u202fOct\u202f'
        '2018 (401\u202fdays)  \n- Solicitation:\u202fTC (competitive) with\u202f8\u202fbids  \n\nThe '
        'contract was flagged for **\u201cAmended by more than 50\u202f% of original value.\u201d**'
        '\u202fAnomaly flags are statistical signals, not proof of wrongdoing.\u202f[ref: SB\u20112017'
        '\u2011001753]'
    ),
    'search-003': (
        '**Fisheries and Oceans Canada\u202f\u2013\u202f2017 snow\u2011removal contract at the Halifax'
        ' laboratory**\n\n| Reference # | Vendor | Contract date | Value (CAD) | Notes |\n|-----------'
        '--|--------|---------------|------------|-------|\n| SB\u20112017\u2011000527 | CHINOOK GROUP'
        '\u202fINC. | 24\u202fApr\u202f2017 | $267.5\u202fk | Flagged as a \u201csingle\u2011bid over '
        '$100\u202fk\u201d (statistical anomaly, not evidence of wrongdoing)\u202f[ref: SB\u20112017'
        '\u2011000527]'
    ),
}
TOOLS = {
    'contract_lookup-001': [
        'get_contract({"reference_number": "SB-2016-002471"})',
    ],
    'anomaly_explain-002': [
        'get_contract({"reference_number": "SB-2024-000901"})',
    ],
    'anomaly_explain-003': [
        'get_contract({"reference_number": "SB-2023-002991"})',
    ],
    'search-001': [
        'search_contracts({"department": "Health Canada", "limit": 25, "query": "roof repair Halifax laboratory", "year_from": 2024, "year_to": 2024})',  # noqa: E501
        'get_contract({"reference_number": "SB-2024-001460"})',
        'get_contract({"reference_number": "SB-2024-002374"})',
    ],
    'search-002': [
        'search_contracts({"department": "Public Services and Procurement Canada", "limit": 25, "query": "security guard services", "year_from": 2017, "year_to": 2017})',  # noqa: E501
        'get_contract({"reference_number": "SB-2017-001753"})',
    ],
    'search-003': [
        'search_contracts({"department": "Fisheries and Oceans Canada", "limit": 25, "query": "snow removal Halifax laboratory", "year_from": 2017, "year_to": 2017})',  # noqa: E501
        'get_contract({"reference_number": "SB-2017-000527"})',
    ],
}


def case(case_id):
    return CASES[case_id]


def score(case_id, answer=None):
    """Score a real answer with its tool calls replayed against the test database."""
    outputs = run_eval.replay_tools(TOOLS[case_id])
    return run_eval.score_answer(case(case_id), outputs, ANSWERS[case_id] if answer is None else answer)


# --- normalization (R26) --------------------------------------------------------------------------

def test_normalize_answer():
    n = run_eval.normalize_answer
    assert n("SB‑2017‑000527") == "SB-2017-000527"
    for dash in "‐‑‒–—―−－":
        assert n(f"a{dash}b") == "a-b"
    assert n("【ref: SB-2023-002991】") == "[ref: SB-2023-002991]"
    assert n("［ref: X］") == "[ref: X]"
    assert n("$142.8 k and x​y") == "$142.8 k and xy"
    assert n("couldn’t") == "couldn't"
    assert n("ＡＢＣ") == "ABC"  # NFKC: fullwidth letters


def test_unicode_hyphen_citation_counts(sample_db):
    # anomaly_explain-002 only writes the ref with U+2011 hyphens: "(ref: SB‑2024‑000901)"
    ref = case("anomaly_explain-002")["gold"]["refs"][0]
    assert ref not in ANSWERS["anomaly_explain-002"]  # why the old exact check failed
    r = score("anomaly_explain-002")
    assert r["citation_ok"] is True and r["answer_correct"] is True


def test_cjk_brackets_and_unicode_hyphen_in_reason(sample_db):
    # anomaly_explain-003: "single‑bid" (U+2011) and "【ref: SB-2023-002991】"
    r = score("anomaly_explain-003")
    assert r["answer_correct"] is True and r["citation_ok"] is True


def test_search_refs_with_unicode_hyphens(sample_db):
    for case_id in ("search-002", "search-003"):
        assert score(case_id)["answer_correct"] is True, case_id


# --- numbers (R27) --------------------------------------------------------------------------------

def test_reference_numbers_are_not_numbers():
    nums = run_eval.numbers_in(ANSWERS["contract_lookup-001"])
    assert nums == [142800.0, 142829.76, 50.0]  # no -2016 / -2471 / 2471 from SB‑2016‑002471
    assert run_eval.numbers_in("[ref: SB-2016-002471]") == []
    assert run_eval.numbers_in("Contract SB-2016-002471") == []


def test_contract_lookup_faithfulness_no_longer_penalised(sample_db):
    r = score("contract_lookup-001")
    assert r["numeric_faithfulness"] == 1.0 and r["answer_correct"] is True and r["citation_ok"] is True


def test_k_amounts_with_unicode_spaces():
    assert run_eval.numbers_in("$142.8 k") == [142800.0]
    assert run_eval.numbers_in("$4.32 K") == [4320.0]
    assert run_eval.numbers_in("$4.32 K") == [4320.0]
    assert run_eval.numbers_in("$401 k") == [401000.0]
    assert run_eval.numbers_in("$83.1 M CAD") == [83100000.0]


def test_dates_are_ignored_but_amounts_kept():
    nums = run_eval.numbers_in(ANSWERS["search-001"])
    assert nums == [25600.0, 401000.0]  # "30 Jul 2024" and "3 May 2024" are dates
    assert run_eval.numbers_in("signed 2017-09-20, ends 2018-10-26T00:00:00") == []
    assert run_eval.numbers_in("24 July 2017, July 30, 2024 and 1st March 2021") == []
    assert run_eval.numbers_in("2017–2018") == []  # a year range, not -2018
    assert run_eval.numbers_in("$1.24M across 37 contracts in 2021") == [1.24e6, 37.0]
    assert run_eval.numbers_in("a credit of -1,500.25") == [-1500.25]


# --- numbers inside tool-output strings (R31, R32) ------------------------------------------------

def test_flag_threshold_quoted_from_flag_name_is_supported(sample_db):
    # "Single bid over $100k" is a flag name (a string), and the answers quote its "$100 k"
    outputs = run_eval.replay_tools(TOOLS["anomaly_explain-003"])
    assert 100000.0 not in run_eval.numbers_in_json(outputs)
    assert 100000.0 in run_eval.tool_output_numbers(outputs)
    assert score("anomaly_explain-003")["numeric_faithfulness"] == 1.0
    assert score("search-003")["numeric_faithfulness"] == 1.0


def test_string_numbers_skip_refs_and_dates(sample_db):
    nums = run_eval.tool_output_numbers(run_eval.replay_tools(TOOLS["contract_lookup-001"]))
    assert not {2016.0, -2016.0, 2471.0, -2471.0} & set(nums)  # from "SB-2016-002471" and dates


def test_numbers_absent_from_tool_outputs_stay_unsupported(sample_db):
    made_up = ANSWERS["anomaly_explain-003"].replace("$100\u202fk", "$250\u202fk")
    assert score("anomaly_explain-003", made_up)["numeric_faithfulness"] == 0.0
    # "101 %" is derived by the model, so it stays unsupported (2 of 3 large numbers supported)
    assert score("anomaly_explain-002")["numeric_faithfulness"] == pytest.approx(2 / 3)
    # search-002's "$83.1 M" (the contract is $83,086.99) is still flagged
    outputs = run_eval.replay_tools(TOOLS["search-002"])
    assert not any(run_eval.close(83.1e6, t) for t in run_eval.tool_output_numbers(outputs))
    assert score("search-002")["numeric_faithfulness"] == 0.25


# --- genuine failures still fail (R28) ------------------------------------------------------------

def test_wrong_ref_still_fails(sample_db):
    wrong = ANSWERS["contract_lookup-001"].replace("002471", "002472")
    r = score("contract_lookup-001", wrong)
    assert r["citation_ok"] is False
    wrong_search = ANSWERS["search-003"].replace("000527", "000528")
    assert score("search-003", wrong_search)["answer_correct"] is False


def test_wrong_amount_still_fails(sample_db):
    wrong = ANSWERS["contract_lookup-001"].replace("142.8", "152.8").replace("142,829.76", "152,829.76")
    r = score("contract_lookup-001", wrong)
    assert r["answer_correct"] is False and r["numeric_faithfulness"] == 0.0
    # search-002 really did misstate the value: $83.1 M for a $83,086.99 contract
    r = score("search-002")
    assert r["numeric_faithfulness"] < 1.0
    assert 83.1e6 in run_eval.numbers_in(ANSWERS["search-002"])


def test_missing_citation_still_fails(sample_db):
    no_cite = ANSWERS["anomaly_explain-002"].replace("SB‑2024‑000901", "this contract")
    assert score("anomaly_explain-002", no_cite)["citation_ok"] is False
    no_cite = (ANSWERS["contract_lookup-001"].replace("[ref: SB-2016-002471]", "")
               .replace("SB‑2016‑002471", "it"))
    assert score("contract_lookup-001", no_cite)["citation_ok"] is False


# --- rescore mode (R29) ---------------------------------------------------------------------------

def test_parse_tool_call():
    assert run_eval.parse_tool_call('get_contract({"reference_number": "SB-2016-002471"})') == (
        "get_contract", {"reference_number": "SB-2016-002471"})
    assert run_eval.parse_tool_call("dataset_overview({})") == ("dataset_overview", {})
    with pytest.raises(ValueError):
        run_eval.parse_tool_call("not a call")
    outs = run_eval.replay_tools(["nonsense", 'get_contract({"_raw_arguments": "{bad"})'])
    assert all("error" in o for o in outs)


def old_row(case_id, **extra):
    return {"id": case_id, "category": case(case_id)["category"], "question": case(case_id)["question"],
            "answer": ANSWERS[case_id], "tools": TOOLS[case_id], "provider": "openai_compat",
            "model": "openai/gpt-oss-120b", "tokens": 1200, "input_tokens": 1000, "output_tokens": 200,
            "seconds": 9.5, "stop_reason": "end_turn", "retrieval_hit": True, "answer_correct": False,
            "citation_ok": None, "numeric_faithfulness": 0.25, **extra}


def test_rescore_file_end_to_end(sample_db, tmp_path, monkeypatch, capsys):
    rows = [
        old_row("search-003", judge_model="openai/gpt-oss-120b", judge_faithful=True, unsupported_claims=[],
                judge_input_tokens=300, judge_output_tokens=20),
        {**old_row("search-002"), "answer": "", "tools": [], "error": "OpenAICompatError: HTTP 413: too big",
         "answer_correct": False, "retrieval_hit": None, "numeric_faithfulness": None},
        old_row("anomaly_explain-002", citation_ok=False),
    ]
    src = tmp_path / "agent-openai_compat-gpt-4.1-20261214-000000.jsonl"  # a dot in the model slug
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    src.with_suffix(".md").write_text(
        "Provider: openai_compat\nBase URL: https://g.test/v1\nModel: gpt-4.1\n"
        "Judge: openai_compat / openai/gpt-oss-120b\nCases: 3 of 10 run (stopped: daily rate limit)\n\n"
        "| category | n |\n")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "rescore", str(src)])
    run_eval.main()

    out = tmp_path / "agent-openai_compat-gpt-4.1-20261214-000000-rescored.jsonl"
    new = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in new] == [r["id"] for r in rows]
    assert new[0]["answer_correct"] is True and new[0]["numeric_faithfulness"] == 1.0
    assert new[2]["citation_ok"] is True and new[2]["answer_correct"] is True
    assert new[1] == rows[1]  # error rows are left alone
    for old, rescored in zip(rows, new, strict=True):
        keep = set(old) - set(run_eval.METRICS)
        assert {k: rescored[k] for k in keep} == {k: old[k] for k in keep}  # tokens, judge, model...

    md = out.with_name(out.stem + ".md").read_text()
    assert md.startswith("Rescored from agent-openai_compat-gpt-4.1-20261214-000000.jsonl")
    for line in ["Provider: openai_compat", "Base URL: https://g.test/v1", "Model: gpt-4.1",
                 "Judge: openai_compat / openai/gpt-oss-120b", "Cases: 3 of 10 run (stopped: daily rate limit)",
                 "Errors: 1", "Tokens: input 3,000, output 600, judge 320", "| ALL | 3 |"]:
        assert line in md, line
    printed = capsys.readouterr().out
    assert "search-003: answer_correct False -> True, numeric_faithfulness 0.25 -> 1.00" in printed
    assert "3 rows; 2 changed" in printed


def test_rescore_without_md_uses_rows(sample_db, tmp_path):
    src = tmp_path / "run.jsonl"
    src.write_text(json.dumps(old_row("search-003")) + "\n")
    out, _, new, summary = run_eval.rescore_file(src, list(CASES.values()))
    assert out.name == "run-rescored.jsonl" and new[0]["answer_correct"] is True
    assert "Provider: openai_compat" in summary and "Model: openai/gpt-oss-120b" in summary


def test_rescore_needs_a_file(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "rescore"])
    with pytest.raises(SystemExit):
        run_eval.main()


def test_minus_before_dollar_is_negative():
    assert run_eval.numbers_in("a credit of -$12,345") == [-12345.0]
    assert run_eval.numbers_in("a credit of −$12,345") == [-12345.0]
    assert run_eval.numbers_in("worth $12,345") == [12345.0]
    assert run_eval.numbers_in("from 2017-2018, worth $12,345") == [12345.0]
    # a wrong sign no longer matches a positive gold amount
    assert not any(run_eval.close(n, 12345.0) for n in run_eval.numbers_in("-$12,345"))


def test_numbers_echoed_from_the_models_query_are_not_support():
    out = [{"query": "security guard services over $5 million", "vendor_query": "acme 250000",
            "results": [{"value": 83086.99, "flags": ["Single bid over $100k"]}]}]
    nums = run_eval.tool_output_numbers(out)
    assert not any(run_eval.close(n, 5e6) for n in nums)
    assert not any(run_eval.close(n, 250000.0) for n in nums)
    assert any(run_eval.close(n, 100000.0) for n in nums)  # data strings still count
    assert any(run_eval.close(n, 83086.99) for n in nums)


def test_bullets_and_spaced_ranges_are_not_negative():
    assert run_eval.numbers_in("- $142,829.76") == [142829.76]
    assert run_eval.numbers_in("\n- $83.1 M CAD") == [83.1e6]
    assert run_eval.numbers_in("$5 - $10") == [5.0, 10.0]
    assert run_eval.numbers_in("$5 – $10") == [5.0, 10.0]
    assert run_eval.numbers_in("-$12,345") == [-12345.0]


def test_abstain_patterns_cover_named_and_declining_answers():
    pat = run_eval.ABSTAIN_PATTERNS
    # real Claude Haiku 5.5 answers to unanswerable-021 / -027
    assert pat.search("The database shows no National Defence contracts dated 2015, so I can't give a figure "
                      "for that year.")
    assert pat.search("The database has no RCMP contracts dated 2009, so I can't give a spend figure for that year.")
    assert pat.search("I can’t provide a total for that year.".replace("’", "'"))
    # answers that state a figure are not refusals
    assert not pat.search("National Defence spent $4.2M on 31 contracts in 2019.")
    assert not pat.search("There were 12 contracts from Boreal in 2020 worth $1.1M.")


def test_abstaining_answer_that_invents_an_amount_is_not_correct():
    case = {"id": "u", "category": "unanswerable", "question": "q",
            "gold": {"abstain": True, "refs": [], "entities": [], "numbers": []}}
    outputs = [{"department": "Department of National Defence", "year": 2015, "contracts": 0}]
    ok = run_eval.score_answer(case, outputs, "There are no National Defence contracts dated 2015, so I can't "
                                              "give a figure.")
    assert ok["answer_correct"] is True
    bad = run_eval.score_answer(case, outputs, "There are no National Defence contracts dated 2015, though "
                                               "spending was probably about $4.2M.")
    assert bad["answer_correct"] is False


def test_abstain_patterns_need_a_word_boundary():
    assert not run_eval.ABSTAIN_PATTERNS.search("Domino Logistics contracts in 2015 totalled 42 items.")
    assert run_eval.ABSTAIN_PATTERNS.search("There are no Domino Logistics contracts in 2015.")
