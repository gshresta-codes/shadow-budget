from shadow_budget import tools


def test_overview_counts():
    o = tools.dataset_overview()
    assert o["contracts"] == 3000
    assert o["flag_counts"]["any_flag"] > 0
    assert "not findings of wrongdoing" in o["note"]


def test_get_contract_found_and_missing():
    ref = tools.list_anomalies(limit=1)["results"][0]["reference_number"]
    c = tools.get_contract(ref)
    assert c["found"] and c["contract"]["flagged"] and c["contract"]["flags"]
    assert tools.get_contract("NOPE-0000")["found"] is False


def test_vendor_matching_is_forgiving():
    exact = tools.vendor_profile("MUSKOKA TECHNOLOGIES LTD.")
    assert exact["found"]
    assert tools.vendor_profile("muskoka tech")["matched_vendor"] == exact["matched_vendor"]
    assert tools.vendor_profile("Muskoka Technolgies Ltd")["matched_vendor"] == exact["matched_vendor"]
    assert tools.vendor_profile("Zephyr Quantum Holdings")["found"] is False


def test_vendor_totals_match_contract_rows():
    p = tools.vendor_profile("Boreal Analytics")["profile"]
    rows = tools._rows("SELECT count(*) AS n, round(sum(contract_value), 2) AS s FROM stg_contracts "
                       "WHERE vendor_name_clean = ?", [p["vendor"]])[0]
    assert p["total_contracts"] == rows["n"]
    assert abs(p["total_spend"] - rows["s"]) < 0.01


def test_department_year_and_missing_year():
    d = tools.department_spend("Health Canada", 2020)
    assert d["found"] and d["by_year"] and all(r["year"] == 2020 for r in d["by_year"])
    empty = tools.department_spend("Health Canada", 1999)
    assert empty["by_year"] == [] and "no contracts" in empty["note"]


def test_search_filters_apply():
    r = tools.search_contracts("cloud hosting", department="Health", year_from=2020, limit=5)["results"]
    assert r, "expected matches"
    assert all("Health" in x["department"] and x["contract_date"] >= "2020" for x in r)
    assert all("cloud" in x["description"].lower() for x in r[:3])


def test_list_anomalies_rejects_unknown_flag():
    assert "error" in tools.list_anomalies("bogus")
    r = tools.list_anomalies("single_bid", limit=3)
    assert all("Single bid" in x["flag_reasons"] for x in r["results"])


def test_filters_apply_before_ranking():
    # Regression: filters used to be applied to the top 2000 global hits, so a
    # narrow filter (vendor + year) could return nothing at 1.27M rows.
    target = tools._rows("SELECT reference_number, description_en, vendor_name_clean, year(contract_date) AS y "
                         "FROM stg_contracts ORDER BY contract_value LIMIT 1")[0]
    r = tools.search_contracts(target["description_en"], vendor=target["vendor_name_clean"],
                               year_from=target["y"], year_to=target["y"], limit=25)["results"]
    assert target["reference_number"] in [x["reference_number"] for x in r]
    assert all(x["vendor"] == target["vendor_name_clean"] for x in r)
