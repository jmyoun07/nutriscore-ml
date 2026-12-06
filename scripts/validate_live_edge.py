#!/usr/bin/env python3
"""
Component-level check of the 2023 scorer against the operator's own computation, with the
edge cases counted (Reviewer 2, comment 3): beverages, water, non-nutritive sweeteners,
red-meat products and whether the red-meat protein cap actually binds, fats/oils/nuts/
seeds, cheese, and products for which proteins are not counted.

Two sets are drawn from the live Open Food Facts API (v2 search, nutriscore.2023 block):
  replication  the same eight queries as the original check (validate_live.py: the most
               scanned products overall and in seven categories, 50 per query). The
               original product list was not archived, so this repeats the sampling on
               the run date; the membership differs from the original 260 products.
  targeted     additional queries aimed at the edge cases (sweetened and unsweetened
               beverages, waters, juices, plant-based drinks, red-meat categories, fats,
               oils, nuts and seeds), 50 per query.
For each product the points of every component are recomputed from the operator's
component value with the local threshold tables, the red-meat cap and the count-of-
proteins rule are applied, and score and grade are compared with the operator's.

Run: PYTHONPATH=scripts python scripts/validate_live_edge.py
Writes data/api_validation_raw.json (every product as returned) and
data/api_validation_edge.json (summary).
"""
import json, time, datetime, urllib.request, urllib.parse
from collections import Counter
import nutriscore_2023 as ns

UA = {"User-Agent": "NutriScoreML-research/0.1 (academic validation)"}
FIELDS = "code,product_name,categories_tags,nutriscore,with_non_nutritive_sweeteners"
ORIGINAL = [None, "en:beverages", "en:cheeses", "en:vegetable-oils", "en:nuts",
            "en:breakfast-cereals", "en:yogurts", "en:hams"]
TARGETED = ["en:artificially-sweetened-beverages", "en:sodas", "en:waters", "en:fruit-juices",
            "en:plant-based-milk-alternatives", "en:beef", "en:pork", "en:sausages",
            "en:butters", "en:olive-oils", "en:margarines", "en:seeds", "en:peanut-butters"]


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def search(tag):
    params = {"fields": FIELDS, "page_size": "50", "sort_by": "unique_scans_n",
              "states_tags": "en:nutrition-facts-completed"}
    if tag:
        params["categories_tags_en"] = tag
    for attempt in range(4):
        try:
            return get("https://world.openfoodfacts.org/api/v2/search?" +
                       urllib.parse.urlencode(params)).get("products", [])
        except Exception as e:          # rate limit or timeout: wait and retry
            print(f"  [retry {attempt + 1}] {tag}: {e}", flush=True)
            time.sleep(20)
    return []


def pts(cid, value, bev):
    if cid == "non_nutritive_sweeteners":
        return 4 if (value or 0) > 0 else 0
    key = cid
    tbl = ns.TH.get(key + "_beverages") if bev and (key + "_beverages") in ns.TH else ns.TH[key]
    return ns._points(value, tbl, ge=(cid == "saturated_fat_ratio"))


def check(p):
    s = (p.get("nutriscore") or {}).get("2023") or {}
    if not s.get("nutriscore_computed"):
        return None
    d = s.get("data") or {}
    comps = d.get("components") or {}
    neg, pos = comps.get("negative") or [], comps.get("positive") or []
    if not neg:
        return None
    bev = bool(d.get("is_beverage"))
    comp_ok = True
    my_neg = 0
    sweet = False
    for c in neg:
        mp = pts(c["id"], c.get("value"), bev)
        comp_ok &= mp == c["points"]
        my_neg += mp
        if c["id"] == "non_nutritive_sweeteners" and c["points"] > 0:
            sweet = True
    pv = {c["id"]: c.get("value") for c in pos}
    po = {c["id"]: c["points"] for c in pos}
    fib = pts("fiber", pv.get("fiber"), bev)
    fvl = pts("fruits_vegetables_legumes", pv.get("fruits_vegetables_legumes"), bev)
    prot_uncapped = pts("proteins", pv.get("proteins"), bev)
    red = bool(d.get("is_red_meat_product"))
    prot = min(prot_uncapped, 2) if red else prot_uncapped
    for cid, mp in (("fiber", fib), ("fruits_vegetables_legumes", fvl), ("proteins", prot)):
        if cid in po:
            comp_ok &= mp == po[cid]
    if bev or d.get("is_cheese"):
        cp = True
    elif d.get("is_fat_oil_nuts_seeds"):
        cp = my_neg < 7
    else:
        cp = my_neg < 11
    score = my_neg - (fib + fvl + (prot if cp else 0))
    grade = ns.compute_grade_2023(score, is_beverage=bev, is_water=bool(d.get("is_water")),
                                  is_fat_oil_nuts_seeds=bool(d.get("is_fat_oil_nuts_seeds")))
    return dict(code=p["code"], beverage=bev, water=bool(d.get("is_water")), sweetener=sweet,
                red_meat=red, cap_binds=red and prot_uncapped > 2 and cp,
                fat_oil_nuts_seeds=bool(d.get("is_fat_oil_nuts_seeds")),
                cheese=bool(d.get("is_cheese")), proteins_not_counted=not cp,
                components_ok=bool(comp_ok), count_proteins_ok=bool(cp) == bool(d.get("count_proteins")),
                score_ok=score == s.get("score"), grade_ok=grade == s.get("grade"))


EDGE = ["beverage", "water", "sweetener", "red_meat", "cap_binds", "fat_oil_nuts_seeds",
        "cheese", "proteins_not_counted"]


def summarize(rows):
    n = len(rows)
    out = dict(n=n, all_ok=sum(r["components_ok"] and r["count_proteins_ok"] and r["score_ok"]
                                and r["grade_ok"] for r in rows),
               grade_ok=sum(r["grade_ok"] for r in rows), score_ok=sum(r["score_ok"] for r in rows),
               components_ok=sum(r["components_ok"] for r in rows),
               general_food=sum(not any(r[k] for k in ("beverage", "water", "red_meat",
                                                       "fat_oil_nuts_seeds", "cheese")) for r in rows))
    out["edge"] = {k: dict(n=sum(r[k] for r in rows),
                           all_ok=sum(r[k] and r["components_ok"] and r["count_proteins_ok"]
                                      and r["score_ok"] and r["grade_ok"] for r in rows))
                   for k in EDGE}
    return out


raw, OUT = {}, {"run_date": datetime.date.today().isoformat(), "sets": {}}
for name, queries in (("replication", ORIGINAL), ("targeted", TARGETED)):
    prods = {}
    for tag in queries:
        got = search(tag)
        print(f"{name} {tag}: {len(got)}", flush=True)
        for p in got:
            if p.get("code"):
                prods[p["code"]] = p
        time.sleep(7)            # the search endpoint allows about ten requests a minute
    raw[name] = prods
    rows = [r for r in (check(p) for p in prods.values()) if r]
    OUT["sets"][name] = summarize(rows)
    OUT["sets"][name]["fetched"] = len(prods)
    OUT["sets"][name]["mismatches"] = [r for r in rows if not (r["components_ok"] and r["score_ok"]
                                                               and r["grade_ok"] and r["count_proteins_ok"])]
    print(name, json.dumps({k: v for k, v in OUT["sets"][name].items() if k != "mismatches"}), flush=True)

allrows = {}
for name in raw:
    for p in raw[name].values():
        r = check(p)
        if r:
            allrows[r["code"]] = r
OUT["sets"]["combined"] = summarize(list(allrows.values()))
OUT["sets"]["combined"]["mismatches"] = [r for r in allrows.values() if not (
    r["components_ok"] and r["score_ok"] and r["grade_ok"] and r["count_proteins_ok"])]
print("combined", json.dumps({k: v for k, v in OUT["sets"]["combined"].items() if k != "mismatches"}))
json.dump(raw, open("data/api_validation_raw.json", "w", encoding="utf-8"))
json.dump(OUT, open("data/api_validation_edge.json", "w", encoding="utf-8"), indent=1)
print("[written] data/api_validation_raw.json, data/api_validation_edge.json")
