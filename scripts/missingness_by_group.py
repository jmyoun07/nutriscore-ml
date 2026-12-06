#!/usr/bin/env python3
"""
Empirical nutrient-missingness patterns in the development database, by food group
(Reviewer 2, comment 16). Same presence rules and deployment population as missingness_profile.py
(Reviewer 1, comment 4), with the joint pattern distribution tabulated within each first-level OFF
food group, so that missingness_validation.py can draw a product's pattern from its own food group
(missing at random given the food group) as well as from the pooled distribution.

The reported analysis withholds only the FVL value and requires the six
Nutri-Score nutrients to be present, so it does not establish performance when
nutrients are also missing. To evaluate that case against realistic rather than
invented missingness, this script measures the joint missingness pattern of the
six nutrients in the pinned snapshot.

Two populations are reported:
  deployment population : non-obsolete products carrying an ingredient
                          statement, which is the population a label-only model
                          would be applied to;
  all products          : all non-obsolete products, for reference.

The joint pattern distribution written here is consumed by
missingness_validation.py, which applies it to the held-out test set.

Run: PYTHONPATH=scripts python scripts/missingness_by_group.py <food.parquet> [out.json]
"""
import sys, json
import duckdb

sys.stdout.reconfigure(encoding="utf-8")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "data/missingness_by_group.json"

con = duckdb.connect()
con.execute("PRAGMA threads=4")
con.execute("PRAGMA memory_limit='6GB'")
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass


def nut(name):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{name}'), "
            f"x -> x['100g']),1)")


# the six Nutri-Score nutrients, with the alternates the pipeline accepts
PRESENT = {
    "energy": f"({nut('energy-kj')} IS NOT NULL OR {nut('energy-kcal')} IS NOT NULL "
              f"OR {nut('energy')} IS NOT NULL)",
    "saturated fat": f"({nut('saturated-fat')} IS NOT NULL)",
    "sugars": f"({nut('sugars')} IS NOT NULL)",
    "salt": f"({nut('salt')} IS NOT NULL OR {nut('sodium')} IS NOT NULL)",
    "fiber": f"({nut('fiber')} IS NOT NULL)",
    "protein": f"({nut('proteins')} IS NOT NULL)",
}
KEYS = list(PRESENT)
flagcols = ", ".join(f"CAST({v} AS INTEGER) AS p{i}" for i, v in enumerate(PRESENT.values()))

# ingredients_text is a LIST of per-language structs in the OFF parquet; use the
# same flattening and presence test as extract_declared.py so that the
# deployment population matches the development-set eligibility definition.
ING = ("length(coalesce(list_aggregate(list_transform(coalesce(ingredients_text, []), "
       "x -> coalesce(x.text,'')), 'string_agg', ' '),'')) > 3")

print("building presence flags over the snapshot...", flush=True)
con.execute(f"""
CREATE OR REPLACE TABLE flags AS
SELECT {flagcols},
       coalesce(list_extract(food_groups_tags, 1), '') AS fg
FROM read_parquet('{PARQUET}')
WHERE NOT coalesce(obsolete,false) AND {ING}
""")
n = con.execute("SELECT count(*) FROM flags").fetchone()[0]
print(f"deployment population n={n:,}", flush=True)
rows = con.execute("""
    SELECT fg, p0,p1,p2,p3,p4,p5, count(*) c FROM flags GROUP BY ALL ORDER BY fg, c DESC""").fetchall()
groups = {}
for r in rows:
    fg, bits, c = r[0], [int(v) for v in r[1:7]], int(r[7])
    g = groups.setdefault(fg, {"n": 0, "patterns": []})
    g["n"] += c
    g["patterns"].append(dict(present=bits, n=c, missing=[KEYS[i] for i, b in enumerate(bits) if not b]))
for fg, g in sorted(groups.items(), key=lambda kv: -kv[1]["n"]):
    comp = sum(p["n"] for p in g["patterns"] if not p["missing"])
    print(f"  {fg or '(none)':45} n={g['n']:>9,}  complete {100 * comp / g['n']:5.1f}%")
json.dump({"nutrients": KEYS, "n": int(n), "groups": groups}, open(OUTJSON, "w", encoding="utf-8"), indent=1)
print(f"[written] {OUTJSON}")
