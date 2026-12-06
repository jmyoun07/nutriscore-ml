#!/usr/bin/env python3
"""
Empirical nutrient-missingness patterns in the development database
(Reviewer 1, comment 4).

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

Run: PYTHONPATH=scripts python scripts/missingness_profile.py <food.parquet> [out.json]
"""
import sys, json
import duckdb

sys.stdout.reconfigure(encoding="utf-8")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "data/missingness_profile.json"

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
       CAST({ING} AS INTEGER) AS has_ing
FROM read_parquet('{PARQUET}')
WHERE NOT coalesce(obsolete,false)
""")

out = {"nutrients": KEYS, "populations": {}}
for label, where in [("deployment", "has_ing = 1"), ("all", "1=1")]:
    n = con.execute(f"SELECT count(*) FROM flags WHERE {where}").fetchone()[0]
    print(f"\n=== population: {label} (n={n:,}) ===")
    print("  marginal presence of each nutrient")
    marg = {}
    for i, k in enumerate(KEYS):
        c = con.execute(f"SELECT sum(p{i}) FROM flags WHERE {where}").fetchone()[0] or 0
        marg[k] = 100 * c / max(n, 1)
        print(f"    {k:16} {c:>10,} ({marg[k]:5.1f}%)")

    print("  number of the six nutrients missing")
    miss_cnt = {}
    rows = con.execute(f"""
        SELECT (6 - (p0+p1+p2+p3+p4+p5)) AS k, count(*) c
        FROM flags WHERE {where} GROUP BY 1 ORDER BY 1""").fetchall()
    for k, c in rows:
        miss_cnt[int(k)] = dict(n=int(c), pct=100 * c / max(n, 1))
        print(f"    {k} missing       {c:>10,} ({100*c/max(n,1):5.1f}%)")

    print("  joint patterns (1 = present), most frequent first")
    pat = con.execute(f"""
        SELECT p0,p1,p2,p3,p4,p5, count(*) c
        FROM flags WHERE {where} GROUP BY 1,2,3,4,5,6 ORDER BY c DESC""").fetchall()
    patterns = []
    for r in pat:
        bits = [int(v) for v in r[:6]]
        c = int(r[6])
        patterns.append(dict(present=bits, n=c, pct=100 * c / max(n, 1),
                             missing=[KEYS[i] for i, b in enumerate(bits) if not b]))
    for p in patterns[:12]:
        tag = "complete" if not p["missing"] else ", ".join(p["missing"])
        print(f"    {''.join(str(b) for b in p['present'])}  {p['n']:>10,} "
              f"({p['pct']:5.1f}%)  missing: {tag}")
    out["populations"][label] = dict(n=int(n), marginal_present_pct=marg,
                                     missing_count=miss_cnt, patterns=patterns)

with open(OUTJSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"\n[written] {OUTJSON}")
