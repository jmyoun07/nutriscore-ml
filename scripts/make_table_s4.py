#!/usr/bin/env python3
"""
Supplementary Table S4 (revision, Reviewer 1 comment 2): the database fields and
provenance tags used to identify and extract the declared FVL value, with the counts
observed in the pinned snapshot and in the modeling sample.

Run from the Nutrients folder: python "raw data/scripts/make_table_s4.py"
Writes Supplementary_Table_S4.docx
"""
import collections, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "raw data", "data")
ext = pd.read_parquet(os.path.join(DATA, "fvl_field_extract_all.parquet"))
df = pd.read_parquet(os.path.join(DATA, "declared_dataset.parquet"))
ms = df[df.fvl_declared.between(0, 100)]
SRC = json.load(open(os.path.join(DATA, "fvl_source_audit.json"), encoding="utf-8"))
tags = collections.Counter(t for v in ext.fv_tags if v is not None for t in v)
nutr = collections.Counter(x["name"] for v in ext.fv_nutr if v is not None for x in v)
own = collections.Counter(x["f"] for v in ext.fv_owner if v is not None for x in v)
N_EXT, N_MS = len(ext), len(ms)
c = lambda k: f"{int(k):,}"
n_leg = int(ms.fvl_tag_legumes_entered.sum())
n_est = int(ms.fvl_tag_legumes_estimate.sum())
n_org = int(ms.owner.fillna("").str.startswith("org-").sum())
sc = SRC["source_counts"]

ROWS = [
 ("Field or tag", "Where stored", "Meaning", "Use in this study",
  f"Products carrying it, n (declared-tag extract, N={c(N_EXT)})"),
 ("en:nutrition-fruits-vegetables-nuts", "misc_tags",
  "Set by the operator's 2021 Nutri-Score computation when it scored the value entered under "
  "fruits-vegetables-nuts", "Eligibility: marks an entered value", c(tags["en:nutrition-fruits-vegetables-nuts"])),
 ("en:nutrition-fruits-vegetables-legumes", "misc_tags",
  "Set by the operator's 2023 computation when it scored the value entered under "
  "fruits-vegetables-legumes", "Eligibility, and selects the legumes field as the value",
  c(tags["en:nutrition-fruits-vegetables-legumes"])),
 ("en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients", "misc_tags",
  "Set by the 2023 computation when no legumes value was entered and it scored its own estimate "
  "from the ingredient list", "Identifies the text-estimated provenance; never a target",
  c(tags["en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients"])),
 ("en:nutrition-fruits-vegetables-nuts-estimate-from-ingredients", "misc_tags",
  "As above, for the 2021 computation", "Identifies the text-estimated provenance; never a target",
  c(tags["en:nutrition-fruits-vegetables-nuts-estimate-from-ingredients"])),
 ("en:nutrition-fruits-vegetables-legumes-from-category*, "
  "en:nutrition-fruits-vegetables-nuts-from-category*", "misc_tags",
  "Value imputed from the product category (suffix names the category)",
  "Identifies the category-imputed provenance; never a target",
  c(sum(v for k, v in tags.items() if "-from-category" in k))),
 ("fruits-vegetables-nuts", "nutriments (value per 100 g)",
  "Value entered in the nutrition table; not overwritten by the operator's estimate",
  f"Declared value unless the legumes tag is present (modeling sample n={c(N_MS - n_leg)})",
  c(nutr["fruits-vegetables-nuts"])),
 ("fruits-vegetables-legumes", "nutriments (value per 100 g)",
  "Entered value when the legumes tag is present; otherwise holds the operator's 2023 estimate "
  "from the ingredient list",
  f"Declared value only with the legumes tag (modeling sample n={c(n_leg)}); otherwise the "
  f"operator's estimate (n={c(n_est)}), used only as a comparator",
  c(nutr["fruits-vegetables-legumes"])),
 ("fruits-vegetables-legumes-estimate-from-ingredients, "
  "fruits-vegetables-nuts-estimate-from-ingredients", "nutriments",
  "Operator's estimate from the ingredient list, stored explicitly",
  "Comparator only", c(nutr["fruits-vegetables-legumes-estimate-from-ingredients"])),
 ("fruits-vegetables-nuts-dried", "nutriments",
  "Entered value for dried products", "Not used", c(nutr["fruits-vegetables-nuts-dried"])),
 ("owner", "product record",
  "Producer account managing the record (org-<account>) when data are supplied through the "
  "Producers Platform", f"Source classification (modeling sample n={c(n_org)} with an org- owner)",
  c(ext.owner.fillna("").str.startswith("org-").sum())),
 ("owner_fields", "product record (field name, import time)",
  "Every field whose current value was imported from the owner account",
  "FVL value classed as manufacturer-supplied when fruits-vegetables-nuts (or -legumes, with the "
  "suffixes _100g, _value, _unit, _serving) is listed "
  f"(modeling sample n={c(sc['producer'])})", c(own["fruits-vegetables-nuts"])),
 ("data_sources_tags", "product record",
  "Import channels that contributed to the record (for example producers, producer-<name>, "
  "database-gdsn, apps)", "Descriptive only",
  c(sum(1 for v in ext.data_sources_tags if v is not None and "producers" in list(v)))),
 ("ingredients_text", "product record",
  "Ingredient statement as printed, including any ingredient percentages",
  "Model input; printed-percentage check (declared value equal to a printed percentage)", "—"),
]

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.8))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)
p = doc.add_paragraph(); r = p.add_run(
    "Table S4. Database fields, provenance tags, and selection rule used to identify and extract the entered FVL value.")
r.bold = True
t = doc.add_table(rows=len(ROWS), cols=len(ROWS[0])); t.style = "Table Grid"
for i, row in enumerate(ROWS):
    for j, v in enumerate(row):
        cell = t.cell(i, j); cell.text = ""
        rr = cell.paragraphs[0].add_run(str(v)); rr.font.size = Pt(8.5); rr.bold = i == 0
doc.add_paragraph()
notes = [
 "Selection rule. A product is declared if its misc_tags contain en:nutrition-fruits-vegetables-nuts "
 "or en:nutrition-fruits-vegetables-legumes. Its declared value is the fruits-vegetables-legumes "
 "nutriment if en:nutrition-fruits-vegetables-legumes is present and the fruits-vegetables-nuts "
 "nutriment otherwise. Equivalent SQL: CASE WHEN list_contains(misc_tags, "
 "'en:nutrition-fruits-vegetables-legumes') THEN legumes_100g ELSE nuts_100g END.",
 f"Why the rule matters. In this snapshot the fruits-vegetables-legumes nutriment holds the "
 f"operator's ingredient-based estimate for {c(n_est)} of the {c(N_MS)} products of the modeling "
 f"sample, because the 2023 computation stores its estimate under that name when no legumes value "
 f"was entered. Reading that nutriment whenever it is populated would therefore return the "
 f"operator's estimate, a function of the ingredient text the model receives, rather than the "
 f"entered value.",
 "Source classification. Manufacturer-supplied: the FVL field is listed in owner_fields. Contributor "
 "value on a manufacturer-supplied record: owner begins with org- but the FVL field is not listed. "
 "Contributor value: no org- owner. No field in the database links the FVL value to a package image "
 "or to a manufacturer document.",
 "Counts in the last column are products of the declared-tag extract (every non-obsolete product "
 "carrying either entered-value tag) that carry the field or tag; a product can carry several. "
 "Scripts: extract_declared.py (reference extraction), rebuild_declared_local.py, "
 "fvl_source_audit.py, make_table_s4.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S4.docx")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_edits import rename_doc_runs
rename_doc_runs(doc)   # Reviewer 2, comment 11: "declared" -> "entered"
doc.save(OUT)
print("[written]", OUT)
