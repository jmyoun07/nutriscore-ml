#!/usr/bin/env python3
"""
Cover letter for the second revision. Every number in it is checked against the text of the revised manuscript
(MN_FINAL_marked copy.docx), so the letter and the paper cannot diverge. The round-1 letter (Coverletter_nutri.docx)
is left untouched.

Run from the Nutrients folder: python "raw data/scripts/build_cover_letter.py"
Writes Coverletter_nutri_R2.docx
"""
import os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M = docx.Document(os.path.join(ROOT, "MN_FINAL_marked copy.docx"))
MT = " ".join(p.text for p in M.paragraphs) + " " + " ".join(
    c.text for t in M.tables for r in t.rows for c in r.cells)
TITLE = [p.text for p in M.paragraphs if p.text.startswith("Estimating the Nutri-Score Grade")][0]

DATE = "2026.12.05"
BODY = [
    "Prof. Dr. Maria Luz Fernandez & Prof. Dr. Lluis Serra-Majem",
    "Editors-in-Chief",
    "Nutrients",
    "",
    "Dear Editors:",
    f"On behalf of all authors, I am pleased to submit the second revision of our manuscript, now titled "
    f"“{TITLE},” for consideration for publication in Nutrients. In response to Reviewer 2, the word “External” "
    f"was removed from the subtitle, because FoodData Central carries no fruit, vegetable, and legume (FVL) value "
    f"and the analysis there is descriptive.",
    "We are grateful to the editor and both reviewers for a second round of detailed comments. Every comment has "
    "been addressed in the enclosed point-by-point responses, and the principal changes are summarized below.",
    "(1) Correction of the training target (Reviewer 1). While tracing the database fields behind the FVL value, "
    "we found that, for most products, the value had been read from a field that holds the database operator’s "
    "own ingredient-based estimate rather than the value entered in the product record. The extraction was "
    "corrected and every analysis repeated; the modeling sample is now 12,565 products (9,423 training, 3,142 "
    "test), and every number, table, and figure comes from the corrected analysis. At the request of Reviewer 2, "
    "the value is now called the “entered” FVL value.",
    "(2) Results reported for the population the method serves (Reviewer 2). The Abstract now leads with all test "
    "products (accuracy 0.93 vs 0.90 for the best baseline) and with the 2,026 products whose grade the FVL value "
    "can change (0.90 vs 0.84). Accuracy is reported by market, food group, grade, and language, reweighted to the "
    "products without an entered value, and on a reference sample of 300 products without one (Tables S6, S12).",
    "(3) Comparison with the operator’s own estimator (Reviewers 1 and 2). A paired, product-by-product "
    "comparison shows that the model does not outperform the operator’s ingredient-based estimate once brands are "
    "held out or on products without an entered value. The stated contribution was revised accordingly: the "
    "operator’s estimate should be preferred wherever it can be computed (Table S10).",
    "(4) Robustness of the evaluation (Reviewers 1 and 2). Closely related products, brand-grouped and nested "
    "cross-validation, alternative text representations, the direction of grade errors, nutrient missingness that "
    "depends on the food group, and a hybrid of the two-stage model and a direct classifier are now reported "
    "(Tables S5, S9, S13). A check of 250 entered values against the ingredient statement and a noise-injection "
    "analysis quantify the reliability of the target (Table S8).",
    "(5) Scope and presentation (Reviewers 1 and 2). FoodData Central is presented as a descriptive data-readiness "
    "assessment, with the 25 barcodes it shares with entered values listed (Table S11). Deferrals to future work "
    "were replaced by the analyses or by plain statements of scope, the untested calibrated confidence was "
    "withdrawn, and the audit of an excluded category feature was moved to Table S14.",
    "(6) Reporting. The TRIPOD+AI checklist (Table S1) was restated against the final manuscript, the code, the "
    "list of modeling-sample barcodes, and the trained model are archived on Zenodo with a DOI cited in the Data "
    "Availability Statement, the MDPI statement on generative AI use was added, and long sentences were divided.",
    "In the revised manuscript, changes made in response to Reviewer 1 are highlighted in yellow and those made in "
    "response to Reviewer 2 in green. The supplementary materials have been updated accordingly, and Tables S4 to "
    "S14 and Data S1 are new or revised.",
    "We confirm that the revised manuscript has not been published or presented elsewhere in part or in entirety "
    "and is not under consideration by another journal. There are no conflicts of interest to declare, and all "
    "authors have read and approved the revised manuscript and agree with its resubmission to Nutrients.",
    "Thank you for your time and for the opportunity to revise the manuscript. I look forward to hearing from you.",
    "",
    "Respectfully,",
    "Bo-Young Youn, MPH, MBA, PhD",
    "Department of Healthcare Management",
    "College of Health and Medical Science",
    "Daejeon University,",
    "#505 Moonmugwan 62, Daehak-ro, Dong-gu, Daejeon",
    "Republic of Korea",
    "Phone: 82 42 280 2062",
    "Email: jamesyoun@dju.kr",
]
# every number in the letter body (not the address block) must appear in the manuscript
nums = set()
for s in BODY[5:17]:
    for m in re.finditer(r"\d[\d,.]*\d|\d", s):
        tok = m.group(0)
        if not re.fullmatch(r"\d", tok) and not re.fullmatch(r"S?\d{1,2}", tok):
            nums.add(tok)
missing = sorted(n for n in nums if n not in MT)
assert not missing, f"numbers not in the manuscript: {missing}"
for k in ("Table S5", "Table S6", "Table S8", "Table S9", "Table S10", "Table S11", "Table S12", "Table S13",
          "Table S14", "300", "250", "25 barcodes"):
    assert k.split()[-1] in MT, k

doc = docx.Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
doc.add_paragraph(DATE)
for s in BODY:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(6 if len(s) > 60 else 0)
OUT = os.path.join(ROOT, "Coverletter_nutri_R2.docx")
doc.save(OUT)
print("numbers checked:", sorted(nums))
print("[written]", OUT)
