#!/usr/bin/env python3
"""
Protocol for the independently verified sample of FVL-absent products (Reviewer 2,
comment 9). Reads the sampling summary and the SHA-256 of the sealed key so that the
protocol records them before verification starts.

Run: python scripts/make_verification_protocol.py   (after verification_sample.py)
Writes ../../Verification_sample/Verification_protocol.docx
"""
import json
import docx
from docx.shared import Pt

S = json.load(open("data/verification_sample.json", encoding="utf-8"))
OUT = "../Verification_sample/Verification_protocol.docx"
SRC = ("Nutri-Score Questions & Answers, Updated Algorithm (Sante publique France, "
       "FAQ-updatedAlgo-V11), Appendix 1 (pp. 44-49) and Appendix 2 (pp. 50 onward)")

d = docx.Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)


def H(t, lv=1):
    d.add_heading(t, level=lv)


def P(t, bold=False):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = bold
    return p


def L(items, style="List Bullet"):
    for t in items:
        d.add_paragraph(t, style=style)


d.add_heading("Verification protocol: FVL value of FVL-absent products", 0)
P("Purpose. To obtain an independently verified reference FVL value (fruits, vegetables, and legumes, "
  "percent) for a probability sample of products that carry no declared FVL value, so that the grade "
  "accuracy of the two-stage model can be estimated in the population the method is meant for.")

H("1. Sample")
strata = S["strata"]
P(f"Candidate pool: a seeded simple random sample of {S['pool_n']:,} eligible products of the pinned "
  f"Open Food Facts snapshot with no declared FVL value. Of these, {S['pool_fvl_dependent_n']:,} "
  f"({100 * S['pool_fvl_dependent_share']:.1f}%) are FVL-dependent: their grade at FVL 0 differs from "
  "their grade at FVL 100. Only FVL-dependent products are sampled, because for all other products no "
  "FVL value changes the grade.")
P(f"Main sample: {S['n_main']} products in four strata of equal size (market represented in the modeling "
  "sample or not, crossed with the model's predicted FVL at or below 40% or above it), with "
  f"{S['n_reserve']} reserve products. The strata are not shown on the sheets; each product carries an "
  "opaque replacement group (A to D).")
P(f"Sealed key: data/verification_key.parquet holds the model predictions, the operator's estimates, "
  f"and the strata. SHA-256: {S['key_sha256']}. The key is not opened, and is not changed, until both "
  "rater sheets and the adjudication sheet are complete.")

H("2. Raters and blinding")
L(["Two authors act as raters and work independently: Verification_rater1.xlsx and "
   "Verification_rater2.xlsx. Neither rater sees the other's sheet before both are complete.",
   "Raters do not consult the Open Food Facts nutrition table, Nutri-Score, NOVA, or any "
   "fruits-vegetables value or estimate shown on the product page, nor any model output.",
   "The value is determined from the ingredient list on the package photographs (Open Food Facts product "
   "page, link in the sheet). Where the photograph is missing or illegible, the ingredient statement "
   "recorded in the sheet, or the manufacturer's own product page, may be used; record which in "
   "'Source used'."])

H("3. Which ingredients count (2023 definition)")
P(f"Source: {SRC}. The updated (2023) algorithm counts fruits, vegetables, and legumes only.")
P("Counted:", bold=True)
L(["Fruits (pome, stone, berries and grapes, citrus, and other fruit such as banana, pineapple, mango, fig, "
   "date, and kiwi).",
   "Vegetables: leaf vegetables, brassicas, stalk and shoot vegetables, onion family (onion, shallot, leek, "
   "garlic, chive), root vegetables (carrot, beetroot, celeriac, parsnip, radish), fruit vegetables "
   "(tomato, sweet and chilli pepper, aubergine, courgette, cucumber, squash and pumpkin, avocado, olive, "
   "pickle, plantain), sweet corn, edible fungi, seaweeds and algae.",
   "Legumes (pulses): peas, chickpeas, beans, lentils, broad beans, soya beans, lupins, carob.",
   "Herbs (e.g. basil, coriander, parsley, mint, oregano, sage).",
   "Intact or minimally processed forms: peeled, sliced, tinned, frozen, cooked, dried, puree, pulp, "
   "grilled, roasted, marinated; thick, partly dehydrated fried vegetables.",
   "Fruit juice, fruit juice from concentrate, and fruit nectar (the fruit part only, not added sugar); "
   "concentrated juice or puree only as far as reconstituted to 100%."])
P("Not counted:", bold=True)
L(["Nuts (including peanuts, almonds, hazelnuts, coconut) and all oils, including olive, rapeseed, and "
   "walnut oils: counted in the 2017 algorithm only.",
   "Potatoes and other starchy tubers (yam, cassava); quinoa; cereals; seeds (chia, sunflower, flax, "
   "poppy, pumpkin seeds) and pine nuts; capers; spices.",
   "Further-processed forms: fruit juice sugars or concentrates used for sweetness, powders, freeze-dried "
   "ingredients, candied fruit, flours (including pulse and maize flours), popcorn, soy protein, thin "
   "fully dehydrated crisps, dehydrated juice powder, water-extracted juice, fruit content of "
   "de-alcoholized beverages.",
   "Anything added to a qualifying ingredient (sugar, honey, water used for dilution), except water used "
   "to reconstitute a 100% juice concentrate or a dehydrated vegetable."])

H("4. How to calculate the percentage")
P("FVL % = (W + 2 x D) / (W + 2 x D + N) x 100, where W is the weight of counted fruits, vegetables, and "
  "legumes (including juices and purees), D the weight of dried fruits, vegetables, or legumes and of "
  "vegetable concentrates (such as tomato concentrate or puree), and N the weight of all other ingredients. "
  "The factor of 2 applies whatever the concentration factor (for example, to triple-concentrated tomato "
  "puree).")
L(["Use the percentages printed in the ingredient list. All ingredients must be in the same state (all raw "
   "or all cooked); the percentages of a single ingredient list normally are.",
   "If a counted ingredient has no printed percentage, bound it by the ingredient order (ingredients are "
   "listed in descending weight): it cannot exceed the percentage of the preceding ingredient with a "
   "printed value, nor fall below the following one. Record the value used and the bound, and set "
   "confidence to medium or low.",
   "For a compound ingredient (e.g. 'vegetable filling 40% (carrot 50%, ...)'), multiply through: carrot = "
   "0.40 x 0.50 = 20% of the product.",
   "If the label states a fruit or vegetable content directly (e.g. 'prepared with 60 g of fruit per 100 g'), "
   "use it for the fresh-equivalent content and apply the formula.",
   "Worked example (from the source): 15 g cherries, 25 g raisins, 15 g nuts, and 95 g other per 150 g gives "
   "(15 + 2 x 25) / (15 + 2 x 25 + 95 + 15) = 37%."])
P("Confidence: high when every counted ingredient has a printed percentage; medium when one or more are "
  "bounded by ingredient order but the bound decides the FVL point band unambiguously; low otherwise.")

H("5. Products that cannot be verified")
P("Mark 'Verifiable' N, with the reason, when no legible ingredient list is available from any allowed "
  "source, when the product page shows a different product from the one named, or when the product is "
  "not a food covered by the Nutri-Score. Then take the lowest-numbered unused reserve of the same group "
  "(column 'List'). A reserve is used only to replace a main product of its group, and every replacement "
  "is reported.")

H("6. Reference value and adjudication")
L(["Where the two raters' values fall in the same FVL point band (40 or less, above 40 to 60, above 60 to "
   "80, above 80) and differ by no more than 10 percentage points, the reference value is their mean.",
   "Otherwise both raters review the product together, without the key, and record the agreed value and "
   "the reason in Verification_adjudication.xlsx.",
   "Agreement before adjudication is reported as the intraclass correlation (two-way, absolute "
   "agreement), the agreement on the FVL point band and on the resulting grade, and the quadratic-weighted "
   "kappa of the bands."])

H("7. Analysis")
P("scripts/verification_analysis.py opens the key only after the three sheets are complete, computes the "
  "reference grade with the version-pinned 2023 scorer from the recorded nutrient panel and the "
  "reference FVL value, and reports the grade accuracy of the two-stage model, of zero substitution, and "
  "of the operator's estimate, unweighted (Wilson 95% interval) and weighted to the FVL-dependent "
  "products of the target population (stratified bootstrap 95% interval), separately for markets "
  "represented in the modeling sample and for the others, with the mean absolute error of the predicted "
  "FVL value. Nothing in the sheets or in the sampling is changed after the key is opened.")
d.save(OUT)
print("[written]", OUT)
