#!/usr/bin/env python3
"""
Multilingual sentence embeddings of the ingredient statements (Reviewer 2, comment 12).

Each ingredient statement of the modeling sample is embedded with the pretrained multilingual
model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384 dimensions, 50+ languages),
on CPU and without fine-tuning, so that the embedding uses no information from the FVL values.
HTML tags are removed and a statement that repeats itself is cut to one copy, as in
entered_value_check_sample.py. The revision of the model is recorded in the output.

Run: python scripts/embed_ingredients.py
Reads data/declared_dataset.parquet
Writes data/ingredient_embeddings.npz (codes, embeddings, model, revision)
"""
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df.fvl_declared.between(0, 100)].reset_index(drop=True)


def clean(t):
    t = re.sub(r"<[^>]+>", "", t or "")
    t = re.sub(r"\s+", " ", t).strip()
    head = t[:60]
    k = t.find(head, 1) if len(t) > 120 else -1
    return (t[:k] if k > 0 else t).strip()


m = SentenceTransformer(MODEL, device="cpu")
rev = getattr(m, "model_card_data", None)
rev = getattr(rev, "base_model_revision", None) or "unrecorded"
E = m.encode([clean(t) for t in df.ingredients_text], batch_size=64, show_progress_bar=False,
             normalize_embeddings=True, convert_to_numpy=True)
np.savez_compressed("data/ingredient_embeddings.npz", codes=df.code.astype(str).values, embeddings=E.astype(np.float32),
                    model=MODEL, revision=str(rev), max_seq_length=m.max_seq_length)
print("embedded", E.shape, MODEL, "revision", rev, "max tokens", m.max_seq_length)
