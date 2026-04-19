#!/usr/bin/env python3
"""
preprocess_corpus.py
==============================================================================
Run ONCE before any NER script.

Input  : cvd.csv  (raw PubMed export)
Output : cvd_preprocessed.csv

Steps:
  1. Load CSV and drop null/short abstracts
  2. Language filter (fasttext lid.176.bin) — remove non-English
  3. PMID deduplication — remove duplicates across baseline files

Numbers logged at every step:
  raw rows | null dropped | non-English (n + %) | duplicates (n + %) | FINAL N

Env: CVD_NER_26
==============================================================================
"""
import logging
from pathlib import Path
import pandas as pd

# ══════════════════════════════════════════════════════════════════════════════
# PATHS — edit these before running
# ══════════════════════════════════════════════════════════════════════════════
INPUT_CSV       = "/home/satyartha.p/Manan/Pubmed_1995_2025_abst/cvd_canoni/cvd.csv"
FASTTEXT_MODEL  = "/home/satyartha.p/Manan/lid.176.bin"
OUTPUT_CSV      = "/home/satyartha.p/Manan/CVD_BERT_phase1/cvd_preprocessed.csv"
LOG_PATH        = "/home/satyartha.p/Manan/CVD_BERT_phase1/logs/preprocess_corpus.log"
MIN_ABSTRACT_LEN = 30
# ══════════════════════════════════════════════════════════════════════════════

KEEP_COLS = ["PMID","Title","Abstract","Year","Journal",
             "Journal_Abbreviation","ISSN","DOI","Pages","Matched_Term"]


def setup_log():
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("preprocess")
    log.setLevel(logging.INFO)
    if not log.handlers:
        for h in [logging.StreamHandler(),
                  logging.FileHandler(LOG_PATH, mode="w")]:
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log


def main():
    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    log = setup_log()
    log.info("=" * 60)
    log.info("CORPUS PREPROCESSING")
    log.info(f"  Input  : {INPUT_CSV}")
    log.info(f"  Output : {OUTPUT_CSV}")
    log.info("=" * 60)

    # ── Load ─────────────────────────────────────────────────────────────────
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    # normalise column names
    df.columns = [c.strip() for c in df.columns]
    for c in KEEP_COLS:
        if c not in df.columns:
            df[c] = ""
        else:
            df[c] = df[c].fillna("").astype(str)
    df["PMID"] = df["PMID"].astype(str)
    n_raw = len(df)
    log.info(f"  Rows loaded from CSV            : {n_raw:,}")

    # ── Drop null / too-short abstracts ─────────────────────────────────────
    before = len(df)
    df = df[df["Abstract"].str.strip().str.len() >= MIN_ABSTRACT_LEN].copy()
    n_null = before - len(df)
    log.info(f"  Null/short abstracts dropped    : {n_null:,}")
    log.info(f"  After null drop                 : {len(df):,}")

    # ── Language filter ──────────────────────────────────────────────────────
    try:
        import fasttext
        ft = fasttext.load_model(FASTTEXT_MODEL)

        def is_english(text: str) -> bool:
            label, _ = ft.predict(text[:200].replace("\n", " "))
            return label[0] == "__label__en"

        before = len(df)
        mask = df["Abstract"].apply(is_english)
        df = df[mask].copy()
        n_lang = before - len(df)
        pct = 100 * n_lang / max(before, 1)
        log.info(f"  Non-English removed             : {n_lang:,}  ({pct:.2f}%)")
        log.info(f"  After language filter           : {len(df):,}")
    except Exception as e:
        log.warning(f"  Language filter skipped: {e}")

    # ── PMID deduplication ───────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["PMID"], keep="first").reset_index(drop=True)
    n_dup = before - len(df)
    pct = 100 * n_dup / max(before, 1)
    log.info(f"  Duplicate PMIDs removed         : {n_dup:,}  ({pct:.2f}%)")

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info(f"  Raw: {n_raw:,}  →  null/short: -{n_null:,}  →  non-English: -{n_lang if 'n_lang' in dir() else 0:,}  →  duplicates: -{n_dup:,}")
    log.info(f"  FINAL CORPUS SIZE (N)           : {len(df):,}  ← used by all NER scripts")
    log.info("=" * 60)

    df[KEEP_COLS].to_csv(OUTPUT_CSV, index=False)
    log.info(f"  Written: {OUTPUT_CSV}")
    log.info("preprocess_corpus.py COMPLETE")


if __name__ == "__main__":
    main()
