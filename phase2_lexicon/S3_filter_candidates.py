#!/usr/bin/env python3
"""
S3_filter_candidates.py
================================================================================
CVD Risk Factor Pipeline — final_outcome_phase2
SCRIPT 3 — CANDIDATE FILTERING

PURPOSE
-------
Filter the raw candidate pool before tiering. Three sequential filters
applied in order of decreasing certainty:

  Filter 1 — CVD Anchor Removal (hard gate, 100% coverage)
    Remove any candidate whose CUI appears in the 873 CVD anchor CUIs.
    These entities ARE cardiovascular diseases — they are the objects of
    causal relationships, not the subjects. Cannot be risk factors by
    definition. No failure mode.

  Filter 2 — Semantic Type Filter (93.44% coverage)
    Remove candidates whose UMLS semantic type is categorically
    incompatible with RF status: organisms, devices, abstract concepts,
    disciplines, physical objects, Findings (generic qualifiers).
    6.56% of candidates have null STY in the current data — this is a
    pipeline gap from S1b (CTD normalisation mismatches), not a UMLS gap.
    Null-STY entities pass through — documented failure mode.

  Filter 3 — Par:Chd Ratio Filter (81.12% coverage)
    par_chd_ratio = umls_par_count / (umls_par_count + umls_chd_count)  [0=root, 1=leaf]
    Remove if 0 < ratio < PAR_CHD_THRESHOLD.
    Generic root nodes (Disease, Therapeutic procedure) have near-zero
    ratio (few parents, thousands of children). Specific named entities
    have ratio >= 0.3.
    18.88% of candidates have no MRREL data (par==chd==0) — retained to
    maximise recall. Excluding them would bias against newer/less-studied
    risk factors underrepresented in UMLS hierarchy data.

LOGGING FORMAT
--------------
  Every section reports counts in format:
    n  (X.XX% of [source])  (X.XX% of total)
  Source = SEMMEDDB / CTD / SEMMEDDB|CTD reported separately throughout.

CONSTANTS
---------
  PAR_CHD_THRESHOLD = 0.20

OUTPUTS
-------
  intermediary/17_after_cvd_filter.csv
  intermediary/18_after_sty_filter.csv
  intermediary/19_filtered_candidates.csv     ← input to S2 and S4
  lexicon/removed_cvd_anchor.csv
  lexicon/removed_by_sty.csv
  lexicon/removed_by_ratio.csv
  00_analysis/S3_filter_stats.txt
  logs/S3_filter_candidates.log

RUNTIME: ~1 min
================================================================================
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ══════════════════════════════════════════════════════════════════════════════
PAR_CHD_THRESHOLD = 0.20

EXCLUDE_SEMANTIC_TYPES = {
    # Organisms — laboratory research subjects, not human RF agents
    'Bacterium', 'Plant', 'Eukaryote', 'Fungus', 'Virus',
    'Mammal', 'Archaeon', 'Bird', 'Reptile',
    # Devices
    'Medical Device', 'Research Device',
    # Abstract structural concepts
    'Spatial Concept', 'Functional Concept', 'Temporal Concept',
    # Disciplines
    'Biomedical Occupation or Discipline',
    # Physical objects
    'Manufactured Object',
    # Laboratory or Test Result — LOINC observation names and measurement templates
    # (e.g. 'Procedure findings:Find:Pt:^Patient:Nar') — structured test types not RF agents
    'Laboratory or Test Result',
    # Therapeutic or Preventive Procedure — treatments/interventions, not causes
    'Therapeutic or Preventive Procedure',
    # Diagnostic Procedure — tests/measurements, not causal agents
    'Diagnostic Procedure',
    # Finding — generic clinical qualifiers (Present, Increased risk, Severe, etc.)
    'Finding',
    # Body Substance — specimen types not causal agents
    # (Plasma, Serum, Blood, peripheral blood, Urine, Saliva)
    # These appear in every lab study sentence as measurement media.
    # No legitimate CVD risk factors in this type.
    'Body Substance',
}
# ══════════════════════════════════════════════════════════════════════════════

BASE      = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
DATA_IN   = BASE / "intermediary" / "16_final_candidates.csv"
CVD_ANC   = BASE / "intermediary" / "03_cvd_anchor_cuis.csv"
INT_DIR   = BASE / "intermediary"
LEX_DIR   = BASE / "lexicon"
ANA_DIR   = BASE / "00_analysis"
LOG_DIR   = BASE / "logs"
for d in (INT_DIR, LEX_DIR, ANA_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_log():
    lp  = LOG_DIR / "S3_filter_candidates.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("S3")
    log.setLevel(logging.DEBUG)
    if not log.handlers:
        for h in (logging.StreamHandler(),
                  logging.FileHandler(lp, mode="w", encoding="utf-8")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log


def pct(n, d):
    return f"{100*n/d:.2f}%" if d else "N/A"


def log_counts(log, df, total, label):
    """
    Log counts in standard format:
      n  (X% of source)  (X% of total)
    Broken down by source.
    """
    log.info(f"  {label}:")
    log.info(f"    Total                    : {len(df):>7,}  "
             f"({pct(len(df), total)} of input)")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        n   = (df["source"] == src).sum()
        tot = (df["source"] == src).sum()  # within df
        log.info(f"    {src:<22} : {n:>7,}  "
                 f"({pct(n, len(df))} of kept)  "
                 f"({pct(n, total)} of total)")


def log_removed(log, removed, df_before, label):
    """Log removed entities with source breakdown."""
    tot = len(df_before)
    log.info(f"  Removed — {label}:")
    log.info(f"    Total removed            : {len(removed):>7,}  "
             f"({pct(len(removed), tot)} of input)")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        n_rem = (removed["source"] == src).sum()
        n_tot = (df_before["source"] == src).sum()
        log.info(f"    {src:<22} : {n_rem:>7,}  "
                 f"({pct(n_rem, n_tot)} of {src})  "
                 f"({pct(n_rem, tot)} of total)")


def log_signal_stats(log, df, label):
    """Signal statistics by source."""
    log.info(f"  Signal stats — {label}:")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        sub = df[df["source"] == src]
        if sub.empty:
            continue
        log.info(f"    {src} (n={len(sub):,}):")
        if src in ("SEMMEDDB", "SEMMEDDB|CTD"):
            for sig in ["semmeddb_pmids", "semmeddb_n_diseases"]:
                v = pd.to_numeric(sub[sig], errors="coerce").dropna()
                log.info(f"      {sig:<32} "
                         f"median={v.median():.1f}  "
                         f"p75={np.percentile(v,75):.1f}  "
                         f"max={v.max():.0f}")
        if src in ("CTD", "SEMMEDDB|CTD"):
            for sig in ["ctd_pmids", "ctd_n_diseases"]:
                v = pd.to_numeric(sub[sig], errors="coerce").dropna()
                log.info(f"      {sig:<32} "
                         f"median={v.median():.1f}  "
                         f"p75={np.percentile(v,75):.1f}  "
                         f"max={v.max():.0f}")


def main():
    log = setup_log()
    t0  = time.time()

    log.info("=" * 70)
    log.info("S3 — Candidate Filtering  [final_outcome_phase2]")
    log.info(f"  PAR_CHD_THRESHOLD    : {PAR_CHD_THRESHOLD}")
    log.info(f"  Excluded STY types   : {len(EXCLUDE_SEMANTIC_TYPES)}")
    for s in sorted(EXCLUDE_SEMANTIC_TYPES):
        log.info(f"    {s}")
    log.info("=" * 70)

    # ── Load ──────────────────────────────────────────────────────────────────
    log.info("Loading 16_final_candidates.csv...")
    df = pd.read_csv(DATA_IN)
    for c in ["semmeddb_pmids","semmeddb_n_diseases",
              "ctd_pmids","ctd_n_diseases",
              "umls_par_count","umls_chd_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["par_chd_ratio"] = df["umls_par_count"] / (df["umls_par_count"] + df["umls_chd_count"] + 1e-9)
    TOTAL = len(df)

    log.info("=" * 70)
    log.info("INPUT — 16_final_candidates.csv")
    log.info("=" * 70)
    log.info(f"  Total                    : {TOTAL:,}")
    log.info(f"")
    log.info(f"  ── Source breakdown ──────────────────────────────────────────")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        n = (df["source"] == src).sum()
        log.info(f"  {src:<22} : {n:>7,}  ({pct(n, TOTAL)} of total)")
    log.info(f"")
    log_signal_stats(log, df, "all candidates")
    log.info(f"")
    log.info(f"  ── STY coverage ──────────────────────────────────────────────")
    has_sty  = df["semantic_type"].notna()
    null_sty = ~has_sty
    log.info(f"  Has semantic type        : {has_sty.sum():>7,}  "
             f"({pct(has_sty.sum(), TOTAL)} of total)")
    log.info(f"  Null semantic type       : {null_sty.sum():>7,}  "
             f"({pct(null_sty.sum(), TOTAL)} of total)")
    log.info(f"  Note: null STY = pipeline gap from S1b CTD normalisation,")
    log.info(f"        not a UMLS gap. Every UMLS CUI has a MRSTY entry.")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        src_mask = df["source"] == src
        n_null   = (src_mask & null_sty).sum()
        n_tot    = src_mask.sum()
        if n_null > 0:
            log.info(f"    {src:<22} null STY: {n_null:,} / {n_tot:,}  "
                     f"({pct(n_null, n_tot)})")
    log.info(f"")
    log.info(f"  ── MRREL coverage ────────────────────────────────────────────")
    has_mrrel = (df["umls_par_count"] > 0) | (df["umls_chd_count"] > 0)
    log.info(f"  Has MRREL data           : {has_mrrel.sum():>7,}  "
             f"({pct(has_mrrel.sum(), TOTAL)} of total)")
    log.info(f"  No MRREL data            : {(~has_mrrel).sum():>7,}  "
             f"({pct((~has_mrrel).sum(), TOTAL)} of total)")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        src_mask = df["source"] == src
        n_has    = (src_mask & has_mrrel).sum()
        n_tot    = src_mask.sum()
        log.info(f"    {src:<22} has MRREL: {n_has:>6,}/{n_tot:>6,}  "
                 f"({pct(n_has, n_tot)})")

    # ══════════════════════════════════════════════════════════════════════════
    # FILTER 1 — CVD ANCHOR REMOVAL
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("FILTER 1 — CVD ANCHOR REMOVAL")
    log.info("=" * 70)
    log.info(f"  Rule: remove if CUI ∈ CVD anchor set (873 UMLS CUIs)")
    log.info(f"  Rationale: CVD anchor entities ARE cardiovascular diseases.")
    log.info(f"  They are the OBJECTS of causal relationships, not subjects.")
    log.info(f"  Cannot be risk factors by definition. Hard gate, no failure mode.")

    # Load CVD anchor CUIs
    _anc_df  = pd.read_csv(CVD_ANC, dtype=str)
    _anc_cols = [c.lower() for c in _anc_df.columns]
    if "cui" in _anc_cols:
        _col = _anc_df.columns[_anc_cols.index("cui")]
        cvd_cuis = set(_anc_df[_col].dropna().astype(str))
    elif "umls_cui" in _anc_cols:
        _col = _anc_df.columns[_anc_cols.index("umls_cui")]
        cvd_cuis = set(_anc_df[_col].dropna().astype(str))
    else:
        # auto-detect: UMLS CUIs start with C + 7 digits
        for col in _anc_df.columns:
            sample = _anc_df[col].dropna().astype(str).head(20)
            if sample.str.match(r"^C\d{7}$").any():
                cvd_cuis = set(_anc_df[col].dropna().astype(str))
                break
        else:
            raise ValueError(f"Cannot find UMLS CUI column in {CVD_ANC}. "
                             f"Columns: {list(_anc_df.columns)}")
    cvd_cuis = {c for c in cvd_cuis
                if isinstance(c, str) and c.startswith("C") and len(c) == 8}
    log.info(f"  CVD anchor CUIs loaded   : {len(cvd_cuis):,}")

    rm_cvd  = df[df["cui"].isin(cvd_cuis)].copy()
    df_f1   = df[~df["cui"].isin(cvd_cuis)].copy()

    log.info(f"")
    log_removed(log, rm_cvd, df, "CVD anchor CUIs")
    log.info(f"")
    log_counts(log, df_f1, TOTAL, "After CVD anchor removal")
    log.info(f"")
    log.info(f"  Top 15 removed (by semmeddb_pmids):")
    for _, r in rm_cvd.nlargest(15, "semmeddb_pmids").iterrows():
        log.info(f"    {str(r['preferred_name']):<40}  "
                 f"src={r['source']}  "
                 f"semmed_pmids={int(r['semmeddb_pmids']):>5,}  "
                 f"sty={r.get('semantic_type','')}")

    rm_cvd.to_csv(LEX_DIR / "removed_cvd_anchor.csv", index=False)
    df_f1.to_csv(INT_DIR / "17_after_cvd_filter.csv", index=False)
    log.info(f"  Saved: intermediary/17_after_cvd_filter.csv  ({len(df_f1):,} rows)")
    log.info(f"  Saved: lexicon/removed_cvd_anchor.csv  ({len(rm_cvd):,} rows)")

    # ══════════════════════════════════════════════════════════════════════════
    # FILTER 2 — SEMANTIC TYPE FILTER
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("FILTER 2 — SEMANTIC TYPE FILTER")
    log.info("=" * 70)
    log.info(f"  Rule: remove if semantic_type ∈ excluded set")
    log.info(f"  Pass: null semantic_type (pipeline gap — not a UMLS gap)")
    log.info(f"  Excluded types ({len(EXCLUDE_SEMANTIC_TYPES)}):")
    for s in sorted(EXCLUDE_SEMANTIC_TYPES):
        n_sty = (df_f1["semantic_type"] == s).sum()
        log.info(f"    {s:<45} n={n_sty:,}")

    sty_mask = df_f1["semantic_type"].isin(EXCLUDE_SEMANTIC_TYPES)
    rm_sty   = df_f1[sty_mask].copy()
    df_f2    = df_f1[~sty_mask].copy()

    log.info(f"")
    log_removed(log, rm_sty, df_f1, "semantic type filter")
    log.info(f"")
    log.info(f"  Removed by STY group:")
    groups = {
        "Organisms":        {"Bacterium","Plant","Eukaryote","Fungus","Virus",
                             "Mammal","Archaeon","Bird","Reptile"},
        "Devices":          {"Medical Device","Research Device"},
        "Abstract concepts":{"Spatial Concept","Functional Concept","Temporal Concept"},
        "Disciplines":      {"Biomedical Occupation or Discipline"},
        "Physical objects": {"Manufactured Object"},
        "Finding":          {"Finding"},
    }
    for gname, gstys in groups.items():
        n_g = rm_sty["semantic_type"].isin(gstys).sum()
        log.info(f"    {gname:<22} : {n_g:>5,}  ({pct(n_g, len(rm_sty))} of removed)  "
                 f"({pct(n_g, TOTAL)} of total)")
        for src in ["SEMMEDDB","CTD","SEMMEDDB|CTD"]:
            ns = (rm_sty[rm_sty["semantic_type"].isin(gstys)]["source"]==src).sum()
            if ns > 0:
                log.info(f"      {src:<22} : {ns:,}")
    log.info(f"")
    log_counts(log, df_f2, TOTAL, "After STY filter")
    log.info(f"")
    log.info(f"  Null STY entities retained: {df_f2['semantic_type'].isna().sum():,}  "
             f"({pct(df_f2['semantic_type'].isna().sum(), len(df_f2))} of kept)")

    rm_sty.to_csv(LEX_DIR / "removed_by_sty.csv", index=False)
    df_f2.to_csv(INT_DIR / "18_after_sty_filter.csv", index=False)
    log.info(f"  Saved: intermediary/18_after_sty_filter.csv  ({len(df_f2):,} rows)")
    log.info(f"  Saved: lexicon/removed_by_sty.csv  ({len(rm_sty):,} rows)")

    # ══════════════════════════════════════════════════════════════════════════
    # FILTER 3 — PAR:CHD RATIO FILTER
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("FILTER 3 — PAR:CHD RATIO FILTER")
    log.info("=" * 70)
    log.info(f"  Formula  : par_chd_ratio = umls_par_count / (umls_par_count + umls_chd_count)  [0=root, 1=leaf]")
    log.info(f"  Threshold: {PAR_CHD_THRESHOLD}")
    log.info(f"  Rule     : REMOVE if 0 < ratio < {PAR_CHD_THRESHOLD}")
    log.info(f"           : KEEP   if ratio >= {PAR_CHD_THRESHOLD}")
    log.info(f"           : KEEP   if par==0 AND chd==0 (no MRREL data)")
    log.info(f"  Failure mode: entities with no MRREL data cannot be evaluated.")
    log.info(f"    Retained to maximise recall — excluding them would bias against")
    log.info(f"    newer/less-studied RFs underrepresented in UMLS hierarchy.")

    has_mrrel2 = (df_f2["umls_par_count"]>0)|(df_f2["umls_chd_count"]>0)
    no_mrrel2  = ~has_mrrel2
    log.info(f"")
    log.info(f"  MRREL coverage (post-filter-1 and -2):")
    log.info(f"    Has MRREL data           : {has_mrrel2.sum():>7,}  "
             f"({pct(has_mrrel2.sum(), len(df_f2))} of current pool)")
    log.info(f"    No MRREL data (retained) : {no_mrrel2.sum():>7,}  "
             f"({pct(no_mrrel2.sum(), len(df_f2))} of current pool)")
    for src in ["SEMMEDDB","CTD","SEMMEDDB|CTD"]:
        src_m  = df_f2["source"] == src
        n_has  = (src_m & has_mrrel2).sum()
        n_none = (src_m & no_mrrel2).sum()
        n_tot  = src_m.sum()
        log.info(f"    {src:<22} has={n_has:,}/{n_tot:,}  "
                 f"no_mrrel={n_none:,}/{n_tot:,}")

    log.info(f"")
    log.info(f"  Par:chd ratio distribution (entities WITH MRREL, n={has_mrrel2.sum():,}):")
    rv = df_f2.loc[has_mrrel2, "par_chd_ratio"].values
    for p in [5, 10, 25, 50, 75, 90, 95]:
        log.info(f"    p{p:02d}: {np.percentile(rv, p):.4f}")

    log.info(f"")
    log.info(f"  Ratio for known noise entities (expected: below {PAR_CHD_THRESHOLD}):")
    for name in ["Disease","Therapeutic procedure","Pharmaceutical Preparations",
                 "Mutation","Obstruction","Inflammation","Syndrome","Complication"]:
        row = df_f2[df_f2["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r = row.iloc[0]
        flag = "→ REMOVED" if 0 < r["par_chd_ratio"] < PAR_CHD_THRESHOLD else "→ KEPT"
        log.info(f"    {name:<40} ratio={r['par_chd_ratio']:.4f}  "
                 f"par={int(r['umls_par_count'])}  "
                 f"chd={int(r['umls_chd_count'])}  {flag}")

    log.info(f"")
    log.info(f"  Ratio for genuine RF entities (expected: above {PAR_CHD_THRESHOLD}):")
    for name in ["Smoking","Obesity","Hypercholesterolemia","C-reactive protein",
                 "Hyperhomocysteinemia","Sleep Apnea, Obstructive","Diabetes Mellitus"]:
        row = df_f2[df_f2["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r = row.iloc[0]
        flag = "✓ KEPT" if r["par_chd_ratio"] >= PAR_CHD_THRESHOLD else "✗ BORDERLINE"
        if r["par_chd_ratio"] == 0:
            flag = "→ no MRREL — retained"
        log.info(f"    {name:<40} ratio={r['par_chd_ratio']:.4f}  "
                 f"par={int(r['umls_par_count'])}  "
                 f"chd={int(r['umls_chd_count'])}  {flag}")

    ratio_noise = has_mrrel2 & (df_f2["par_chd_ratio"] > 0) & \
                  (df_f2["par_chd_ratio"] < PAR_CHD_THRESHOLD)
    rm_ratio    = df_f2[ratio_noise].copy()
    df_f3       = df_f2[~ratio_noise].copy()

    log.info(f"")
    log_removed(log, rm_ratio, df_f2, f"par:chd ratio < {PAR_CHD_THRESHOLD}")
    log.info(f"")
    log.info(f"  Removed by tier (pre-tier, using composite_score if available):")
    for src in ["SEMMEDDB","CTD","SEMMEDDB|CTD"]:
        n_rem = (rm_ratio["source"]==src).sum()
        n_tot = (df_f2["source"]==src).sum()
        log.info(f"    {src:<22} : {n_rem:>5,}  of {n_tot:>6,}  "
                 f"({pct(n_rem, n_tot)})")
    log.info(f"")
    log.info(f"  Top 20 removed (by semmeddb_pmids):")
    for _, r in rm_ratio.nlargest(20,"semmeddb_pmids").iterrows():
        log.info(f"    {str(r['preferred_name']):<40}  "
                 f"ratio={r['par_chd_ratio']:.3f}  "
                 f"par={int(r['umls_par_count']):>4}  "
                 f"chd={int(r['umls_chd_count']):>5}  "
                 f"src={r['source']}  "
                 f"pmids={int(r['semmeddb_pmids']):>5}")
    log.info(f"")
    log_counts(log, df_f3, TOTAL, "After ratio filter — FINAL FILTERED POOL")
    log_signal_stats(log, df_f3, "filtered candidates")

    rm_ratio.to_csv(LEX_DIR / "removed_by_ratio.csv", index=False)
    df_f3.to_csv(INT_DIR / "19_filtered_candidates.csv", index=False)
    log.info(f"  Saved: intermediary/19_filtered_candidates.csv  ({len(df_f3):,} rows)")
    log.info(f"  Saved: lexicon/removed_by_ratio.csv  ({len(rm_ratio):,} rows)")

    # ── Filter summary ─────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 70)
    log.info("FILTER SUMMARY")
    log.info("=" * 70)
    log.info(f"  Input                    : {TOTAL:>7,}")
    log.info(f"  Removed — CVD anchor     : {len(rm_cvd):>7,}  "
             f"({pct(len(rm_cvd), TOTAL)})")
    log.info(f"  Removed — STY filter     : {len(rm_sty):>7,}  "
             f"({pct(len(rm_sty), TOTAL)})")
    log.info(f"  Removed — ratio filter   : {len(rm_ratio):>7,}  "
             f"({pct(len(rm_ratio), TOTAL)})")
    log.info(f"  Total removed            : {TOTAL-len(df_f3):>7,}  "
             f"({pct(TOTAL-len(df_f3), TOTAL)})")
    log.info(f"  Final filtered pool      : {len(df_f3):>7,}  "
             f"({pct(len(df_f3), TOTAL)})")
    log.info(f"")
    log.info(f"  Final pool by source:")
    for src in ["SEMMEDDB","CTD","SEMMEDDB|CTD"]:
        n = (df_f3["source"]==src).sum()
        log.info(f"    {src:<22} : {n:>7,}  ({pct(n, len(df_f3))} of kept)  "
                 f"({pct(n, TOTAL)} of total)")

    # Stats text
    lines = [
        "=" * 70,
        "S3 — FILTER STATISTICS REPORT",
        f"PAR_CHD_THRESHOLD = {PAR_CHD_THRESHOLD}",
        "=" * 70, "",
        f"Input                    : {TOTAL:,}",
        f"  SEMMEDDB               : {(df['source']=='SEMMEDDB').sum():,}",
        f"  CTD                    : {(df['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD           : {(df['source']=='SEMMEDDB|CTD').sum():,}",
        "",
        f"Filter 1 — CVD anchor    : removed {len(rm_cvd):,}  ({pct(len(rm_cvd),TOTAL)})",
        f"  SEMMEDDB               : {(rm_cvd['source']=='SEMMEDDB').sum():,}",
        f"  CTD                    : {(rm_cvd['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD           : {(rm_cvd['source']=='SEMMEDDB|CTD').sum():,}",
        "",
        f"Filter 2 — STY           : removed {len(rm_sty):,}  ({pct(len(rm_sty),TOTAL)})",
        f"  SEMMEDDB               : {(rm_sty['source']=='SEMMEDDB').sum():,}",
        f"  CTD                    : {(rm_sty['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD           : {(rm_sty['source']=='SEMMEDDB|CTD').sum():,}",
        "",
        f"Filter 3 — ratio         : removed {len(rm_ratio):,}  ({pct(len(rm_ratio),TOTAL)})",
        f"  SEMMEDDB               : {(rm_ratio['source']=='SEMMEDDB').sum():,}",
        f"  CTD                    : {(rm_ratio['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD           : {(rm_ratio['source']=='SEMMEDDB|CTD').sum():,}",
        f"  No MRREL retained      : {no_mrrel2.sum():,}",
        "",
        f"Final filtered pool      : {len(df_f3):,}  ({pct(len(df_f3),TOTAL)})",
        f"  SEMMEDDB               : {(df_f3['source']=='SEMMEDDB').sum():,}",
        f"  CTD                    : {(df_f3['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD           : {(df_f3['source']=='SEMMEDDB|CTD').sum():,}",
    ]
    (ANA_DIR / "S3_filter_stats.txt").write_text(
        "\n".join(lines), encoding="utf-8")
    log.info(f"  Saved: 00_analysis/S3_filter_stats.txt")

    elapsed = (time.time()-t0)/60
    log.info("")
    log.info("=" * 70)
    log.info("S3 COMPLETE")
    log.info(f"  Input                    : {TOTAL:,}")
    log.info(f"  Removed — CVD anchor     : {len(rm_cvd):,}")
    log.info(f"  Removed — STY            : {len(rm_sty):,}")
    log.info(f"  Removed — ratio          : {len(rm_ratio):,}")
    log.info(f"  Final filtered pool      : {len(df_f3):,}")
    log.info(f"  Next step                : S2_visualise_signal_space.py")
    log.info(f"  Elapsed                  : {elapsed:.1f} min")
    log.info("=" * 70)


if __name__ == "__main__":
    main()