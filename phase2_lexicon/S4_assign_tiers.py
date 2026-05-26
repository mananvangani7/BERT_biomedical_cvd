#!/usr/bin/env python3
"""
S4_assign_tiers.py
================================================================================
CVD Risk Factor Pipeline — final_outcome_phase2
SCRIPT 4 — TIER ASSIGNMENT

PURPOSE
-------
Assign confidence tiers to the filtered candidate pool (19_filtered_candidates.csv).
Filtering was done in S3 — this script does ONLY tier assignment.

TIER LOGIC
----------
T1 — Multi-source confirmed (fixed, no scoring)
     source == SEMMEDDB|CTD
     Both NLP extraction (SemMedDB) AND human curation (CTD) independently
     found this entity causing CVD. Strongest possible evidence.

T2 — Top quartile single-source (data-driven threshold)
     Scored within source stratum using geometric mean of within-stratum
     percentile ranks on active signals only.
     SEMMEDDB-only: semmeddb_pmids, semmeddb_n_diseases
     CTD-only:      ctd_pmids, ctd_n_diseases
     Top TOP_PCT% → T2

T3 — Bottom (100-TOP_PCT)% single-source
     Weaker evidence. Retained for completeness.

LOGGING FORMAT
--------------
  Every section reports counts in format:
    n  (X% of source)  (X% of total)
  Source = SEMMEDDB / CTD / SEMMEDDB|CTD reported separately throughout.

CONSTANTS
---------
  TOP_PCT = 75  (T2 = top 25%)

OUTPUTS
-------
  lexicon/cvd_rf_lexicon_v6.csv
  lexicon/cvd_rf_lexicon_v6.xlsx   (tabs: all / T1 / T2 / T3)
  lexicon/T1_entities.csv
  lexicon/T2_entities.csv
  lexicon/T3_entities.csv
  00_analysis/S4_tier_stats.txt
  logs/S4_assign_tiers.log

RUNTIME: ~2 min
================================================================================
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

# ══════════════════════════════════════════════════════════════════════════════
TOP_PCT     = 75
SEMMED_SIGS = ["semmeddb_pmids", "semmeddb_n_diseases"]
CTD_SIGS    = ["ctd_pmids",      "ctd_n_diseases"]
# ══════════════════════════════════════════════════════════════════════════════

BASE    = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
DATA_IN = BASE / "intermediary" / "19_filtered_candidates.csv"
LEX_DIR = BASE / "lexicon"
ANA_DIR = BASE / "00_analysis"
LOG_DIR = BASE / "logs"
for d in (LEX_DIR, ANA_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_log():
    lp  = LOG_DIR / "S4_assign_tiers.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("S4")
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
    log.info(f"  {label}:")
    log.info(f"    Total                    : {len(df):>7,}  "
             f"({pct(len(df), total)} of input)")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        n = (df["source"] == src).sum()
        log.info(f"    {src:<22} : {n:>7,}  "
                 f"({pct(n, len(df))} of kept)  "
                 f"({pct(n, total)} of total)")


def log_signal_stats(log, df, label):
    log.info(f"  Signal stats — {label} (n={len(df):,}):")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        sub = df[df["source"] == src]
        if sub.empty:
            continue
        log.info(f"    {src} (n={len(sub):,}):")
        if src in ("SEMMEDDB", "SEMMEDDB|CTD"):
            for sig in SEMMED_SIGS:
                v = pd.to_numeric(sub[sig], errors="coerce").dropna()
                log.info(f"      {sig:<32} "
                         f"median={v.median():.1f}  "
                         f"p75={np.percentile(v,75):.1f}  "
                         f"max={v.max():.0f}")
        if src in ("CTD", "SEMMEDDB|CTD"):
            for sig in CTD_SIGS:
                v = pd.to_numeric(sub[sig], errors="coerce").dropna()
                log.info(f"      {sig:<32} "
                         f"median={v.median():.1f}  "
                         f"p75={np.percentile(v,75):.1f}  "
                         f"max={v.max():.0f}")


def rank_within(pool_df, signals):
    result = pool_df.copy()
    for sig in signals:
        vals = pool_df[sig].values
        result[f"pct_{sig}"] = [
            percentileofscore(vals, v, kind="rank") / 100.0
            for v in vals
        ]
    return result


def geo_mean(row, pct_cols):
    vals = [row[c] for c in pct_cols
            if not np.isnan(row[c]) and row[c] > 0]
    if not vals:
        return 0.0
    return float(np.exp(np.mean(np.log([v + 1e-9 for v in vals]))))


def main():
    log = setup_log()
    t0  = time.time()

    log.info("=" * 70)
    log.info("S4 — Tier Assignment  [final_outcome_phase2]")
    log.info(f"  TOP_PCT        : {TOP_PCT}  (T2 = top {100-TOP_PCT}%)")
    log.info(f"  SEMMEDDB sigs  : {SEMMED_SIGS}")
    log.info(f"  CTD sigs       : {CTD_SIGS}")
    log.info(f"  Input          : {DATA_IN}")
    log.info("=" * 70)

    # ── Load ──────────────────────────────────────────────────────────────────
    log.info("Loading 19_filtered_candidates.csv...")
    df = pd.read_csv(DATA_IN)
    for c in SEMMED_SIGS + CTD_SIGS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["tier"]            = ""
    df["composite_score"] = np.nan
    TOTAL = len(df)

    log.info("=" * 70)
    log.info("INPUT — 19_filtered_candidates.csv (clean pool from S3)")
    log.info("=" * 70)
    log.info(f"  Total                    : {TOTAL:,}")
    for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
        n = (df["source"] == src).sum()
        log.info(f"  {src:<22} : {n:>7,}  ({pct(n, TOTAL)} of total)")
    log_signal_stats(log, df, "filtered candidates")

    # ══════════════════════════════════════════════════════════════════════════
    # T1 — MULTI-SOURCE
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("TIER 1 — MULTI-SOURCE CONFIRMED")
    log.info("=" * 70)
    log.info(f"  Definition: source == SEMMEDDB|CTD")
    log.info(f"  Rationale : independently identified by NLP extraction (SemMedDB)")
    log.info(f"              AND human curation (CTD). No scoring needed.")

    t1_mask = df["source"] == "SEMMEDDB|CTD"
    df.loc[t1_mask, "tier"]            = "T1"
    df.loc[t1_mask, "composite_score"] = np.nan
    log.info(f"  T1 count                 : {t1_mask.sum():>7,}  "
             f"({pct(t1_mask.sum(), TOTAL)} of total)")
    log_signal_stats(log, df[t1_mask], "T1")

    # ══════════════════════════════════════════════════════════════════════════
    # SEMMEDDB STRATUM
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("SEMMEDDB STRATUM SCORING")
    log.info("=" * 70)
    log.info(f"  Signals: {SEMMED_SIGS}")
    log.info(f"  Method : percentile rank each signal within pool,")
    log.info(f"           then geometric mean → composite score")
    log.info(f"  Gate   : composite score >= p{TOP_PCT} → T2, else T3")

    semmed_idx  = df[df["source"] == "SEMMEDDB"].index
    semmed_pool = rank_within(df.loc[semmed_idx], SEMMED_SIGS)
    semmed_pct  = [f"pct_{s}" for s in SEMMED_SIGS]
    semmed_pool["composite_score"] = semmed_pool.apply(
        lambda r: geo_mean(r, semmed_pct), axis=1)
    semmed_thresh = float(np.percentile(
        semmed_pool["composite_score"].values, TOP_PCT))
    semmed_pool["tier"] = semmed_pool["composite_score"].apply(
        lambda s: "T2" if s >= semmed_thresh else "T3")
    df.loc[semmed_idx, "composite_score"] = semmed_pool["composite_score"].values
    df.loc[semmed_idx, "tier"]            = semmed_pool["tier"].values

    n_semmed  = len(semmed_pool)
    t2_semmed = (semmed_pool["tier"] == "T2").sum()
    t3_semmed = (semmed_pool["tier"] == "T3").sum()

    log.info(f"  Pool size                : {n_semmed:>7,}  "
             f"({pct(n_semmed, TOTAL)} of total)")
    log.info(f"  p{TOP_PCT} threshold          : {semmed_thresh:.4f}")
    log.info(f"  T2 (score >= p{TOP_PCT})      : {t2_semmed:>7,}  "
             f"({pct(t2_semmed, n_semmed)} of SemMedDB pool)  "
             f"({pct(t2_semmed, TOTAL)} of total)")
    log.info(f"  T3 (score <  p{TOP_PCT})      : {t3_semmed:>7,}  "
             f"({pct(t3_semmed, n_semmed)} of SemMedDB pool)  "
             f"({pct(t3_semmed, TOTAL)} of total)")
    log.info(f"  Score distribution:")
    for p in [10, 25, 50, 75, 90, 95]:
        log.info(f"    p{p:02d}: "
                 f"{np.percentile(semmed_pool['composite_score'], p):.4f}")
    log_signal_stats(log, semmed_pool[semmed_pool["tier"]=="T2"],
                     "SemMedDB T2")
    log_signal_stats(log, semmed_pool[semmed_pool["tier"]=="T3"],
                     "SemMedDB T3")

    # ══════════════════════════════════════════════════════════════════════════
    # CTD STRATUM
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("CTD STRATUM SCORING")
    log.info("=" * 70)
    log.info(f"  Signals: {CTD_SIGS}")

    ctd_idx  = df[df["source"] == "CTD"].index
    ctd_pool = rank_within(df.loc[ctd_idx], CTD_SIGS)
    ctd_pct  = [f"pct_{s}" for s in CTD_SIGS]
    ctd_pool["composite_score"] = ctd_pool.apply(
        lambda r: geo_mean(r, ctd_pct), axis=1)
    ctd_thresh = float(np.percentile(
        ctd_pool["composite_score"].values, TOP_PCT))
    ctd_pool["tier"] = ctd_pool["composite_score"].apply(
        lambda s: "T2" if s >= ctd_thresh else "T3")
    df.loc[ctd_idx, "composite_score"] = ctd_pool["composite_score"].values
    df.loc[ctd_idx, "tier"]            = ctd_pool["tier"].values

    n_ctd  = len(ctd_pool)
    t2_ctd = (ctd_pool["tier"] == "T2").sum()
    t3_ctd = (ctd_pool["tier"] == "T3").sum()

    log.info(f"  Pool size                : {n_ctd:>7,}  "
             f"({pct(n_ctd, TOTAL)} of total)")
    log.info(f"  p{TOP_PCT} threshold          : {ctd_thresh:.4f}")
    log.info(f"  T2 (score >= p{TOP_PCT})      : {t2_ctd:>7,}  "
             f"({pct(t2_ctd, n_ctd)} of CTD pool)  "
             f"({pct(t2_ctd, TOTAL)} of total)")
    log.info(f"  T3 (score <  p{TOP_PCT})      : {t3_ctd:>7,}  "
             f"({pct(t3_ctd, n_ctd)} of CTD pool)  "
             f"({pct(t3_ctd, TOTAL)} of total)")
    log.info(f"  Score distribution:")
    for p in [10, 25, 50, 75, 90, 95]:
        log.info(f"    p{p:02d}: "
                 f"{np.percentile(ctd_pool['composite_score'], p):.4f}")
    log_signal_stats(log, ctd_pool[ctd_pool["tier"]=="T2"], "CTD T2")
    log_signal_stats(log, ctd_pool[ctd_pool["tier"]=="T3"], "CTD T3")

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL TIER COUNTS
    # ══════════════════════════════════════════════════════════════════════════
    log.info("")
    log.info("=" * 70)
    log.info("TIER ASSIGNMENT RESULTS")
    log.info("=" * 70)
    t1_out = df[df["tier"]=="T1"]
    t2_out = df[df["tier"]=="T2"]
    t3_out = df[df["tier"]=="T3"]

    log.info(f"  T1 (multi-source)        : {len(t1_out):>7,}  "
             f"({pct(len(t1_out), TOTAL)} of total)")
    log.info(f"  T2 (top {100-TOP_PCT}% per stratum)  : {len(t2_out):>7,}  "
             f"({pct(len(t2_out), TOTAL)} of total)")
    log.info(f"    T2 from SemMedDB       : {t2_semmed:>7,}  "
             f"({pct(t2_semmed, TOTAL)} of total)")
    log.info(f"    T2 from CTD            : {t2_ctd:>7,}  "
             f"({pct(t2_ctd, TOTAL)} of total)")
    log.info(f"  T3 (bottom {TOP_PCT}% per stratum) : {len(t3_out):>7,}  "
             f"({pct(len(t3_out), TOTAL)} of total)")
    log.info(f"    T3 from SemMedDB       : {t3_semmed:>7,}  "
             f"({pct(t3_semmed, TOTAL)} of total)")
    log.info(f"    T3 from CTD            : {t3_ctd:>7,}  "
             f"({pct(t3_ctd, TOTAL)} of total)")

    log.info(f"")
    log.info(f"  SemMedDB threshold (p{TOP_PCT}) : {semmed_thresh:.4f}")
    log.info(f"  CTD threshold (p{TOP_PCT})      : {ctd_thresh:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 70)
    log.info("SAVING FILES")
    log.info("=" * 70)

    tier_order = {"T1":0,"T2":1,"T3":2}
    final = df.copy()
    final["_o"] = final["tier"].map(tier_order)
    final = final.sort_values(["_o","composite_score"],
                              ascending=[True,False]).drop(columns=["_o"])
    final = final.reset_index(drop=True)

    t1_csv = final[final["tier"]=="T1"].reset_index(drop=True)
    t2_csv = final[final["tier"]=="T2"].reset_index(drop=True)
    t3_csv = final[final["tier"]=="T3"].reset_index(drop=True)

    final.to_csv(LEX_DIR / "cvd_rf_lexicon_v6.csv", index=False)
    t1_csv.to_csv(LEX_DIR / "T1_entities.csv", index=False)
    t2_csv.to_csv(LEX_DIR / "T2_entities.csv", index=False)
    t3_csv.to_csv(LEX_DIR / "T3_entities.csv", index=False)
    log.info(f"  Saved: lexicon/cvd_rf_lexicon_v6.csv  ({len(final):,} rows)")
    log.info(f"  Saved: lexicon/T1_entities.csv  ({len(t1_csv):,} rows)")
    log.info(f"  Saved: lexicon/T2_entities.csv  ({len(t2_csv):,} rows)")
    log.info(f"  Saved: lexicon/T3_entities.csv  ({len(t3_csv):,} rows)")

    with pd.ExcelWriter(LEX_DIR/"cvd_rf_lexicon_v6.xlsx",
                        engine="openpyxl") as w:
        final.to_excel(w,   sheet_name="all", index=False)
        t1_csv.to_excel(w,  sheet_name="T1",  index=False)
        t2_csv.to_excel(w,  sheet_name="T2",  index=False)
        t3_csv.to_excel(w,  sheet_name="T3",  index=False)
    log.info(f"  Saved: lexicon/cvd_rf_lexicon_v6.xlsx  "
             f"(tabs: all / T1 / T2 / T3)")

    # Stats text
    lines = [
        "=" * 70,
        "S4 — TIER ASSIGNMENT STATISTICS",
        f"TOP_PCT={TOP_PCT}",
        "=" * 70, "",
        f"Input (filtered candidates)  : {TOTAL:,}",
        f"  SEMMEDDB                   : {(df['source']=='SEMMEDDB').sum():,}",
        f"  CTD                        : {(df['source']=='CTD').sum():,}",
        f"  SEMMEDDB|CTD               : {(df['source']=='SEMMEDDB|CTD').sum():,}",
        "",
        f"T1 (multi-source)            : {len(t1_out):,}  ({pct(len(t1_out),TOTAL)})",
        f"T2 total                     : {len(t2_out):,}  ({pct(len(t2_out),TOTAL)})",
        f"  T2 SemMedDB (p{TOP_PCT}={semmed_thresh:.4f}) : {t2_semmed:,}",
        f"  T2 CTD      (p{TOP_PCT}={ctd_thresh:.4f}) : {t2_ctd:,}",
        f"T3 total                     : {len(t3_out):,}  ({pct(len(t3_out),TOTAL)})",
        f"  T3 SemMedDB                : {t3_semmed:,}",
        f"  T3 CTD                     : {t3_ctd:,}",
    ]
    (ANA_DIR/"S4_tier_stats.txt").write_text("\n".join(lines), encoding="utf-8")
    log.info(f"  Saved: 00_analysis/S4_tier_stats.txt")

    elapsed = (time.time()-t0)/60
    log.info("")
    log.info("=" * 70)
    log.info("S4 COMPLETE")
    log.info(f"  T1 : {len(t1_csv):,}")
    log.info(f"  T2 : {len(t2_csv):,}")
    log.info(f"  T3 : {len(t3_csv):,}")
    log.info(f"  Next step : S2_visualise_signal_space.py")
    log.info(f"  Elapsed   : {elapsed:.1f} min")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
