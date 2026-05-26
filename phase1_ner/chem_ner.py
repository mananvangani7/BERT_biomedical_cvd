#!/usr/bin/env python3
"""
chem_ner.py
================================================================================
Entity  : Chemical / Drug
Env     : CVD_NER_26  (Python 3.10, PyTorch 2.6, transformers 4.57.6)

Models (4 total — 3 BERT + 1 GLiNER):
  M1  alvaroalon2/biobert_chemical_ner               pickle (.bin) — loads fine on PyTorch 2.6
  M2  OpenMed/OpenMed-NER-PharmaDetect-BigMed-278M   safetensors
  M3  pruas/BENT-PubMedBERT-NER-Chemical             safetensors  ← replaces d4data
  M4  urchade/gliner_mediumv2.1                      GLiNER

Vote threshold: 2 of 4 models must agree.
Dosage stripping active — stripped dosage stored in chem_dosage_metadata.

TRUNCATION FIX: Full abstract passed with truncation=True, max_length=512.

Input  : BASE/cvd_preprocessed.csv
Output : BASE/results/chemical/chem_NER_BERT3+GLiNER4_threshold2of4_results.csv
Ckpts  : BASE/checkpoints/chem_ner/
Log    : BASE/logs/chem_ner.log

Usage:
  conda activate CVD_NER_26
  python chem_ner.py
  python chem_ner.py --resume
================================================================================
"""

import os, sys, argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ner_utils_v4 as U

# ── Paths ──────────────────────────────────────────────────────────────────
INPUT_PATH  = "/home/satyartha.p/Manan/CVD_BERT_phase1/cvd_preprocessed.csv"
BASE        = "/home/satyartha.p/Manan/CVD_BERT_phase1"
RESULTS_DIR = os.path.join(BASE, "results",     "chemical")
CKPT_DIR    = os.path.join(BASE, "checkpoints", "chem_ner")
LOG_PATH    = os.path.join(BASE, "logs",         "chem_ner.log")
UMLS_PATH   = os.path.join(BASE, "umls_lookups", "chem_lookup.json")
OUTPUT_CSV  = os.path.join(RESULTS_DIR, "chem_NER_BERT3+GLiNER4_threshold2of4_results.csv")

# ── Models ─────────────────────────────────────────────────────────────────
M1 = "alvaroalon2/biobert_chemical_ner"
M2 = "OpenMed/OpenMed-NER-PharmaDetect-BigMed-278M"
M3 = "pruas/BENT-PubMedBERT-NER-Chemical"          # BC5CDR + CHEMDNER fine-tuned PubMedBERT
GLINER_MODEL  = "urchade/gliner_mediumv2.1"
GLINER_LABELS = ["chemical", "drug", "compound", "pharmaceutical", "medication",
                 "inhibitor", "statin", "anticoagulant"]

ENTITY_TYPE    = "chemical"
TOTAL_MODELS   = 4
VOTE_THRESHOLD = 2

COL_ORDER = (
    list(U.PASSTHROUGH_COLS) + [
        "chem_m1_raw", "chem_m2_raw", "chem_m3_raw", "chem_gliner_raw",
        "chem_accepted_raw", "chem_accepted_normalized",
        "chem_confidence_scores", "chem_dosage_metadata",
        "chem_umls_cui", "chem_umls_canonical",
        "chem_negated", "chem_vote_distribution",
        "chem_total_extracted", "chem_total_accepted",
        "offset_failures", "processing_notes",
    ]
)


def process_abstract(row_meta: dict, text: str,
                     m1_ents, m2_ents, m3_ents, gliner_ents,
                     umls_lkp: dict, stats: U.RunningStats) -> dict:
    abbrevs = U.extract_abbreviations(text)
    offset_failures = []

    def clean(raw, idx):
        out = []
        for e in raw:
            # strip_dosage=True: dosage patterns extracted and stored separately
            ce = U.clean_entity(e, text, idx, ENTITY_TYPE,
                                abbrevs=abbrevs, strip_dosage=True, stats=stats)
            if ce is None: continue
            if not ce.offset_ok:
                offset_failures.append(f"{ce.word}(m{idx})")
                stats.inc("offset_failures")
            out.append(ce)
        return out

    c1 = clean(m1_ents, 0); c2 = clean(m2_ents, 1)
    c3 = clean(m3_ents, 2); cg = clean(gliner_ents, 3)

    all_cleaned = c1 + c2 + c3 + cg
    try:
        all_cleaned, negated_list = U.detect_negation(all_cleaned, text)
        stats.inc("negated_entities", len(negated_list))
    except Exception:
        negated_list = []

    clusters             = U.cluster_entities(all_cleaned)
    accepted, all_scored = U.vote_clusters(clusters, TOTAL_MODELS, VOTE_THRESHOLD)
    accepted_l2          = U.layer2_correction(accepted, text, ENTITY_TYPE)

    stats.inc("abstracts_processed")
    if accepted_l2:
        stats.inc("abstracts_with_entities")
        stats.inc("entities_accepted", len(accepted_l2))
    else:
        stats.inc("abstracts_no_entities")

    cui_parts, canon_parts = [], []
    for ent in accepted_l2:
        cui, canon = U.umls_lookup(ent.get("norm_word", ""), umls_lkp,
                                   expanded_word=ent.get("expanded", ""))
        cui_parts.append(f"{ent['word']}={cui}" if cui else "")
        canon_parts.append(f"{ent['word']}={canon}" if canon else "")
        if cui: stats.inc("umls_resolved")
        else:   stats.inc("umls_unresolved")

    return {
        **{c: row_meta.get(c, "") for c in U.PASSTHROUGH_COLS},
        "chem_m1_raw":             U.raw_str(m1_ents),
        "chem_m2_raw":             U.raw_str(m2_ents),
        "chem_m3_raw":             U.raw_str(m3_ents),
        "chem_gliner_raw":         U.raw_str(gliner_ents),
        "chem_accepted_raw":       U.word_str(accepted),
        "chem_accepted_normalized":U.word_str(accepted_l2),
        "chem_confidence_scores":  U.score_str(accepted_l2),
        "chem_dosage_metadata":    U.dosage_str(accepted_l2),
        "chem_umls_cui":           "; ".join(x for x in cui_parts   if x),
        "chem_umls_canonical":     "; ".join(x for x in canon_parts if x),
        "chem_negated":            "; ".join(negated_list),
        "chem_vote_distribution":  U.vote_dist_str(all_scored, TOTAL_MODELS),
        "chem_total_extracted":    len(all_scored),
        "chem_total_accepted":     len(accepted_l2),
        "offset_failures":         " | ".join(offset_failures),
        "processing_notes":        "",
    }


def main(args):
    for d in [RESULTS_DIR, CKPT_DIR, os.path.dirname(LOG_PATH)]:
        Path(d).mkdir(parents=True, exist_ok=True)

    log = U.setup_logging(LOG_PATH, "chem_ner")
    log.info("=" * 70)
    log.info("CHEMICAL NER  v4  —  3 BERT + GLiNER, vote 2/4, streaming output")
    log.info(f"  M1 : {M1}")
    log.info(f"  M2 : {M2}")
    log.info(f"  M3 : {M3}  (replaces d4data)")
    log.info(f"  M4 : {GLINER_MODEL}")
    log.info("  Dosage stripping: ON")
    log.info(f"  Output CSV (live): {OUTPUT_CSV}")
    log.info("=" * 70)
    U.print_device_info(log)
    device = U.get_device()

    df       = U.load_corpus(INPUT_PATH, log)
    umls_lkp = U.load_umls_lookup(UMLS_PATH, log)

    log.info("Loading models …")
    m1     = U.load_ner_pipeline(M1, device, log)
    m2     = U.load_ner_pipeline(M2, device, log)
    m3     = U.load_ner_pipeline(M3, device, log)
    gliner = U.load_gliner(GLINER_MODEL, log)
    log.info("All models loaded.")

    resuming   = args.resume
    done_pmids = U.load_done_pmids(CKPT_DIR, log) if resuming else set()
    n_skip     = len(done_pmids)
    if resuming:
        log.info(f"Resuming — skipping {n_skip:,} already-processed PMIDs")

    stats    = U.RunningStats()
    ckpt_buf = []
    n_done   = n_skip

    fh, writer = U.open_streaming_csv(OUTPUT_CSV, COL_ORDER, append=resuming)
    log.info(f"Streaming CSV open ({'append' if resuming else 'new'}): {OUTPUT_CSV}")

    try:
        for _, row in tqdm(df.iterrows(), total=len(df),
                           desc="chem_ner", unit="abstract"):
            pmid = str(row["PMID"])
            if pmid in done_pmids:
                continue

            text     = str(row.get("Abstract", ""))
            row_meta = {c: str(row.get(c, "")) for c in U.PASSTHROUGH_COLS}

            m1_ents     = U.run_ner_pipeline(m1,     text, log)
            m2_ents     = U.run_ner_pipeline(m2,     text, log)
            m3_ents     = U.run_ner_pipeline(m3,     text, log)
            gliner_ents = U.run_gliner(gliner, text, GLINER_LABELS, log)

            out = process_abstract(row_meta, text, m1_ents, m2_ents, m3_ents,
                                   gliner_ents, umls_lkp, stats)

            U.write_streaming_row(fh, writer, out, COL_ORDER)
            n_done += 1

            ckpt_buf.append({"PMID": pmid})
            if len(ckpt_buf) >= U.CHECKPOINT_EVERY:
                U.save_checkpoint(ckpt_buf, CKPT_DIR, n_done, log)
                ckpt_buf = []

            if n_done % 10_000 == 0:
                stats.log_summary(log, label=f"{n_done:,} abstracts")

    finally:
        if ckpt_buf:
            U.save_checkpoint(ckpt_buf, CKPT_DIR, n_done, log)
        fh.close()
        log.info(f"Streaming CSV closed: {OUTPUT_CSV}  ({n_done:,} rows written)")

    stats.log_summary(log, label="FINAL")
    try:
        import pandas as _pd
        out_df = _pd.read_csv(OUTPUT_CSV, low_memory=False)
        U.print_random_samples(out_df, ENTITY_TYPE, n=10, log=log)
    except Exception as e:
        log.warning(f"Could not load CSV for sample print: {e}")
    log.info("chem_ner.py COMPLETE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Chemical NER — CVD Phase 1 v4")
    p.add_argument("--resume", action="store_true",
                   help="Resume from existing checkpoints, append to existing CSV")
    main(p.parse_args())
