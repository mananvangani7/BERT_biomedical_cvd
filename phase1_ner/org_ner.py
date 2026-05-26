#!/usr/bin/env python3
"""
org_ner.py
================================================================================
Entity  : Organism / Species
Env     : CVD_NER_26  (Python 3.10, PyTorch 2.6, transformers 4.57.6)

Models (3 total — 2 BERT + 1 GLiNER):
  M1  OpenMed/OpenMed-NER-SpeciesDetect-PubMed-335M  safetensors  (F1=0.96)
  M2  OpenMed/OpenMed-NER-SpeciesDetect-BioMed-109M  safetensors  (F1=0.73)
  M3  urchade/gliner_mediumv2.1                       GLiNER

Vote threshold: 2 of 3 models must agree.

M3 RATIONALE (no BERT-based species M3):
  No architecturally independent third BERT model trained on a species/organism
  corpus (LINNAEUS or Species-800) was identified on HuggingFace at time of
  pipeline construction (March 2026). drAbreu/bioBERT-NER-BC2GM_corpus was
  rejected because BC2GM is a gene mention corpus — it would inject gene names
  as false votes in the organism pipeline. Organism NER therefore uses a
  2-BERT + GLiNER ensemble with a 2-of-3 vote threshold. This is documented
  in the methods section as a deliberate design decision, not an omission.

TRUNCATION FIX: Full abstract passed; token-aware truncation via offset_mapping.

Input  : BASE/cvd_preprocessed.csv
Output : BASE/results/organism/org_NER_BERT2+GLiNER3_threshold2of3_results.csv
Ckpts  : BASE/checkpoints/org_ner/
Log    : BASE/logs/org_ner.log

Usage:
  conda activate CVD_NER_26
  python org_ner.py
  python org_ner.py --resume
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
RESULTS_DIR = os.path.join(BASE, "results",     "organism")
CKPT_DIR    = os.path.join(BASE, "checkpoints", "org_ner")
LOG_PATH    = os.path.join(BASE, "logs",         "org_ner.log")
UMLS_PATH   = os.path.join(BASE, "umls_lookups", "org_lookup.json")
OUTPUT_CSV  = os.path.join(RESULTS_DIR, "org_NER_BERT2+GLiNER3_threshold2of3_results.csv")

# ── Models ─────────────────────────────────────────────────────────────────
M1 = "OpenMed/OpenMed-NER-SpeciesDetect-PubMed-335M"
M2 = "OpenMed/OpenMed-NER-SpeciesDetect-BioMed-109M"
# No M3 BERT — see rationale in module docstring
GLINER_MODEL  = "urchade/gliner_mediumv2.1"
GLINER_LABELS = ["organism", "species", "bacterium", "virus", "taxon",
                 "pathogen", "animal model", "mouse model"]

ENTITY_TYPE    = "organism"
TOTAL_MODELS   = 3   # 2 BERT + GLiNER
VOTE_THRESHOLD = 2   # 2-of-3

COL_ORDER = (
    list(U.PASSTHROUGH_COLS) + [
        "org_m1_raw", "org_m2_raw", "org_gliner_raw",
        "org_accepted_raw", "org_accepted_normalized",
        "org_confidence_scores",
        "org_umls_cui", "org_umls_canonical",
        "org_negated", "org_vote_distribution",
        "org_total_extracted", "org_total_accepted",
        "offset_failures", "processing_notes",
    ]
)


def process_abstract(row_meta: dict, text: str,
                     m1_ents, m2_ents, gliner_ents,
                     umls_lkp: dict, stats: U.RunningStats) -> dict:
    abbrevs = U.extract_abbreviations(text)
    offset_failures = []

    def clean(raw, idx):
        out = []
        for e in raw:
            ce = U.clean_entity(e, text, idx, ENTITY_TYPE,
                                abbrevs=abbrevs, stats=stats)
            if ce is None: continue
            if not ce.offset_ok:
                offset_failures.append(f"{ce.word}(m{idx})")
                stats.inc("offset_failures")
            out.append(ce)
        return out

    c1 = clean(m1_ents, 0)
    c2 = clean(m2_ents, 1)
    cg = clean(gliner_ents, 2)

    all_cleaned = c1 + c2 + cg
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
        "org_m1_raw":              U.raw_str(m1_ents),
        "org_m2_raw":              U.raw_str(m2_ents),
        "org_gliner_raw":          U.raw_str(gliner_ents),
        "org_accepted_raw":        U.word_str(accepted),
        "org_accepted_normalized": U.word_str(accepted_l2),
        "org_confidence_scores":   U.score_str(accepted_l2),
        "org_umls_cui":            "; ".join(x for x in cui_parts   if x),
        "org_umls_canonical":      "; ".join(x for x in canon_parts if x),
        "org_negated":             "; ".join(negated_list),
        "org_vote_distribution":   U.vote_dist_str(all_scored, TOTAL_MODELS),
        "org_total_extracted":     len(all_scored),
        "org_total_accepted":      len(accepted_l2),
        "offset_failures":         " | ".join(offset_failures),
        "processing_notes":        "",
    }


def main(args):
    for d in [RESULTS_DIR, CKPT_DIR, os.path.dirname(LOG_PATH)]:
        Path(d).mkdir(parents=True, exist_ok=True)

    log = U.setup_logging(LOG_PATH, "org_ner")
    log.info("=" * 70)
    log.info("ORGANISM NER  v4  —  2 BERT + GLiNER, vote 2/3, streaming output")
    log.info(f"  M1 : {M1}")
    log.info(f"  M2 : {M2}")
    log.info(f"  M3 : {GLINER_MODEL}  (GLiNER — no BERT-based species M3 available)")
    log.info(f"  TOTAL_MODELS={TOTAL_MODELS}, VOTE_THRESHOLD={VOTE_THRESHOLD}")
    log.info(f"  Output CSV (live): {OUTPUT_CSV}")
    log.info("=" * 70)
    U.print_device_info(log)
    device = U.get_device()

    df       = U.load_corpus(INPUT_PATH, log)
    umls_lkp = U.load_umls_lookup(UMLS_PATH, log)

    log.info("Loading models …")
    m1     = U.load_ner_pipeline(M1, device, log)
    m2     = U.load_ner_pipeline(M2, device, log)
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
                           desc="org_ner", unit="abstract"):
            pmid = str(row["PMID"])
            if pmid in done_pmids:
                continue

            text     = str(row.get("Abstract", ""))
            row_meta = {c: str(row.get(c, "")) for c in U.PASSTHROUGH_COLS}

            m1_ents     = U.run_ner_pipeline(m1,     text, log)
            m2_ents     = U.run_ner_pipeline(m2,     text, log)
            gliner_ents = U.run_gliner(gliner, text, GLINER_LABELS, log)

            out = process_abstract(row_meta, text, m1_ents, m2_ents,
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
    log.info("org_ner.py COMPLETE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Organism NER — CVD Phase 1 v4")
    p.add_argument("--resume", action="store_true",
                   help="Resume from existing checkpoints, append to existing CSV")
    main(p.parse_args())
