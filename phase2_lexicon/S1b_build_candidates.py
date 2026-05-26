#!/usr/bin/env python3
"""
S1b_build_candidates.py
================================================================================
CVD Risk Factor Pipeline — run_final_5
SCRIPT 1b OF 4

FIXES IN THIS VERSION
---------------------
Fix 1 — CTD CUI detection (_parse_ctd)
  CTD chemical IDs like "C001234" were incorrectly treated as UMLS CUIs.
  UMLS CUIs are exactly 8 chars: C + 7 digits.
  Added len(orig_id)==8 check to distinguish real UMLS CUIs from CTD IDs.

Fix 2 — STY backfill (step_F)
  After the initial cui_to_sty lookup, any remaining null semantic_type
  is filled by a targeted second pass through MRSTY.RRF.
  Every valid UMLS CUI has a MRSTY entry — null after first pass means
  either a CTD internal ID (not in UMLS) or a deprecated/retired CUI.

Fix 3 — Ratio formula (step_G)
  umls_specificity = par / (par + chd)   [0=root, 1=leaf]
  This formula was already correct in step_G. No change needed there.
  The S3 filter uses par/(par+chd) as the threshold signal.
================================================================================
"""

import csv
import gzip
import logging
import multiprocessing as mp
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd

# RF-6.3: NLTK English stopword list
try:
    from nltk.corpus import stopwords as _sw
    STOP_WORDS = set(_sw.words("english"))
except LookupError:
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords as _sw
    STOP_WORDS = set(_sw.words("english"))

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE        = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
MESH_XML    = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/mesh/desc2025.xml")
MRCONSO     = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRCONSO.RRF")
MRREL       = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRREL.RRF")
MRSTY       = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRSTY.RRF")
PRED_FILE   = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED/semmedVER43_2024_R_PREDICATION.23327.csv")
CTD_CHEM    = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/ctd/CTD_curated_chemicals_diseases.tsv.gz")
CTD_GENE    = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/ctd/CTD_curated_genes_diseases.tsv.gz")

INT_DIR     = BASE / "intermediary"
ANA_DIR     = BASE / "00_analysis"
LOG_DIR     = BASE / "logs"
for d in (INT_DIR, ANA_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

TARGET_PREDS  = {"CAUSES", "PREDISPOSES"}
NWORKERS      = min(mp.cpu_count(), 8)


def setup_log():
    log_path = LOG_DIR / "S1b_build_candidates.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("S1b")
    log.setLevel(logging.DEBUG)
    if not log.handlers:
        for h in (logging.StreamHandler(),
                  logging.FileHandler(log_path, mode="w", encoding="utf-8")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log

def pct(n, d):
    return f"{100*n/d:.2f}%" if d else "N/A"

def log_counts(log, label, df, key_col=None):
    log.info(f"  [{label}]")
    log.info(f"    Rows            : {len(df):,}")
    if key_col and key_col in df.columns:
        log.info(f"    Unique {key_col:<12}: {df[key_col].nunique():,}")
        zero = (df[key_col] == 0).sum() if pd.api.types.is_numeric_dtype(df[key_col]) else 0
        if zero:
            log.info(f"    Zero {key_col:<14}: {zero:,}  ({pct(zero, len(df))})")


def step_A_cvd_anchor(log):
    log.info("=" * 60)
    log.info("STEP A — Building CVD anchor (MeSH C14 → UMLS CUIs)")
    t0 = time.time()

    tree = ET.parse(MESH_XML)
    root = tree.getroot()
    c14_mesh_ids = set()
    c14_names    = {}
    for desc in root.findall("DescriptorRecord"):
        tns = [t.text for t in desc.findall(".//TreeNumber") if t.text]
        if any(tn.startswith("C14") for tn in tns):
            mid  = desc.findtext("DescriptorUI", "").strip()
            name = desc.findtext("DescriptorName/String", "").strip()
            if mid:
                c14_mesh_ids.add(mid)
                c14_names[mid] = name

    log.info(f"  C14 MeSH descriptors found : {len(c14_mesh_ids):,}")

    rows_mesh = [{"mesh_id": mid, "mesh_name": c14_names.get(mid, "")}
                 for mid in sorted(c14_mesh_ids)]
    pd.DataFrame(rows_mesh).to_csv(INT_DIR / "02_cvd_anchor_mesh_ids.csv", index=False)
    log.info(f"  Saved: 02_cvd_anchor_mesh_ids.csv  ({len(rows_mesh):,} rows)")

    mesh_to_cui  = {}
    mesh_to_cuis = defaultdict(set)
    c14_cuis     = set()

    with open(MRCONSO, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("|")
            if len(p) < 15:
                continue
            if p[1] != "ENG" or p[11] != "MSH":
                continue
            code = p[13].strip()
            if code not in c14_mesh_ids:
                continue
            cui = p[0].strip()
            c14_cuis.add(cui)
            mesh_to_cuis[code].add(cui)
            if code not in mesh_to_cui:
                mesh_to_cui[code] = cui

    unmapped = c14_mesh_ids - set(mesh_to_cui.keys())
    log.info(f"  C14 IDs mapped to CUI      : {len(mesh_to_cui):,}  "
             f"({pct(len(mesh_to_cui), len(c14_mesh_ids))})")
    log.info(f"  C14 IDs NOT mapped         : {len(unmapped):,}")
    log.info(f"  Unique C14 CUIs            : {len(c14_cuis):,}")

    rows_cui = [
        {"mesh_id": mid, "cui": cui, "mesh_name": c14_names.get(mid, "")}
        for mid in sorted(c14_mesh_ids)
        for cui in sorted(mesh_to_cuis.get(mid, set()))
    ]
    pd.DataFrame(rows_cui).to_csv(INT_DIR / "03_cvd_anchor_cuis.csv", index=False)
    log.info(f"  Saved: 03_cvd_anchor_cuis.csv  ({len(rows_cui):,} rows — one per CUI)")

    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return c14_mesh_ids, c14_cuis, mesh_to_cui


def step_B_normalisation_maps(log):
    log.info("=" * 60)
    log.info("STEP B — Building normalisation maps from MRCONSO")
    log.info("  RF-6.1  TTY=PF only (VO dropped)")
    log.info(f"  RF-6.2  Length filter: len <= 3 chars skipped")
    log.info(f"  RF-6.3  NLTK stopword filter ({len(STOP_WORDS)} words)")
    log.info("  RF-6.4  Original casing preserved")
    t0 = time.time()

    mesh_d_to_cui = {}
    ncbi_to_cui   = {}
    cui_to_name   = {}
    cui_to_syns   = defaultdict(set)

    total = pf_rows = vo_rows = suppressed_skipped = 0

    with open(MRCONSO, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 15:
                continue

            cui     = p[0].strip()
            tty     = p[4].strip()
            sab     = p[11].strip()
            code    = p[13].strip()
            string  = p[14].strip()
            suppress= p[16].strip() if len(p) > 16 else ""

            # Capture both D-prefix (Descriptors) and C-prefix (Supplementary
            # Concept Records) MeSH codes — CTD uses both formats for chemicals
            if sab == "MSH" and (code.startswith("D") or code.startswith("C")):
                if code not in mesh_d_to_cui:
                    mesh_d_to_cui[code] = cui
            if sab == "NCBI" and code.isdigit():
                if code not in ncbi_to_cui:
                    ncbi_to_cui[code] = cui

            if suppress != "N":
                suppressed_skipped += 1
                continue

            # RF-6.1: PF only — VO dropped.
            # VO (Variant Of) terms are UMLS alias/alternate forms, frequently
            # abbreviations or truncated jargon. PF is the canonical Preferred
            # Form, stable and citable. Dropping VO increases surface-form
            # precision; minor recall loss is acceptable given T1/T2 filtering.
            if tty != "PF":
                continue

            if tty == "PF" and cui not in cui_to_name:
                cui_to_name[cui] = string
                pf_rows += 1

            # RF-6.2: length filter — skip synonyms with <= 3 chars.
            # Single/double-char UMLS strings (e.g. "P" for proline, "Ca" for
            # calcium, "NO" for nitric oxide) cause massive false-positive
            # matches in free text. Three-char strings (Roman numerals, lab
            # codes) are equally unreliable.
            if len(string) <= 3:
                continue

            # RF-6.3: NLTK English stopword filter.
            # UMLS PF terms occasionally include common English words
            # ("all", "in", "present", "lead") that match everywhere in
            # clinical text. Applied after length filter.
            if string.lower() in STOP_WORDS:
                continue

            # RF-6.4: preserve original casing (no .lower()).
            # Stored as-is from UMLS so downstream NER training captures
            # surface variation. S5 automaton still scans lowercased text
            # (matching is case-insensitive) but matched_form in JSONL
            # records the original casing.
            cui_to_syns[cui].add(string)

            if total % 2_000_000 == 0:
                log.info(f"  {total/1e6:.0f}M rows | "
                         f"{len(mesh_d_to_cui):,} MSH | "
                         f"{len(ncbi_to_cui):,} NCBI | "
                         f"{len(cui_to_syns):,} CUIs with syns")

    for cui, name in cui_to_name.items():
        if len(name) > 3 and name.lower() not in STOP_WORDS:
            cui_to_syns[cui].add(name)   # RF-6.4: original casing

    log.info(f"  Total MRCONSO rows         : {total:,}")
    log.info(f"  SUPPRESS!=N skipped        : {suppressed_skipped:,}  "
             f"({pct(suppressed_skipped, total)})")
    log.info(f"  PF rows kept               : {pf_rows:,}  (VO dropped — RF-6.1)")
    log.info(f"  Unique CUIs with name      : {len(cui_to_name):,}")
    log.info(f"  Unique CUIs with synonyms  : {len(cui_to_syns):,}")
    log.info(f"  MSH D-ID → CUI map size    : {len(mesh_d_to_cui):,}")
    log.info(f"  NCBI int → CUI map size    : {len(ncbi_to_cui):,}")

    pd.DataFrame([{"mesh_d_id": k, "cui": v}
                  for k, v in sorted(mesh_d_to_cui.items())
                  ]).to_csv(INT_DIR / "04_mesh_d_to_cui_map.csv", index=False)
    pd.DataFrame([{"ncbi_gene_id": k, "cui": v}
                  for k, v in sorted(ncbi_to_cui.items())
                  ]).to_csv(INT_DIR / "05_ncbi_gene_to_cui_map.csv", index=False)

    log.info(f"  Saved: 04_mesh_d_to_cui_map.csv  ({len(mesh_d_to_cui):,} rows)")
    log.info(f"  Saved: 05_ncbi_gene_to_cui_map.csv  ({len(ncbi_to_cui):,} rows)")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return mesh_d_to_cui, ncbi_to_cui, cui_to_name, dict(cui_to_syns)


def step_B2_sty_map(log):
    log.info("=" * 60)
    log.info("STEP B2 — Building semantic type map from MRSTY")
    t0 = time.time()

    cui_to_sty = {}
    total = 0
    with open(MRSTY, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 4:
                continue
            cui = p[0].strip()
            sty = p[3].strip()
            if cui not in cui_to_sty:
                cui_to_sty[cui] = sty

    log.info(f"  MRSTY rows         : {total:,}")
    log.info(f"  Unique CUIs with STY: {len(cui_to_sty):,}")
    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return cui_to_sty


def step_C_semmed(log, c14_cuis):
    log.info("=" * 60)
    log.info("STEP C — Extracting SemMedDB candidates")
    log.info(f"  Predicates: CAUSES + PREDISPOSES only")
    log.info(f"  C14 CUI anchor set size: {len(c14_cuis):,}  (top-level + all MRREL descendants)")
    t0 = time.time()

    before      = defaultdict(lambda: {"pmids": set(), "obj_cuis": set()})
    after       = defaultdict(lambda: {"pmids": set(), "obj_cuis": set()})
    semmed_names = {}

    total = target_rows = anchored_rows = parse_errors = 0
    pipe_cleaned = non_cui_skip = 0

    with open(PRED_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            total += 1
            try:
                row = next(csv.reader([line]))
            except Exception:
                parse_errors += 1
                continue
            if len(row) < 10:
                parse_errors += 1
                continue

            pred = row[3].strip().strip('"')
            if pred not in TARGET_PREDS:
                continue
            target_rows += 1

            subj_cui_raw = row[4].strip().strip('"')
            if '|' in subj_cui_raw:
                subj_cui = subj_cui_raw.split('|')[0].strip()
                pipe_cleaned += 1
            else:
                subj_cui = subj_cui_raw

            if not subj_cui.startswith('C'):
                non_cui_skip += 1
                continue

            subj_name = row[5].strip().strip('"') if len(row) > 5 else ""
            obj_cui   = row[8].strip().strip('"')
            pmid      = row[2].strip().strip('"')

            if not subj_cui or not pmid:
                continue

            if subj_cui not in semmed_names and subj_name:
                semmed_names[subj_cui] = subj_name

            before[subj_cui]["pmids"].add(pmid)
            before[subj_cui]["obj_cuis"].add(obj_cui)

            if obj_cui not in c14_cuis:
                continue
            anchored_rows += 1

            after[subj_cui]["pmids"].add(pmid)
            after[subj_cui]["obj_cuis"].add(obj_cui)

            if total % 10_000_000 == 0:
                log.info(f"  {total/1e6:.0f}M rows | "
                         f"{target_rows:,} target | "
                         f"{anchored_rows:,} anchored | "
                         f"{len(after):,} unique subj CUIs (anchored)")

    log.info(f"  Total rows scanned         : {total:,}")
    log.info(f"  Target predicate rows      : {target_rows:,}  ({pct(target_rows, total)})")
    log.info(f"  Pipe-suffix CUIs cleaned   : {pipe_cleaned:,}")
    log.info(f"  Non-CUI subjects skipped   : {non_cui_skip:,}")
    log.info(f"  Anchored rows (C14 object) : {anchored_rows:,}  ({pct(anchored_rows, target_rows)})")
    log.info(f"  Unique CUIs BEFORE anchor  : {len(before):,}")
    log.info(f"  Unique CUIs AFTER anchor   : {len(after):,}")
    log.info(f"  CUIs lost by anchor filter : {len(before)-len(after):,}  "
             f"({pct(len(before)-len(after), len(before))})")
    log.info(f"  SemMedDB names collected   : {len(semmed_names):,}")
    log.info(f"  Parse errors               : {parse_errors:,}")

    rows_before = [{"cui": cui, "semmeddb_pmids": len(d["pmids"]),
                    "semmeddb_n_diseases": len(d["obj_cuis"])}
                   for cui, d in before.items()]
    df_before = pd.DataFrame(rows_before).sort_values(
        "semmeddb_pmids", ascending=False).reset_index(drop=True)
    df_before.to_csv(INT_DIR / "06_semmed_before_anchor.csv", index=False)
    log.info(f"  Saved: 06_semmed_before_anchor.csv  ({len(df_before):,} rows)")

    rows_after = [{"cui": cui, "semmeddb_pmids": len(d["pmids"]),
                   "semmeddb_n_diseases": len(d["obj_cuis"])}
                  for cui, d in after.items()]
    df_after = pd.DataFrame(rows_after).sort_values(
        "semmeddb_pmids", ascending=False).reset_index(drop=True)
    df_after.to_csv(INT_DIR / "07_semmed_after_anchor.csv", index=False)
    log.info(f"  Saved: 07_semmed_after_anchor.csv  ({len(df_after):,} rows)")

    log.info(f"  SemMedDB signal stats (after anchor):")
    log.info(f"    pmids>=1  : {(df_after['semmeddb_pmids']>=1).sum():,}")
    log.info(f"    pmids>=10 : {(df_after['semmeddb_pmids']>=10).sum():,}")
    log.info(f"    pmids>=50 : {(df_after['semmeddb_pmids']>=50).sum():,}")
    log.info(f"    n_diseases=1  : {(df_after['semmeddb_n_diseases']==1).sum():,}")
    log.info(f"    n_diseases>=3 : {(df_after['semmeddb_n_diseases']>=3).sum():,}")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return df_after, semmed_names


def _parse_ctd(path, name_col, id_col, dis_id_col, direct_ev_col,
               pmids_col, entity_type, c14_mesh_ids, id_to_cui, log):
    raw_rows    = []
    normed_rows = []
    agg = defaultdict(lambda: {"pmids": set(), "diseases": set(),
                                "name": "", "etype": entity_type, "orig_id": ""})

    total = comment = mm_all = not_c14 = no_pmid = unmapped = already_cui = 0
    mm_ids_all = set()

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("!"):
                comment += 1
                continue
            total += 1
            cols = stripped.split("\t")
            if len(cols) <= max(name_col, id_col, dis_id_col, direct_ev_col):
                continue

            ev = cols[direct_ev_col].strip().lower()
            if "marker/mechanism" not in ev:
                continue

            mm_all += 1
            orig_id   = cols[id_col].strip()
            mm_ids_all.add(orig_id)
            name      = cols[name_col].strip()
            raw_dis   = cols[dis_id_col].strip().replace("MESH:", "").strip()
            pmids_str = cols[pmids_col].strip() if pmids_col < len(cols) else ""
            pmid_list = [p.strip() for p in pmids_str.split("|") if p.strip()]

            if raw_dis not in c14_mesh_ids:
                not_c14 += 1
                continue
            if not pmid_list:
                no_pmid += 1
                continue

            raw_rows.append({"orig_id": orig_id, "name": name,
                             "entity_type": entity_type,
                             "dis_mesh_id": raw_dis,
                             "n_pmids": len(pmid_list)})

            # ID type detection:
            # UMLS CUI   = C + exactly 7 digits = 8 chars (e.g. C0001353)
            # MeSH SCR   = C + exactly 6 digits = 7 chars (e.g. C001353)
            # MeSH Desc  = D + digits            (e.g. D000001)
            # All non-UMLS IDs → look up via id_to_cui (MRCONSO SAB=MSH/NCBI)
            # step_B now captures BOTH D-prefix and C-prefix MeSH codes
            if (orig_id.startswith("C") and
                    len(orig_id) == 8 and
                    orig_id[1:].isdigit()):
                # Real UMLS CUI — use directly, guaranteed in MRSTY
                cui = orig_id
                already_cui += 1
            else:
                # MeSH SCR (C+6d), MeSH Descriptor (D-prefix), NCBI gene
                # All now mapped via step_B mesh_d_to_cui or ncbi_to_cui
                cui = id_to_cui.get(orig_id, "")
                if not cui:
                    unmapped += 1

            normed_rows.append({"orig_id": orig_id, "cui": cui,
                                 "name": name, "entity_type": entity_type,
                                 "dis_mesh_id": raw_dis,
                                 "n_pmids": len(pmid_list)})

            if cui:
                d = agg[cui]
                d["pmids"].update(pmid_list)
                d["diseases"].add(raw_dis)
                if not d["name"]:
                    d["name"] = name
                    d["orig_id"] = orig_id

    log.info(f"    Total data rows                  : {total:,}")
    log.info(f"    -- BEFORE C14 anchor")
    log.info(f"    marker/mechanism rows (all dis)  : {mm_all:,}")
    log.info(f"    Unique entity IDs (all dis)      : {len(mm_ids_all):,}")
    log.info(f"    -- C14 anchor filter")
    log.info(f"    Dropped - non-C14 disease        : {not_c14:,}  ({pct(not_c14, mm_all)})")
    log.info(f"    -- AFTER C14 anchor")
    log.info(f"    Rows with CVD disease            : {mm_all - not_c14:,}")
    log.info(f"    Dropped - no PMIDs               : {no_pmid:,}")
    log.info(f"    Rows kept (CVD + PMIDs)          : {len(raw_rows):,}")
    log.info(f"    -- CUI normalisation")
    log.info(f"    Already valid UMLS CUI (C+7d)    : {already_cui:,}")
    log.info(f"    (MeSH SCR C+6d & D-prefix → lookup via map)")
    log.info(f"    Mapped via lookup                : {len(raw_rows) - already_cui - unmapped:,}")
    log.info(f"    Unmapped to CUI                  : {unmapped:,}  ({pct(unmapped, len(normed_rows))})")
    log.info(f"    Unique CUIs after mapping        : {len(agg):,}")

    return (pd.DataFrame(raw_rows) if raw_rows else pd.DataFrame(),
            pd.DataFrame(normed_rows) if normed_rows else pd.DataFrame(),
            agg)


def step_D_ctd(log, c14_mesh_ids, mesh_d_to_cui, ncbi_to_cui):
    log.info("=" * 60)
    log.info("STEP D — Extracting CTD candidates")
    log.info("  Rule: marker/mechanism only, must have >=1 PMID, must be C14 disease")
    t0 = time.time()

    log.info("  D1: CTD Chemicals")
    df_chem_raw, df_chem_norm, chem_agg = _parse_ctd(
        CTD_CHEM, name_col=0, id_col=1, dis_id_col=4,
        direct_ev_col=5, pmids_col=6, entity_type="chemical",
        c14_mesh_ids=c14_mesh_ids, id_to_cui=mesh_d_to_cui, log=log)
    df_chem_raw.to_csv(INT_DIR / "08_ctd_chemicals_raw.csv", index=False)
    df_chem_norm.to_csv(INT_DIR / "09_ctd_chemicals_normalised.csv", index=False)
    log.info(f"  Saved: 08_ctd_chemicals_raw.csv  ({len(df_chem_raw):,} rows)")
    log.info(f"  Saved: 09_ctd_chemicals_normalised.csv  ({len(df_chem_norm):,} rows)")

    log.info("  D2: CTD Genes")
    df_gene_raw, df_gene_norm, gene_agg = _parse_ctd(
        CTD_GENE, name_col=0, id_col=1, dis_id_col=3,
        direct_ev_col=4, pmids_col=6, entity_type="gene",
        c14_mesh_ids=c14_mesh_ids, id_to_cui=ncbi_to_cui, log=log)
    df_gene_raw.to_csv(INT_DIR / "10_ctd_genes_raw.csv", index=False)
    df_gene_norm.to_csv(INT_DIR / "11_ctd_genes_normalised.csv", index=False)
    log.info(f"  Saved: 10_ctd_genes_raw.csv  ({len(df_gene_raw):,} rows)")
    log.info(f"  Saved: 11_ctd_genes_normalised.csv  ({len(df_gene_norm):,} rows)")

    log.info("  D3: Merging chemicals + genes by CUI")
    merged_agg = defaultdict(lambda: {"pmids": set(), "diseases": set(),
                                       "name": "", "entity_type": "", "orig_id": ""})
    for agg_src in (chem_agg, gene_agg):
        for cui, d in agg_src.items():
            m = merged_agg[cui]
            m["pmids"].update(d["pmids"])
            m["diseases"].update(d["diseases"])
            if not m["name"]:
                m["name"] = d["name"]
                m["entity_type"] = d.get("etype", d.get("entity_type", ""))
                m["orig_id"] = d["orig_id"]

    rows_ctd = [
        {"cui": cui, "ctd_name": d["name"], "ctd_entity_type": d["entity_type"],
         "ctd_orig_id": d["orig_id"], "ctd_pmids": len(d["pmids"]),
         "ctd_n_diseases": len(d["diseases"])}
        for cui, d in merged_agg.items() if cui
    ]
    ctd_unmapped_count = sum(1 for cui in merged_agg if not cui)

    df_ctd = pd.DataFrame(rows_ctd).sort_values(
        "ctd_pmids", ascending=False).reset_index(drop=True)
    df_ctd.to_csv(INT_DIR / "12_ctd_candidates.csv", index=False)

    log.info(f"  CTD unique CUIs (mapped)   : {len(df_ctd):,}")
    log.info(f"  CTD entities unmapped      : {ctd_unmapped_count:,}")
    log.info(f"  ctd_pmids>=1               : {(df_ctd['ctd_pmids']>=1).sum():,}")
    log.info(f"  ctd_pmids>=10              : {(df_ctd['ctd_pmids']>=10).sum():,}")
    log.info(f"  ctd_pmids>=50              : {(df_ctd['ctd_pmids']>=50).sum():,}")
    log.info(f"  ctd_n_diseases>=2          : {(df_ctd['ctd_n_diseases']>=2).sum():,}")
    log.info(f"  Saved: 12_ctd_candidates.csv  ({len(df_ctd):,} rows)")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return df_ctd


def step_E_merge(log, df_semmed, df_ctd):
    log.info("=" * 60)
    log.info("STEP E — Merging SemMedDB + CTD on CUI")
    t0 = time.time()

    semmed_cuis = set(df_semmed["cui"])
    ctd_cuis    = set(df_ctd["cui"])
    both_cuis   = semmed_cuis & ctd_cuis
    semmed_only = semmed_cuis - ctd_cuis
    ctd_only    = ctd_cuis - semmed_cuis
    total_cuis  = semmed_cuis | ctd_cuis

    log.info(f"  SemMedDB unique CUIs       : {len(semmed_cuis):,}")
    log.info(f"  CTD unique CUIs            : {len(ctd_cuis):,}")
    log.info(f"  In BOTH (overlap)          : {len(both_cuis):,}  ({pct(len(both_cuis), len(total_cuis))})")
    log.info(f"  SemMedDB only              : {len(semmed_only):,}  ({pct(len(semmed_only), len(total_cuis))})")
    log.info(f"  CTD only                   : {len(ctd_only):,}  ({pct(len(ctd_only), len(total_cuis))})")
    log.info(f"  Total unique CUIs          : {len(total_cuis):,}")

    df_merged = pd.merge(df_semmed, df_ctd, on="cui", how="outer")
    df_merged["semmeddb_pmids"]     = df_merged["semmeddb_pmids"].fillna(0).astype(int)
    df_merged["semmeddb_n_diseases"]= df_merged["semmeddb_n_diseases"].fillna(0).astype(int)
    df_merged["ctd_pmids"]          = df_merged["ctd_pmids"].fillna(0).astype(int)
    df_merged["ctd_n_diseases"]     = df_merged["ctd_n_diseases"].fillna(0).astype(int)

    def source_flag(row):
        if row["semmeddb_pmids"] > 0 and row["ctd_pmids"] > 0: return "SEMMEDDB|CTD"
        if row["semmeddb_pmids"] > 0: return "SEMMEDDB"
        return "CTD"
    df_merged["source"] = df_merged.apply(source_flag, axis=1)

    log.info(f"  Source breakdown:")
    for src, cnt in df_merged["source"].value_counts().items():
        log.info(f"    {src:<20} {cnt:,}  ({pct(cnt, len(df_merged))})")

    df_merged = df_merged.sort_values(
        ["semmeddb_pmids", "ctd_pmids"], ascending=False).reset_index(drop=True)
    df_merged.to_csv(INT_DIR / "13_merged_candidates.csv", index=False)
    log.info(f"  Saved: 13_merged_candidates.csv  ({len(df_merged):,} rows)")
    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return df_merged


def step_F_enrich(log, df_merged, cui_to_name, cui_to_syns, cui_to_sty, semmed_names):
    log.info("=" * 60)
    log.info("STEP F — Enriching with preferred names, surface forms, semantic type")
    t0 = time.time()

    df = df_merged.copy()

    df["preferred_name"]   = df["cui"].map(cui_to_name)
    df["semmeddb_name"]    = df["cui"].map(semmed_names)
    df["semantic_type"]    = df["cui"].map(cui_to_sty)
    df["subject_synonyms"] = df["cui"].map(
        lambda c: "|".join(sorted(cui_to_syns.get(c, set()))))
    df["synonym_count"]    = df["subject_synonyms"].apply(
        lambda s: len(s.split("|")) if s else 0)

    no_preferred = df["preferred_name"].isna().sum()
    no_semmed    = df["semmeddb_name"].isna().sum()
    no_sty       = df["semantic_type"].isna().sum()
    no_syns      = (df["synonym_count"] == 0).sum()

    log.info(f"  Total candidates              : {len(df):,}")
    log.info(f"  No UMLS preferred_name        : {no_preferred:,}  ({pct(no_preferred, len(df))})")
    log.info(f"  No SemMedDB name              : {no_semmed:,}  ({pct(no_semmed, len(df))})")
    log.info(f"  No semantic type (first pass) : {no_sty:,}  ({pct(no_sty, len(df))})")
    log.info(f"  No surface forms              : {no_syns:,}  ({pct(no_syns, len(df))})")

    # ── FIX 2: STY BACKFILL ───────────────────────────────────────────────────
    # Some CTD IDs (especially chemicals with non-standard IDs) were not in
    # cui_to_sty because they were passed through as "already CUI" in _parse_ctd
    # but are actually CTD internal IDs, not UMLS CUIs.
    # After Fix 1 (_parse_ctd), fewer will reach here.
    # This backfill catches any remaining null-STY CUIs by scanning MRSTY again.
    if no_sty > 0:
        need_sty = set(df.loc[df["semantic_type"].isna(), "cui"].dropna().astype(str))
        # Only attempt lookup for proper UMLS CUIs (C + 7 digits)
        need_sty_umls = {c for c in need_sty
                         if c.startswith("C") and len(c) == 8 and c[1:].isdigit()}
        need_sty_non  = need_sty - need_sty_umls
        log.info(f"  STY backfill: {len(need_sty_umls):,} valid UMLS CUIs to scan for")
        log.info(f"  STY backfill: {len(need_sty_non):,} non-UMLS IDs (CTD internal — will remain null)")

        backfill = {}
        if need_sty_umls:
            with open(MRSTY, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.rstrip("\n").split("|")
                    if len(p) < 4:
                        continue
                    cui = p[0].strip()
                    if cui not in need_sty_umls:
                        continue
                    sty = p[3].strip()
                    if sty and cui not in backfill:
                        backfill[cui] = sty

            log.info(f"  STY backfill: found {len(backfill):,} / {len(need_sty_umls):,} in MRSTY")
            log.info(f"  STY backfill: {len(need_sty_umls)-len(backfill):,} truly unmapped "
                     f"(deprecated/retired UMLS CUIs)")

            df["semantic_type"] = df.apply(
                lambda r: backfill.get(str(r["cui"]), r["semantic_type"])
                if pd.isna(r["semantic_type"]) else r["semantic_type"],
                axis=1)

        null_after_backfill = df["semantic_type"].isna().sum()
        log.info(f"  No semantic type (after backfill): {null_after_backfill:,}  "
                 f"({pct(null_after_backfill, len(df))})")
        log.info(f"  STY coverage by source:")
        for src in ["SEMMEDDB", "CTD", "SEMMEDDB|CTD"]:
            n_null = ((df["source"]==src) & df["semantic_type"].isna()).sum()
            n_tot  = (df["source"]==src).sum()
            log.info(f"    {src:<22} null={n_null:,}/{n_tot:,}  ({pct(n_null, n_tot)})")

        # Save retired CUIs as intermediary file — these are CUIs from older
        # UMLS releases used by SemMedDB that no longer exist in UMLS 2025AA.
        # Not suppressed — genuinely retired/merged between UMLS versions.
        # They pass through S3 as the documented null-STY failure mode.
        retired = df[df["semantic_type"].isna()][
            ["cui", "preferred_name", "source",
             "semmeddb_pmids", "semmeddb_n_diseases"]
        ].copy()
        retired["reason"] = "CUI not in UMLS 2025AA — retired or merged since SemMedDB 43"
        retired.to_csv(INT_DIR / "14b_retired_cuis.csv", index=False)
        log.info(f"  Saved: 14b_retired_cuis.csv  ({len(retired):,} rows)")
        log.info(f"  Note: retired CUIs pass through pipeline with null STY.")
        log.info(f"        S3 STY filter retains them (null STY failure mode).")
        log.info(f"        They will be annotated IF they have surface forms.")
    # ── END FIX 2 ─────────────────────────────────────────────────────────────

    # fallback: fill preferred_name from CTD, then SemMedDB name
    mask_ctd = df["preferred_name"].isna() & df["ctd_name"].notna()
    df.loc[mask_ctd, "preferred_name"] = df.loc[mask_ctd, "ctd_name"]
    log.info(f"  preferred_name filled from CTD    : {mask_ctd.sum():,}")

    mask_sem = df["preferred_name"].isna() & df["semmeddb_name"].notna()
    df.loc[mask_sem, "preferred_name"] = df.loc[mask_sem, "semmeddb_name"]
    log.info(f"  preferred_name filled from SemMedDB: {mask_sem.sum():,}")

    still_null = df["preferred_name"].isna().sum()
    log.info(f"  preferred_name still null (deprecated CUIs): {still_null:,}")
    log.info(f"  Median synonym count          : {df['synonym_count'].median():.1f}")
    log.info(f"  Max synonym count             : {df['synonym_count'].max():,}")

    df.to_csv(INT_DIR / "14_enriched_candidates.csv", index=False)
    log.info(f"  Saved: 14_enriched_candidates.csv  ({len(df):,} rows)")
    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return df


def step_G_specificity(log, df):
    log.info("=" * 60)
    log.info("STEP G — Computing UMLS specificity from MRREL")
    log.info("  umls_specificity = par / (par + chd)  [0=root, 1=leaf]")
    log.info("  Only PAR and CHD relations used")
    t0 = time.time()

    target_cuis = set(df["cui"].dropna())
    par = defaultdict(int)
    chd = defaultdict(int)

    total = hits = 0
    with open(MRREL, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 5:
                continue
            cui1 = p[0].strip()
            rel  = p[3].strip()
            if cui1 not in target_cuis:
                continue
            hits += 1
            if rel == "PAR":   par[cui1] += 1
            elif rel == "CHD": chd[cui1] += 1

            if total % 5_000_000 == 0:
                log.info(f"  {total/1e6:.0f}M MRREL rows | {hits:,} hits")

    def calc_spec(cui):
        p = par.get(cui, 0)
        c = chd.get(cui, 0)
        # par / (par + chd): 0=root (all children), 1=leaf (all parents)
        return round(p / (p + c), 6) if (p + c) > 0 else 0.0

    df = df.copy()
    df["umls_par_count"]   = df["cui"].map(lambda c: par.get(c, 0))
    df["umls_chd_count"]   = df["cui"].map(lambda c: chd.get(c, 0))
    df["umls_specificity"] = df["cui"].map(calc_spec)

    no_mrrel = ((df["umls_par_count"]==0) & (df["umls_chd_count"]==0)).sum()
    log.info(f"  MRREL rows scanned         : {total:,}")
    log.info(f"  Hits (target CUI)          : {hits:,}")
    log.info(f"  CUIs with no MRREL data    : {no_mrrel:,}  ({pct(no_mrrel, len(df))})")
    log.info(f"  Specificity = 0            : {(df['umls_specificity']==0).sum():,}")
    log.info(f"  Specificity >= 0.3         : {(df['umls_specificity']>=0.3).sum():,}")
    log.info(f"  Specificity >= 0.5         : {(df['umls_specificity']>=0.5).sum():,}")
    log.info(f"  Median specificity         : {df['umls_specificity'].median():.4f}")

    df.to_csv(INT_DIR / "15_enriched_with_specificity.csv", index=False)
    log.info(f"  Saved: 15_enriched_with_specificity.csv  ({len(df):,} rows)")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return df


def step_H_finalise(log, df):
    log.info("=" * 60)
    log.info("STEP H — Finalising: selecting columns, saving final file")
    t0 = time.time()

    FINAL_COLS = [
        "cui", "preferred_name", "semmeddb_name", "ctd_name",
        "semantic_type", "source",
        "semmeddb_pmids", "semmeddb_n_diseases",
        "ctd_pmids", "ctd_n_diseases",
        "ctd_orig_id", "ctd_entity_type",
        "umls_par_count", "umls_chd_count", "umls_specificity",
        "subject_synonyms", "synonym_count",
    ]
    cols     = [c for c in FINAL_COLS if c in df.columns]
    df_final = df[cols].copy()

    log.info(f"  Final columns              : {len(cols)}")
    log.info(f"  Total rows                 : {len(df_final):,}")
    log.info(f"  Columns selected:")
    for c in cols:
        dtype  = str(df_final[c].dtype)
        n_null = df_final[c].isna().sum()
        n_zero = int((df_final[c]==0).sum()) if "int" in dtype or "float" in dtype else ""
        log.info(f"    {c:<30} dtype={dtype:<12} nulls={n_null:<6} zeros={n_zero}")

    log.info(f"  Signal summary:")
    log.info(f"    semmeddb_pmids >= 1      : {(df_final['semmeddb_pmids']>=1).sum():,}")
    log.info(f"    semmeddb_pmids >= 10     : {(df_final['semmeddb_pmids']>=10).sum():,}")
    log.info(f"    semmeddb_pmids >= 50     : {(df_final['semmeddb_pmids']>=50).sum():,}")
    log.info(f"    ctd_pmids >= 1           : {(df_final['ctd_pmids']>=1).sum():,}")
    log.info(f"    ctd_pmids >= 10          : {(df_final['ctd_pmids']>=10).sum():,}")
    log.info(f"    ctd_pmids >= 50          : {(df_final['ctd_pmids']>=50).sum():,}")
    log.info(f"    Both signals >= 1        : "
             f"{((df_final['semmeddb_pmids']>=1)&(df_final['ctd_pmids']>=1)).sum():,}")
    log.info(f"    specificity >= 0.3       : {(df_final['umls_specificity']>=0.3).sum():,}")
    log.info(f"    specificity >= 0.5       : {(df_final['umls_specificity']>=0.5).sum():,}")
    log.info(f"    specificity = 0 (no data): {(df_final['umls_specificity']==0).sum():,}")

    df_final.to_csv(INT_DIR / "16_final_candidates.csv", index=False)
    log.info(f"  Saved: 16_final_candidates.csv  ({len(df_final):,} rows)")
    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return df_final


def write_full_stats(log, df_final, df_semmed, df_ctd, df_merged):
    lines = [
        "=" * 70, "S1b FULL BUILD STATISTICS REPORT", "=" * 70, "",
        f"── SEMMEDDB (after C14 anchor) ──────────────────────────────────",
        f"  Unique CUIs                : {len(df_semmed):,}",
        f"  pmids >= 1                 : {(df_semmed['semmeddb_pmids']>=1).sum():,}",
        f"  pmids >= 10                : {(df_semmed['semmeddb_pmids']>=10).sum():,}",
        f"  pmids >= 50                : {(df_semmed['semmeddb_pmids']>=50).sum():,}",
        f"  Max pmids                  : {df_semmed['semmeddb_pmids'].max():,}",
        f"  Median pmids               : {df_semmed['semmeddb_pmids'].median():.1f}",
        "",
        f"── CTD (after CUI normalisation + C14 anchor) ───────────────────",
        f"  Unique CUIs (mapped)       : {len(df_ctd):,}",
        f"  ctd_pmids >= 1             : {(df_ctd['ctd_pmids']>=1).sum():,}",
        f"  Max ctd_pmids              : {df_ctd['ctd_pmids'].max():,}",
        f"  Median ctd_pmids           : {df_ctd['ctd_pmids'].median():.1f}",
        "",
        f"── MERGED ───────────────────────────────────────────────────────",
        f"  Total unique CUIs          : {len(df_merged):,}",
    ]
    for src, cnt in df_merged["source"].value_counts().items():
        lines.append(f"  {src:<25} {cnt:,}  ({pct(cnt, len(df_merged))})")
    lines += [
        "",
        f"── FINAL ENRICHED FILE (16) ──────────────────────────────────────",
        f"  Total rows                 : {len(df_final):,}",
        f"  No preferred_name          : {df_final['preferred_name'].isna().sum():,}",
        f"  No semantic_type           : {df_final['semantic_type'].isna().sum():,}  (retired CUIs — not in UMLS 2025AA, pass through with null STY)",
        f"  synonym_count = 0          : {(df_final['synonym_count']==0).sum():,}",
        f"  specificity >= 0.3         : {(df_final['umls_specificity']>=0.3).sum():,}",
        f"  specificity >= 0.5         : {(df_final['umls_specificity']>=0.5).sum():,}",
    ]
    with open(ANA_DIR / "S1b_build_stats.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info(f"  Stats written: {ANA_DIR / 'S1b_build_stats.txt'}")


def main():
    log = setup_log()
    t_total = time.time()

    log.info("=" * 70)
    log.info("S1b — Build Candidates  [final_outcome_phase2]")
    log.info("  NORMALISE FIRST — everything to UMLS CUI before anchoring")
    log.info("  RF-6.1  TTY = PF only (VO dropped)")
    log.info("  RF-6.2  Length filter: synonyms with len <= 3 chars skipped")
    log.info(f"  RF-6.3  NLTK stopword filter ({len(STOP_WORDS)} English stopwords)")
    log.info("  RF-6.4  Original casing preserved (no .lower())")
    log.info("  FIX 1: CTD CUI detection — UMLS CUI = C + exactly 7 digits")
    log.info("  FIX 2: STY backfill — second MRSTY scan for null-STY CUIs")
    log.info("=" * 70)

    for f in (MESH_XML, MRCONSO, MRREL, MRSTY, PRED_FILE, CTD_CHEM, CTD_GENE):
        if not f.exists():
            log.error(f"NOT FOUND: {f}")
            raise FileNotFoundError(f)

    c14_mesh_ids, c14_cuis, mesh_to_cui_anchor = step_A_cvd_anchor(log)
    mesh_d_to_cui, ncbi_to_cui, cui_to_name, cui_to_syns = step_B_normalisation_maps(log)
    cui_to_sty  = step_B2_sty_map(log)
    df_semmed, semmed_names = step_C_semmed(log, c14_cuis)
    df_ctd      = step_D_ctd(log, c14_mesh_ids, mesh_d_to_cui, ncbi_to_cui)
    df_merged   = step_E_merge(log, df_semmed, df_ctd)
    df_enriched = step_F_enrich(log, df_merged, cui_to_name, cui_to_syns,
                                cui_to_sty, semmed_names)
    df_spec     = step_G_specificity(log, df_enriched)
    df_final    = step_H_finalise(log, df_spec)

    write_full_stats(log, df_final, df_semmed, df_ctd, df_merged)

    elapsed = (time.time() - t_total) / 60
    log.info("=" * 70)
    log.info("S1b COMPLETE")
    log.info(f"  Final candidate file: {INT_DIR}/16_final_candidates.csv")
    log.info(f"  Total unique CUIs   : {len(df_final):,}")
    log.info(f"  No semantic type    : {df_final['semantic_type'].isna().sum():,}  "
             f"  (retired CUIs not in UMLS 2025AA — see 14b_retired_cuis.csv)")
    log.info(f"  Elapsed             : {elapsed:.1f} min")
    log.info("=" * 70)


if __name__ == "__main__":
    main()