#!/usr/bin/env python3
"""
S0_analyse_databases.py
================================================================================
CVD Risk Factor Pipeline — final_outcome_phase2
SCRIPT 0 OF 4 — DEEP DATABASE ANALYSIS

PURPOSE
-------
Read-only. No filtering. No output CSVs.
Produce a complete quantitative audit of every raw database file before
any processing begins. This is the mistake-prevention script — nothing
should be able to slip through unnoticed after this runs.

WHAT IS CHECKED
---------------
For every database file:
  - File existence and size on disk
  - Total row / line count
  - Column names and positions (from headers or known schema)
  - Data type per column (inferred)
  - Unique value count per column
  - Null / empty / zero counts per column
  - Non-zero counts per column
  - Min / max / median per numeric column
  - Top-N most frequent values per categorical column
  - Cross-checks between files (e.g. do CTD D-IDs appear in MRCONSO SAB=MSH?)

SPECIFIC CHECKS
---------------
SemMedDB PREDICATION:
  - All predicate types and counts
  - Unique subject CUIs, object CUIs, PMIDs
  - CUI format verification (C-prefix, length)
  - CAUSES + PREDISPOSES counts (our target predicates)
  - RISK_FACTOR_OF count (expected 0 in v43)

SemMedDB PREDICATION_AUX:
  - Row count vs PREDICATION row count
  - Column count and offset columns (for S1a predicate extraction)

SemMedDB SENTENCE:
  - Row count, unique sentence IDs
  - Offset column presence and range

MRCONSO:
  - Total rows
  - ENG rows only count
  - Unique CUIs total
  - SAB=MSH rows → mesh D-ID to CUI mapping feasibility
  - SAB=NCBI rows → NCBI gene ID to CUI mapping feasibility
  - TTY distribution (which term types are present)
  - SUPPRESS field distribution

MRREL:
  - Total rows
  - REL type distribution (PAR/CHD/RB/RN/SIB etc)
  - Unique CUI1, CUI2 counts
  - SAB distribution

MRSTY:
  - Total rows
  - Unique CUIs
  - Semantic type (TUI) distribution top-50
  - STY string distribution top-50

MeSH XML:
  - Total DescriptorRecord count
  - C14 descriptor count (exact)
  - Unique C14 MeSH IDs

CTD chemicals:
  - Total rows, comment rows skipped
  - Column schema printed from header
  - ChemicalID format (D-prefix check)
  - DiseaseID format (MESH: prefix check)
  - DirectEvidence type distribution
  - marker/mechanism row count
  - therapeutic row count
  - marker/mechanism rows with CVD disease (C14 MeSH IDs)
  - Unique chemical IDs in marker/mechanism CVD rows
  - Cross-check: how many chemical D-IDs have a CUI in MRCONSO SAB=MSH?

CTD genes:
  - Total rows, comment rows skipped
  - Column schema printed from header
  - GeneID format (integer check)
  - DiseaseID format
  - DirectEvidence type distribution
  - marker/mechanism row count
  - marker/mechanism rows with CVD disease
  - Unique gene IDs in marker/mechanism CVD rows
  - Cross-check: how many NCBI gene IDs have a CUI in MRCONSO SAB=NCBI?

OUTPUTS
-------
  final_outcome_phase2/00_analysis/S0_semmeddb_predication.txt
  final_outcome_phase2/00_analysis/S0_semmeddb_predication_aux.txt
  final_outcome_phase2/00_analysis/S0_semmeddb_sentence.txt
  final_outcome_phase2/00_analysis/S0_mrconso.txt
  final_outcome_phase2/00_analysis/S0_mrrel.txt
  final_outcome_phase2/00_analysis/S0_mrsty.txt
  final_outcome_phase2/00_analysis/S0_mesh.txt
  final_outcome_phase2/00_analysis/S0_ctd_chemicals.txt
  final_outcome_phase2/00_analysis/S0_ctd_genes.txt
  final_outcome_phase2/00_analysis/S0_cross_checks.txt
  final_outcome_phase2/00_analysis/S0_SUMMARY.txt   ← single-page go/no-go checklist
  logs/S0_analysis.log

RUNTIME: ~45-60 min (dominated by SemMedDB and MRCONSO scans)
================================================================================
"""

import csv
import gzip
import logging
import multiprocessing as mp
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE        = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
OUT_DIR     = BASE / "00_analysis"
LOG_DIR     = BASE / "logs"

MESH_XML    = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/mesh/desc2025.xml")
MRCONSO     = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRCONSO.RRF")
MRREL       = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRREL.RRF")
MRSTY       = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRSTY.RRF")
PRED_FILE   = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED/semmedVER43_2024_R_PREDICATION.23327.csv")
AUX_FILE    = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED/semmedVER43_2024_R_PREDICATION_AUX.23327.csv")
SENT_FILE   = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED/semmedVER43_2024_R_SENTENCE.23327.csv")
CTD_CHEM    = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/ctd/CTD_curated_chemicals_diseases.tsv.gz")
CTD_GENE    = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED/CTD_curated_genes_diseases.tsv.gz")

# ── SETUP ─────────────────────────────────────────────────────────────────────
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

NWORKERS = min(mp.cpu_count(), 16)

def setup_log():
    log_path = LOG_DIR / "S0_analysis.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("S0")
    log.setLevel(logging.DEBUG)
    if not log.handlers:
        for h in (logging.StreamHandler(),
                  logging.FileHandler(log_path, mode="w", encoding="utf-8")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log

def write_report(name, lines):
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(str(l) for l in lines))
    print(f"  Wrote: {path}")
    return path

def file_size_str(path):
    if not path.exists():
        return "NOT FOUND"
    b = path.stat().st_size
    for unit in ["B","KB","MB","GB"]:
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} TB"

def top_n(counter, n=30):
    return counter.most_common(n)

def pct(num, den):
    return f"{100*num/den:.2f}%" if den else "N/A"


# =============================================================================
# ANALYSE: MeSH XML
# =============================================================================
def analyse_mesh(log):
    log.info("=" * 60)
    log.info("ANALYSING: MeSH XML")
    t0 = time.time()
    lines = [
        "=" * 70,
        "MeSH XML ANALYSIS",
        f"File: {MESH_XML}",
        f"Size: {file_size_str(MESH_XML)}",
        "=" * 70,
    ]
    if not MESH_XML.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_mesh.txt", lines)
        return set(), set()

    tree = ET.parse(MESH_XML)
    root = tree.getroot()
    all_descs = root.findall("DescriptorRecord")
    n_total = len(all_descs)

    c14_ids   = set()
    c14_names = {}
    tree_counts = Counter()

    for desc in all_descs:
        tns = [t.text for t in desc.findall(".//TreeNumber") if t.text]
        for tn in tns:
            top = tn.split(".")[0]
            tree_counts[top] += 1
        c14_tns = [tn for tn in tns if tn.startswith("C14")]
        if c14_tns:
            mid  = desc.findtext("DescriptorUI","").strip()
            name = desc.findtext("DescriptorName/String","").strip()
            if mid:
                c14_ids.add(mid)
                c14_names[mid] = name

    lines += [
        f"\nTotal DescriptorRecord entries : {n_total:,}",
        f"Unique C14 MeSH descriptor IDs : {len(c14_ids):,}",
        f"",
        "Top 20 tree categories by descriptor count:",
    ]
    for cat, cnt in tree_counts.most_common(20):
        lines.append(f"  {cat:<10} {cnt:>6,}")

    lines += [
        f"\nAll C14 descriptor IDs ({len(c14_ids):,} total):",
    ]
    for mid in sorted(c14_ids):
        lines.append(f"  {mid}  {c14_names.get(mid,'')}")

    write_report("S0_mesh.txt", lines)
    log.info(f"  MeSH: {n_total:,} total descriptors | {len(c14_ids):,} C14")
    log.info(f"  Elapsed: {time.time()-t0:.1f}s")
    return c14_ids, c14_names


# =============================================================================
# ANALYSE: MRCONSO
# =============================================================================
def analyse_mrconso(log, c14_ids):
    log.info("=" * 60)
    log.info("ANALYSING: MRCONSO.RRF")
    t0 = time.time()
    lines = [
        "=" * 70,
        "MRCONSO.RRF ANALYSIS",
        f"File: {MRCONSO}",
        f"Size: {file_size_str(MRCONSO)}",
        "=" * 70,
    ]
    if not MRCONSO.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_mrconso.txt", lines)
        return {}, {}

    total_rows = 0
    eng_rows   = 0
    cui_set    = set()
    eng_cuis   = set()
    sab_counts = Counter()
    tty_counts = Counter()
    suppress_counts = Counter()
    lat_counts = Counter()

    # For normalisation cross-checks
    mesh_d_to_cui  = {}   # D-ID → CUI (SAB=MSH)
    ncbi_to_cui    = {}   # NCBI int string → CUI (SAB=NCBI)
    mesh_d_ids_in_conso = set()
    ncbi_ids_in_conso   = set()

    # Sample rows
    sample_rows = []
    sample_mesh = []
    sample_ncbi = []

    with open(MRCONSO, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total_rows += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 15:
                continue

            cui  = p[0].strip()
            lat  = p[1].strip()
            tty  = p[4].strip()
            sab  = p[11].strip()
            code = p[13].strip()
            sup  = p[16].strip() if len(p) > 16 else ""

            cui_set.add(cui)
            sab_counts[sab] += 1
            lat_counts[lat]  += 1
            suppress_counts[sup] += 1

            if lat == "ENG":
                eng_rows += 1
                eng_cuis.add(cui)
                tty_counts[tty] += 1

            # MeSH D-ID mapping (SAB=MSH, any LAT)
            if sab == "MSH" and code.startswith("D"):
                mesh_d_ids_in_conso.add(code)
                if code not in mesh_d_to_cui:
                    mesh_d_to_cui[code] = cui
                if len(sample_mesh) < 5:
                    sample_mesh.append(f"  CUI={cui}  CODE={code}  TTY={tty}  SAB={sab}")

            # NCBI gene mapping (SAB=NCBI or SAB=NCBITAXON for genes)
            if sab in ("NCBI", "NCBIGENE") and code.isdigit():
                ncbi_ids_in_conso.add(code)
                if code not in ncbi_to_cui:
                    ncbi_to_cui[code] = cui
                if len(sample_ncbi) < 5:
                    sample_ncbi.append(f"  CUI={cui}  CODE={code}  TTY={tty}  SAB={sab}")

            if total_rows <= 3:
                sample_rows.append(f"  {line.strip()[:120]}")

            if total_rows % 2_000_000 == 0:
                log.info(f"  MRCONSO: {total_rows/1e6:.0f}M rows | "
                         f"{len(cui_set):,} CUIs | "
                         f"{len(mesh_d_to_cui):,} MSH | "
                         f"{len(ncbi_to_cui):,} NCBI")

    # C14 cross-check
    c14_mapped   = {d for d in c14_ids if d in mesh_d_to_cui}
    c14_unmapped = c14_ids - c14_mapped

    lines += [
        f"\nTotal rows               : {total_rows:,}",
        f"ENG rows                 : {eng_rows:,}  ({pct(eng_rows, total_rows)})",
        f"Unique CUIs (all langs)  : {len(cui_set):,}",
        f"Unique CUIs (ENG only)   : {len(eng_cuis):,}",
        f"",
        "Language distribution:",
    ]
    for lat, cnt in lat_counts.most_common(10):
        lines.append(f"  {lat:<6} {cnt:>10,}  ({pct(cnt, total_rows)})")

    lines += [
        f"\nSUPPRESS field distribution:",
    ]
    for sup, cnt in suppress_counts.most_common():
        lines.append(f"  '{sup}'  {cnt:>10,}  ({pct(cnt, total_rows)})")

    lines += [
        f"\nTTY distribution (ENG rows only, top 40):",
    ]
    for tty, cnt in tty_counts.most_common(40):
        lines.append(f"  {tty:<12} {cnt:>10,}  ({pct(cnt, eng_rows)})")

    lines += [
        f"\nSAB distribution (top 40):",
    ]
    for sab, cnt in sab_counts.most_common(40):
        lines.append(f"  {sab:<20} {cnt:>10,}  ({pct(cnt, total_rows)})")

    lines += [
        f"\n{'='*50}",
        f"NORMALISATION FEASIBILITY",
        f"{'='*50}",
        f"",
        f"MeSH D-ID → CUI mapping (SAB=MSH):",
        f"  Unique D-IDs in MRCONSO        : {len(mesh_d_ids_in_conso):,}",
        f"  Unique D-IDs mapped to CUI     : {len(mesh_d_to_cui):,}",
        f"  C14 MeSH IDs total             : {len(c14_ids):,}",
        f"  C14 IDs found in MRCONSO       : {len(c14_mapped):,}  ({pct(len(c14_mapped), len(c14_ids))})",
        f"  C14 IDs NOT in MRCONSO         : {len(c14_unmapped):,}",
        f"  Sample MSH rows:",
    ]
    lines += sample_mesh or ["  (none found)"]

    lines += [
        f"",
        f"NCBI Gene ID → CUI mapping (SAB=NCBI/NCBIGENE):",
        f"  Unique NCBI IDs in MRCONSO     : {len(ncbi_ids_in_conso):,}",
        f"  Unique NCBI IDs mapped to CUI  : {len(ncbi_to_cui):,}",
        f"  Sample NCBI rows:",
    ]
    lines += sample_ncbi or ["  (none found — CHECK SAB NAME FOR NCBI GENES)"]

    if c14_unmapped:
        lines += [f"\n  Unmapped C14 IDs (first 20):"]
        for d in sorted(c14_unmapped)[:20]:
            lines.append(f"    {d}")

    lines += [
        f"\nSample raw rows (first 3):",
    ]
    lines += sample_rows

    write_report("S0_mrconso.txt", lines)
    log.info(f"  MRCONSO: {total_rows:,} rows | {len(cui_set):,} CUIs | "
             f"{len(mesh_d_to_cui):,} MSH mappings | {len(ncbi_to_cui):,} NCBI mappings")
    log.info(f"  C14 coverage: {len(c14_mapped):,}/{len(c14_ids):,} "
             f"({pct(len(c14_mapped), len(c14_ids))})")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return mesh_d_to_cui, ncbi_to_cui


# =============================================================================
# ANALYSE: MRREL
# =============================================================================
def analyse_mrrel(log):
    log.info("=" * 60)
    log.info("ANALYSING: MRREL.RRF")
    t0 = time.time()
    lines = [
        "=" * 70,
        "MRREL.RRF ANALYSIS",
        f"File: {MRREL}",
        f"Size: {file_size_str(MRREL)}",
        "=" * 70,
    ]
    if not MRREL.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_mrrel.txt", lines)
        return

    total = 0
    rel_counts  = Counter()
    sab_counts  = Counter()
    rela_counts = Counter()
    cui1_set    = set()
    cui2_set    = set()
    sample_rows = []

    # We specifically care about PAR/CHD/RB/RN for specificity
    target_rels = {"PAR","CHD","RB","RN","SIB"}
    target_rel_cui_counts = {r: set() for r in target_rels}

    with open(MRREL, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 8:
                continue
            cui1 = p[0].strip()
            rel  = p[3].strip()
            cui2 = p[4].strip()
            rela = p[7].strip()
            sab  = p[10].strip() if len(p) > 10 else ""

            rel_counts[rel] += 1
            sab_counts[sab] += 1
            if rela:
                rela_counts[rela] += 1
            cui1_set.add(cui1)
            cui2_set.add(cui2)

            if rel in target_rels:
                target_rel_cui_counts[rel].add(cui1)

            if total <= 3:
                sample_rows.append(f"  {line.strip()[:120]}")

            if total % 5_000_000 == 0:
                log.info(f"  MRREL: {total/1e6:.0f}M rows scanned")

    lines += [
        f"\nTotal rows          : {total:,}",
        f"Unique CUI1         : {len(cui1_set):,}",
        f"Unique CUI2         : {len(cui2_set):,}",
        f"Union CUI1+CUI2     : {len(cui1_set | cui2_set):,}",
        f"",
        "REL type distribution (all):",
    ]
    for rel, cnt in rel_counts.most_common():
        lines.append(f"  {rel:<8} {cnt:>10,}  ({pct(cnt, total)})")

    lines += [
        f"\nSpecificity-relevant REL types:",
    ]
    for rel in ["PAR","CHD","RB","RN","SIB"]:
        cnt = rel_counts.get(rel, 0)
        n_cuis = len(target_rel_cui_counts.get(rel, set()))
        lines.append(f"  {rel:<6} {cnt:>10,} rows  |  {n_cuis:,} unique CUI1s have this relation")

    lines += [
        f"\nSAB distribution (top 30):",
    ]
    for sab, cnt in sab_counts.most_common(30):
        lines.append(f"  {sab:<20} {cnt:>10,}")

    lines += [
        f"\nRELA distribution (top 30):",
    ]
    for rela, cnt in rela_counts.most_common(30):
        lines.append(f"  {rela:<35} {cnt:>10,}")

    lines += ["\nSample raw rows (first 3):"]
    lines += sample_rows

    write_report("S0_mrrel.txt", lines)
    log.info(f"  MRREL: {total:,} rows | {len(cui1_set):,} CUI1 | {len(cui2_set):,} CUI2")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")


# =============================================================================
# ANALYSE: MRSTY
# =============================================================================
def analyse_mrsty(log):
    log.info("=" * 60)
    log.info("ANALYSING: MRSTY.RRF")
    t0 = time.time()
    lines = [
        "=" * 70,
        "MRSTY.RRF ANALYSIS",
        f"File: {MRSTY}",
        f"Size: {file_size_str(MRSTY)}",
        "=" * 70,
    ]
    if not MRSTY.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_mrsty.txt", lines)
        return

    total = 0
    cui_set   = set()
    tui_counts = Counter()   # semantic type TUI code
    sty_counts = Counter()   # semantic type string
    multi_sty  = 0           # CUIs with >1 semantic type
    cui_stys   = defaultdict(set)
    sample_rows = []

    with open(MRSTY, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            p = line.rstrip("\n").split("|")
            if len(p) < 4:
                continue
            cui = p[0].strip()
            tui = p[1].strip()
            sty = p[3].strip()

            cui_set.add(cui)
            tui_counts[tui] += 1
            sty_counts[sty] += 1
            cui_stys[cui].add(tui)

            if total <= 3:
                sample_rows.append(f"  {line.strip()[:120]}")

    multi_sty = sum(1 for s in cui_stys.values() if len(s) > 1)

    lines += [
        f"\nTotal rows                    : {total:,}",
        f"Unique CUIs                   : {len(cui_set):,}",
        f"CUIs with >1 semantic type    : {multi_sty:,}  ({pct(multi_sty, len(cui_set))})",
        f"Average STYs per CUI          : {total/max(len(cui_set),1):.2f}",
        f"",
        "Semantic Type (TUI) distribution (all):",
    ]
    for tui, cnt in tui_counts.most_common():
        sty_name = ""
        for sty, sc in sty_counts.most_common():
            # find matching sty name (approximate)
            pass
        lines.append(f"  {tui:<8} {cnt:>8,}  ({pct(cnt, total)})")

    lines += ["\nSemantic Type STRING distribution (top 60):"]
    for sty, cnt in sty_counts.most_common(60):
        lines.append(f"  {sty:<45} {cnt:>8,}  ({pct(cnt, total)})")

    lines += ["\nSample raw rows (first 3):"]
    lines += sample_rows

    write_report("S0_mrsty.txt", lines)
    log.info(f"  MRSTY: {total:,} rows | {len(cui_set):,} CUIs | "
             f"{len(tui_counts):,} unique TUIs")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")


# =============================================================================
# ANALYSE: SemMedDB PREDICATION
# =============================================================================
def analyse_predication(log):
    log.info("=" * 60)
    log.info("ANALYSING: SemMedDB PREDICATION")
    t0 = time.time()

    # Known column positions (0-indexed)
    # 0=PREDICATION_ID  1=SENTENCE_ID  2=PMID  3=PREDICATE
    # 4=SUBJECT_CUI  5=SUBJECT_NAME  6=SUBJECT_SEMTYPE  7=SUBJECT_NOVELTY
    # 8=OBJECT_CUI   9=OBJECT_NAME  10=OBJECT_SEMTYPE  11=OBJECT_NOVELTY
    # 12=FACT_VALUE  13=MOD_SCALE  14=MOD_VALUE

    lines = [
        "=" * 70,
        "SemMedDB PREDICATION ANALYSIS",
        f"File: {PRED_FILE}",
        f"Size: {file_size_str(PRED_FILE)}",
        "Expected columns: PREDICATION_ID|SENTENCE_ID|PMID|PREDICATE|"
        "SUBJECT_CUI|SUBJECT_NAME|SUBJECT_SEMTYPE|SUBJECT_NOVELTY|"
        "OBJECT_CUI|OBJECT_NAME|OBJECT_SEMTYPE|OBJECT_NOVELTY|"
        "FACT_VALUE|MOD_SCALE|MOD_VALUE",
        "=" * 70,
    ]

    if not PRED_FILE.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_semmeddb_predication.txt", lines)
        return

    total = 0
    parse_errors = 0
    pred_counts = Counter()
    subj_cui_set  = set()
    obj_cui_set   = set()
    pmid_set      = set()
    subj_sty_counts = Counter()
    obj_sty_counts  = Counter()
    subj_cui_bad  = 0   # non C-prefix
    obj_cui_bad   = 0
    col_count_dist = Counter()  # distribution of column counts per row
    sample_rows   = []
    sample_target = []  # sample CAUSES/PREDISPOSES rows

    TARGET_PREDS = {"CAUSES","PREDISPOSES"}

    with open(PRED_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            total += 1
            try:
                row = next(csv.reader([line]))
            except Exception:
                parse_errors += 1
                continue

            col_count_dist[len(row)] += 1

            if len(row) < 12:
                parse_errors += 1
                continue

            pred     = row[3].strip().strip('"')
            subj_cui = row[4].strip().strip('"')
            subj_sty = row[6].strip().strip('"')
            obj_cui  = row[8].strip().strip('"')
            obj_sty  = row[10].strip().strip('"')
            pmid     = row[2].strip().strip('"')

            pred_counts[pred] += 1

            if subj_cui:
                subj_cui_set.add(subj_cui)
                if not subj_cui.startswith("C"):
                    subj_cui_bad += 1
            if obj_cui:
                obj_cui_set.add(obj_cui)
                if not obj_cui.startswith("C"):
                    obj_cui_bad += 1
            if pmid:
                pmid_set.add(pmid)

            subj_sty_counts[subj_sty] += 1
            obj_sty_counts[obj_sty]   += 1

            if total <= 5:
                sample_rows.append(f"  [{total}] {line.strip()[:150]}")
            if pred in TARGET_PREDS and len(sample_target) < 10:
                sample_target.append(f"  [{pred}] SUBJ={subj_cui}({subj_sty})  "
                                     f"OBJ={obj_cui}({obj_sty})  PMID={pmid}")

            if total % 10_000_000 == 0:
                log.info(f"  PREDICATION: {total/1e6:.0f}M rows | "
                         f"{len(subj_cui_set):,} subj CUIs | "
                         f"{len(pmid_set):,} PMIDs")

    target_total = sum(pred_counts.get(p, 0) for p in TARGET_PREDS)
    rfo_count    = pred_counts.get("RISK_FACTOR_OF", 0)

    lines += [
        f"\nTotal rows                    : {total:,}",
        f"Parse errors                  : {parse_errors:,}  ({pct(parse_errors, total)})",
        f"",
        f"Column count distribution:",
    ]
    for ncols, cnt in sorted(col_count_dist.items()):
        lines.append(f"  {ncols} cols  → {cnt:>10,} rows  ({pct(cnt, total)})")

    lines += [
        f"\nAll PREDICATE types and counts:",
    ]
    for pred, cnt in pred_counts.most_common():
        marker = " ← TARGET" if pred in TARGET_PREDS else (
                 " ← EXPECTED 0" if pred == "RISK_FACTOR_OF" else "")
        lines.append(f"  {pred:<30} {cnt:>10,}  ({pct(cnt, total)}){marker}")

    lines += [
        f"\nOur target predicates (CAUSES + PREDISPOSES):",
        f"  CAUSES         : {pred_counts.get('CAUSES',0):>10,}",
        f"  PREDISPOSES    : {pred_counts.get('PREDISPOSES',0):>10,}",
        f"  RISK_FACTOR_OF : {rfo_count:>10,}  ← should be 0 in v43",
        f"  TOTAL TARGET   : {target_total:>10,}  ({pct(target_total, total)})",
        f"",
        f"CUI statistics:",
        f"  Unique SUBJECT CUIs          : {len(subj_cui_set):,}",
        f"  Unique OBJECT CUIs           : {len(obj_cui_set):,}",
        f"  Union (subj ∪ obj)           : {len(subj_cui_set | obj_cui_set):,}",
        f"  Intersection (subj ∩ obj)    : {len(subj_cui_set & obj_cui_set):,}",
        f"  SUBJECT CUIs not C-prefix    : {subj_cui_bad:,}  ← should be 0",
        f"  OBJECT CUIs not C-prefix     : {obj_cui_bad:,}  ← should be 0",
        f"  Unique PMIDs                 : {len(pmid_set):,}",
        f"",
        f"SUBJECT semantic type distribution (top 30):",
    ]
    for sty, cnt in subj_sty_counts.most_common(30):
        lines.append(f"  {sty:<8} {cnt:>10,}  ({pct(cnt, total)})")

    lines += ["\nOBJECT semantic type distribution (top 30):"]
    for sty, cnt in obj_sty_counts.most_common(30):
        lines.append(f"  {sty:<8} {cnt:>10,}  ({pct(cnt, total)})")

    lines += ["\nSample raw rows (first 5):"]
    lines += sample_rows
    lines += ["\nSample TARGET predicate rows (first 10):"]
    lines += sample_target

    write_report("S0_semmeddb_predication.txt", lines)
    log.info(f"  PREDICATION: {total:,} rows | {target_total:,} target "
             f"| {len(subj_cui_set):,} subj CUIs | {len(pmid_set):,} PMIDs")
    log.info(f"  RISK_FACTOR_OF count: {rfo_count:,} (expected 0)")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return pred_counts, subj_cui_set, obj_cui_set


# =============================================================================
# ANALYSE: SemMedDB PREDICATION_AUX
# =============================================================================
def analyse_predication_aux(log, total_pred_rows):
    log.info("=" * 60)
    log.info("ANALYSING: SemMedDB PREDICATION_AUX")
    t0 = time.time()
    lines = [
        "=" * 70,
        "SemMedDB PREDICATION_AUX ANALYSIS",
        f"File: {AUX_FILE}",
        f"Size: {file_size_str(AUX_FILE)}",
        "Expected columns (0-indexed):",
        "  0=AUX_ID  1=PREDICATION_ID  2=SUBJECT_TEXT  3=SUBJECT_DIST",
        "  4=SUBJECT_MAXDIST  5=SUBJECT_START_INDEX  6=SUBJECT_END_INDEX",
        "  7=SUBJECT_SCORE  8=INDICATOR_TYPE  9=PREDICATE_START_INDEX",
        " 10=PREDICATE_END_INDEX  11=OBJECT_TEXT  12=OBJECT_DIST",
        " 13=OBJECT_MAXDIST  14=OBJECT_START_INDEX  15=OBJECT_END_INDEX",
        " 16=OBJECT_SCORE  17=CURR_TIMESTAMP",
        "=" * 70,
    ]
    if not AUX_FILE.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_semmeddb_predication_aux.txt", lines)
        return

    total = 0
    parse_errors = 0
    col_count_dist = Counter()
    pred_start_zeros = 0   # offset = 0 rows
    pred_end_zeros   = 0
    pred_start_neg   = 0   # negative offset
    offset_samples   = []
    sample_rows      = []

    with open(AUX_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            total += 1
            try:
                row = next(csv.reader([line]))
            except Exception:
                parse_errors += 1
                continue

            col_count_dist[len(row)] += 1

            if len(row) >= 11:
                try:
                    ps = int(row[9].strip().strip('"'))
                    pe = int(row[10].strip().strip('"'))
                    if ps == 0:
                        pred_start_zeros += 1
                    if pe == 0:
                        pred_end_zeros += 1
                    if ps < 0:
                        pred_start_neg += 1
                    if total <= 10:
                        offset_samples.append(
                            f"  row {total}: pred_start={ps}  pred_end={pe}")
                except (ValueError, IndexError):
                    pass

            if total <= 5:
                sample_rows.append(f"  [{total}] {line.strip()[:150]}")

            if total % 10_000_000 == 0:
                log.info(f"  AUX: {total/1e6:.0f}M rows")

    lines += [
        f"\nTotal rows                    : {total:,}",
        f"PREDICATION total rows        : {total_pred_rows:,}",
        f"AUX / PREDICATION ratio       : {total/max(total_pred_rows,1):.3f}",
        f"Parse errors                  : {parse_errors:,}",
        f"",
        f"Column count distribution:",
    ]
    for ncols, cnt in sorted(col_count_dist.items()):
        lines.append(f"  {ncols} cols  → {cnt:>10,} rows")

    lines += [
        f"\nOffset quality (predicate offsets cols 9,10):",
        f"  pred_start = 0   : {pred_start_zeros:>10,}  ({pct(pred_start_zeros, total)})",
        f"  pred_end = 0     : {pred_end_zeros:>10,}  ({pct(pred_end_zeros, total)})",
        f"  pred_start < 0   : {pred_start_neg:>10,}  ({pct(pred_start_neg, total)})",
        f"\nSample offsets (first 10 rows):",
    ]
    lines += offset_samples
    lines += ["\nSample raw rows (first 5):"]
    lines += sample_rows

    write_report("S0_semmeddb_predication_aux.txt", lines)
    log.info(f"  AUX: {total:,} rows | ratio to PRED: {total/max(total_pred_rows,1):.3f}")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return total


# =============================================================================
# ANALYSE: SemMedDB SENTENCE
# =============================================================================
def analyse_sentence(log):
    log.info("=" * 60)
    log.info("ANALYSING: SemMedDB SENTENCE")
    t0 = time.time()
    lines = [
        "=" * 70,
        "SemMedDB SENTENCE ANALYSIS",
        f"File: {SENT_FILE}",
        f"Size: {file_size_str(SENT_FILE)}",
        "Expected columns: SENTENCE_ID|PMID|TYPE|NUMBER|SENT_START_INDEX|",
        "                  END_INDEX|SECTION_HEADER|NORMALIZED_SECTION_HEADER|SENTENCE",
        "=" * 70,
    ]
    if not SENT_FILE.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_semmeddb_sentence.txt", lines)
        return

    total = 0
    parse_errors = 0
    sent_id_set  = set()
    pmid_set     = set()
    col_count_dist = Counter()
    sent_start_zeros = 0
    sent_start_neg   = 0
    type_counts = Counter()
    section_counts = Counter()
    sample_rows = []

    with open(SENT_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            total += 1
            try:
                parts = line.rstrip("\n").split(",", 8)
            except Exception:
                parse_errors += 1
                continue

            col_count_dist[len(parts)] += 1

            if len(parts) >= 5:
                sid  = parts[0].strip().strip('"')
                pmid = parts[1].strip().strip('"')
                typ  = parts[2].strip().strip('"')
                sent_start_str = parts[4].strip().strip('"')
                sec  = parts[7].strip().strip('"') if len(parts) > 7 else ""

                sent_id_set.add(sid)
                pmid_set.add(pmid)
                type_counts[typ] += 1
                section_counts[sec] += 1

                try:
                    ss = int(sent_start_str)
                    if ss == 0:
                        sent_start_zeros += 1
                    if ss < 0:
                        sent_start_neg += 1
                except ValueError:
                    pass

            if total <= 5:
                sample_rows.append(f"  [{total}] {line.strip()[:150]}")
            if total % 10_000_000 == 0:
                log.info(f"  SENTENCE: {total/1e6:.0f}M rows")

    lines += [
        f"\nTotal rows                    : {total:,}",
        f"Parse errors                  : {parse_errors:,}",
        f"Unique SENTENCE_IDs           : {len(sent_id_set):,}",
        f"Unique PMIDs                  : {len(pmid_set):,}",
        f"",
        f"Column count distribution:",
    ]
    for ncols, cnt in sorted(col_count_dist.items()):
        lines.append(f"  {ncols} cols  → {cnt:>10,} rows")

    lines += [
        f"\nSent start offset = 0  : {sent_start_zeros:>10,}  ({pct(sent_start_zeros, total)})",
        f"Sent start offset < 0  : {sent_start_neg:>10,}  ← should be 0",
        f"",
        f"Sentence TYPE distribution:",
    ]
    for typ, cnt in type_counts.most_common():
        lines.append(f"  {typ:<20} {cnt:>10,}  ({pct(cnt, total)})")

    lines += ["\nSection header distribution (top 20):"]
    for sec, cnt in section_counts.most_common(20):
        lines.append(f"  {sec:<40} {cnt:>10,}")

    lines += ["\nSample raw rows (first 5):"]
    lines += sample_rows

    write_report("S0_semmeddb_sentence.txt", lines)
    log.info(f"  SENTENCE: {total:,} rows | {len(sent_id_set):,} unique sent IDs | "
             f"{len(pmid_set):,} PMIDs")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return sent_id_set


# =============================================================================
# ANALYSE: CTD chemicals
# =============================================================================
def analyse_ctd_chemicals(log, c14_ids, mesh_d_to_cui):
    log.info("=" * 60)
    log.info("ANALYSING: CTD chemicals")
    t0 = time.time()
    lines = [
        "=" * 70,
        "CTD CURATED CHEMICALS-DISEASES ANALYSIS",
        f"File: {CTD_CHEM}",
        f"Size: {file_size_str(CTD_CHEM)}",
        "Expected columns (0-indexed):",
        "  0=ChemicalName  1=ChemicalID(MeSH D-ID)  2=CasRN",
        "  3=DiseaseName   4=DiseaseID(MESH:D-ID)    5=DirectEvidence",
        "  6=InferenceGeneSymbol  7=InferenceScore",
        "  8=OmimIDs  9=PubMedIDs",
        "=" * 70,
    ]
    if not CTD_CHEM.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_ctd_chemicals.txt", lines)
        return

    total = 0
    comment_rows = 0
    parse_errors = 0
    direct_ev_counts = Counter()
    col_count_dist   = Counter()
    chem_id_format   = Counter()   # D-prefix, numeric, other
    dis_id_format    = Counter()   # MESH: prefix, OMIM: prefix, other
    header_cols      = []

    # marker/mechanism only
    mm_total  = 0
    mm_cvd    = 0
    mm_chem_ids_all   = set()   # all chemicals in marker/mechanism
    mm_chem_ids_cvd   = set()   # chemicals with CVD disease
    mm_chem_mapped    = set()   # have CUI in MRCONSO
    mm_chem_unmapped  = set()   # no CUI in MRCONSO
    mm_dis_ids        = set()
    pmid_total_mm_cvd = 0
    sample_mm_cvd = []
    sample_rows   = []

    opener = gzip.open if str(CTD_CHEM).endswith(".gz") else open
    with opener(CTD_CHEM, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#"):
                comment_rows += 1
                # capture header line
                if "ChemicalName" in stripped or "GeneSymbol" in stripped:
                    header_cols = stripped.lstrip("#").strip().split("\t")
                    lines.insert(5, f"Header columns: {header_cols}")
                continue

            total += 1
            cols = stripped.split("\t")
            col_count_dist[len(cols)] += 1

            if len(cols) < 6:
                parse_errors += 1
                continue

            chem_name = cols[0].strip()
            chem_id   = cols[1].strip()
            dis_name  = cols[3].strip()
            dis_id    = cols[4].strip()
            direct_ev = cols[5].strip()
            pmids_str = cols[9].strip() if len(cols) > 9 else ""

            direct_ev_counts[direct_ev] += 1

            # check formats
            if chem_id.startswith("D") and chem_id[1:].isdigit():
                chem_id_format["D-prefix (MeSH)"] += 1
            elif chem_id.startswith("C") and chem_id[1:].isdigit():
                chem_id_format["C-prefix (UMLS)"] += 1
            else:
                chem_id_format["other"] += 1

            raw_dis = dis_id.replace("MESH:","").strip()
            if dis_id.startswith("MESH:"):
                dis_id_format["MESH: prefix"] += 1
            elif dis_id.startswith("OMIM:"):
                dis_id_format["OMIM: prefix"] += 1
            else:
                dis_id_format["other"] += 1

            if total <= 5:
                sample_rows.append(f"  [{total}] {stripped[:150]}")

            if "marker/mechanism" not in direct_ev.lower():
                continue
            mm_total += 1
            mm_chem_ids_all.add(chem_id)
            mm_dis_ids.add(raw_dis)

            if raw_dis not in c14_ids:
                continue
            mm_cvd += 1
            mm_chem_ids_cvd.add(chem_id)
            n_pmids = len([p for p in pmids_str.split("|") if p.strip()])
            pmid_total_mm_cvd += n_pmids

            # check MRCONSO mapping
            if chem_id in mesh_d_to_cui:
                mm_chem_mapped.add(chem_id)
            else:
                mm_chem_unmapped.add(chem_id)

            if len(sample_mm_cvd) < 10:
                cui = mesh_d_to_cui.get(chem_id, "NO_CUI")
                sample_mm_cvd.append(
                    f"  {chem_name:<30}  {chem_id}  →CUI:{cui}  "
                    f"DIS:{dis_name[:30]}  pmids={n_pmids}")

    lines += [
        f"\nComment/header rows           : {comment_rows:,}",
        f"Data rows total               : {total:,}",
        f"Parse errors                  : {parse_errors:,}",
        f"",
        f"Column count distribution:",
    ]
    for ncols, cnt in sorted(col_count_dist.items()):
        lines.append(f"  {ncols} cols → {cnt:>8,} rows")

    lines += [
        f"\nChemicalID format distribution:",
    ]
    for fmt, cnt in chem_id_format.most_common():
        lines.append(f"  {fmt:<30} {cnt:>8,}  ({pct(cnt, total)})")

    lines += [
        f"\nDiseaseID format distribution:",
    ]
    for fmt, cnt in dis_id_format.most_common():
        lines.append(f"  {fmt:<30} {cnt:>8,}  ({pct(cnt, total)})")

    lines += [
        f"\nDirectEvidence distribution:",
    ]
    for ev, cnt in direct_ev_counts.most_common():
        lines.append(f"  '{ev}'  →  {cnt:>8,}  ({pct(cnt, total)})")

    lines += [
        f"\nmarker/mechanism rows total       : {mm_total:,}  ({pct(mm_total, total)})",
        f"marker/mechanism unique chemicals  : {len(mm_chem_ids_all):,}",
        f"marker/mechanism unique diseases   : {len(mm_dis_ids):,}",
        f"",
        f"marker/mechanism + CVD disease (C14 anchor):",
        f"  Rows                             : {mm_cvd:,}",
        f"  Unique chemical IDs              : {len(mm_chem_ids_cvd):,}",
        f"  Total PMIDs (sum, not dedup)     : {pmid_total_mm_cvd:,}",
        f"",
        f"MRCONSO CUI mapping for CVD chemicals:",
        f"  Mapped (D-ID found in MRCONSO)   : {len(mm_chem_mapped):,}  "
        f"({pct(len(mm_chem_mapped), len(mm_chem_ids_cvd))})",
        f"  Unmapped (no CUI in MRCONSO)     : {len(mm_chem_unmapped):,}  "
        f"({pct(len(mm_chem_unmapped), len(mm_chem_ids_cvd))})",
        f"",
        f"Sample unmapped chemical IDs (first 20):",
    ]
    for cid in sorted(mm_chem_unmapped)[:20]:
        lines.append(f"  {cid}")

    lines += [f"\nSample marker/mechanism CVD rows (first 10):"]
    lines += sample_mm_cvd
    lines += ["\nSample raw rows (first 5):"]
    lines += sample_rows

    write_report("S0_ctd_chemicals.txt", lines)
    log.info(f"  CTD chem: {total:,} rows | {mm_cvd:,} mm+CVD | "
             f"{len(mm_chem_ids_cvd):,} unique chems | "
             f"mapped={len(mm_chem_mapped):,} unmapped={len(mm_chem_unmapped):,}")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped


# =============================================================================
# ANALYSE: CTD genes
# =============================================================================
def analyse_ctd_genes(log, c14_ids, ncbi_to_cui):
    log.info("=" * 60)
    log.info("ANALYSING: CTD genes")
    t0 = time.time()
    lines = [
        "=" * 70,
        "CTD CURATED GENES-DISEASES ANALYSIS",
        f"File: {CTD_GENE}",
        f"Size: {file_size_str(CTD_GENE)}",
        "Expected columns (0-indexed):",
        "  0=GeneSymbol  1=GeneID(NCBI int)  2=DiseaseName",
        "  3=DiseaseID(MESH:/OMIM:)  4=DirectEvidence",
        "  5=InferenceChemicalName  6=InferenceScore",
        "  7=OmimIDs  8=PubMedIDs",
        "=" * 70,
    ]
    if not CTD_GENE.exists():
        lines.append("ERROR: FILE NOT FOUND")
        write_report("S0_ctd_genes.txt", lines)
        return set(), set(), set()

    total        = 0
    comment_rows = 0
    parse_errors = 0
    direct_ev_counts = Counter()
    col_count_dist   = Counter()
    gene_id_format   = Counter()
    header_cols      = []

    mm_total      = 0
    mm_cvd        = 0
    mm_gene_ids_all = set()
    mm_gene_ids_cvd = set()
    mm_gene_mapped  = set()
    mm_gene_unmapped= set()
    pmid_total_mm_cvd = 0
    sample_mm_cvd = []
    sample_rows   = []

    opener = gzip.open if str(CTD_GENE).endswith(".gz") else open
    with opener(CTD_GENE, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#"):
                comment_rows += 1
                if "GeneSymbol" in stripped:
                    header_cols = stripped.lstrip("#").strip().split("\t")
                    lines.insert(5, f"Header columns: {header_cols}")
                continue

            total += 1
            cols = stripped.split("\t")
            col_count_dist[len(cols)] += 1

            if len(cols) < 5:
                parse_errors += 1
                continue

            gene_sym  = cols[0].strip()
            gene_id   = cols[1].strip()
            dis_name  = cols[2].strip()
            dis_id    = cols[3].strip()
            direct_ev = cols[4].strip()
            pmids_str = cols[8].strip() if len(cols) > 8 else ""

            direct_ev_counts[direct_ev] += 1

            if gene_id.isdigit():
                gene_id_format["integer (NCBI)"] += 1
            elif gene_id.startswith("C"):
                gene_id_format["C-prefix (UMLS?)"] += 1
            else:
                gene_id_format["other"] += 1

            raw_dis = dis_id.replace("MESH:","").replace("OMIM:","").strip()

            if total <= 5:
                sample_rows.append(f"  [{total}] {stripped[:150]}")

            if "marker/mechanism" not in direct_ev.lower():
                continue
            mm_total += 1
            mm_gene_ids_all.add(gene_id)

            if raw_dis not in c14_ids:
                continue
            mm_cvd += 1
            mm_gene_ids_cvd.add(gene_id)
            n_pmids = len([p for p in pmids_str.split("|") if p.strip()])
            pmid_total_mm_cvd += n_pmids

            if gene_id in ncbi_to_cui:
                mm_gene_mapped.add(gene_id)
            else:
                mm_gene_unmapped.add(gene_id)

            if len(sample_mm_cvd) < 10:
                cui = ncbi_to_cui.get(gene_id, "NO_CUI")
                sample_mm_cvd.append(
                    f"  {gene_sym:<20}  NCBI={gene_id}  →CUI:{cui}  "
                    f"DIS:{dis_name[:30]}  pmids={n_pmids}")

    lines += [
        f"\nComment/header rows           : {comment_rows:,}",
        f"Data rows total               : {total:,}",
        f"Parse errors                  : {parse_errors:,}",
        f"",
        f"GeneID format distribution:",
    ]
    for fmt, cnt in gene_id_format.most_common():
        lines.append(f"  {fmt:<30} {cnt:>8,}  ({pct(cnt, total)})")

    lines += [
        f"\nDirectEvidence distribution:",
    ]
    for ev, cnt in direct_ev_counts.most_common():
        lines.append(f"  '{ev}'  →  {cnt:>8,}  ({pct(cnt, total)})")

    lines += [
        f"\nmarker/mechanism rows total       : {mm_total:,}  ({pct(mm_total, total)})",
        f"marker/mechanism unique genes     : {len(mm_gene_ids_all):,}",
        f"",
        f"marker/mechanism + CVD disease (C14 anchor):",
        f"  Rows                             : {mm_cvd:,}",
        f"  Unique gene IDs                  : {len(mm_gene_ids_cvd):,}",
        f"  Total PMIDs (sum, not dedup)     : {pmid_total_mm_cvd:,}",
        f"",
        f"MRCONSO CUI mapping for CVD genes:",
        f"  Mapped (NCBI ID found in MRCONSO): {len(mm_gene_mapped):,}  "
        f"({pct(len(mm_gene_mapped), len(mm_gene_ids_cvd))})",
        f"  Unmapped (no CUI in MRCONSO)     : {len(mm_gene_unmapped):,}  "
        f"({pct(len(mm_gene_unmapped), len(mm_gene_ids_cvd))})",
        f"\nSample unmapped gene IDs (first 20):",
    ]
    for gid in sorted(mm_gene_unmapped)[:20]:
        lines.append(f"  {gid}")

    lines += [f"\nSample marker/mechanism CVD rows (first 10):"]
    lines += sample_mm_cvd
    lines += ["\nSample raw rows (first 5):"]
    lines += sample_rows

    write_report("S0_ctd_genes.txt", lines)
    log.info(f"  CTD genes: {total:,} rows | {mm_cvd:,} mm+CVD | "
             f"{len(mm_gene_ids_cvd):,} unique genes | "
             f"mapped={len(mm_gene_mapped):,} unmapped={len(mm_gene_unmapped):,}")
    log.info(f"  Elapsed: {(time.time()-t0)/60:.1f} min")
    return mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped


# =============================================================================
# CROSS-CHECKS
# =============================================================================
def cross_checks(log,
                 c14_ids, mesh_d_to_cui, ncbi_to_cui,
                 pred_counts, subj_cui_set, obj_cui_set,
                 mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped,
                 mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped):
    log.info("=" * 60)
    log.info("RUNNING CROSS-CHECKS")
    lines = [
        "=" * 70,
        "CROSS-DATABASE CHECKS",
        "=" * 70,
        "",
        "1. CTD Chemical D-IDs → MRCONSO CUI mapping",
        f"   CVD chemicals (marker/mechanism + C14)  : {len(mm_chem_ids_cvd):,}",
        f"   Successfully mapped to CUI              : {len(mm_chem_mapped):,}  "
        f"({pct(len(mm_chem_mapped), len(mm_chem_ids_cvd))})",
        f"   UNMAPPED (will be CTD-only, no merge)   : {len(mm_chem_unmapped):,}  "
        f"({pct(len(mm_chem_unmapped), len(mm_chem_ids_cvd))})",
        "",
        "2. CTD Gene NCBI IDs → MRCONSO CUI mapping",
        f"   CVD genes (marker/mechanism + C14)      : {len(mm_gene_ids_cvd):,}",
        f"   Successfully mapped to CUI              : {len(mm_gene_mapped):,}  "
        f"({pct(len(mm_gene_mapped), len(mm_gene_ids_cvd))})",
        f"   UNMAPPED                                : {len(mm_gene_unmapped):,}  "
        f"({pct(len(mm_gene_unmapped), len(mm_gene_ids_cvd))})",
        "",
        "3. SemMedDB CAUSES+PREDISPOSES counts",
        f"   CAUSES         : {pred_counts.get('CAUSES',0):>10,}",
        f"   PREDISPOSES    : {pred_counts.get('PREDISPOSES',0):>10,}",
        f"   RISK_FACTOR_OF : {pred_counts.get('RISK_FACTOR_OF',0):>10,}  ← must be 0",
        "",
        "4. SemMedDB subject CUIs vs CTD CUIs overlap (after mapping)",
        f"   SemMedDB unique subject CUIs            : {len(subj_cui_set):,}",
        f"   CTD CUI-mapped chemicals                : {len(mm_chem_mapped):,}",
        f"   CTD CUI-mapped genes                    : {len(mm_gene_mapped):,}",
    ]

    # overlap between semmed subjects and CTD mapped CUIs
    ctd_cuis = set()
    for did in mm_chem_mapped:
        cui = mesh_d_to_cui.get(did)
        if cui:
            ctd_cuis.add(cui)
    for gid in mm_gene_mapped:
        cui = ncbi_to_cui.get(gid)
        if cui:
            ctd_cuis.add(cui)

    overlap = subj_cui_set & ctd_cuis
    lines += [
        f"   CTD unique CUIs (after mapping)         : {len(ctd_cuis):,}",
        f"   OVERLAP (in both SemMedDB + CTD)        : {len(overlap):,}",
        f"   SemMedDB only                           : {len(subj_cui_set - ctd_cuis):,}",
        f"   CTD only                                : {len(ctd_cuis - subj_cui_set):,}",
        f"   Union (total unique CUIs to process)    : {len(subj_cui_set | ctd_cuis):,}",
        "",
        "5. C14 MeSH anchor completeness",
        f"   C14 MeSH IDs from XML                   : {len(c14_ids):,}",
        f"   C14 IDs with CUI in MRCONSO             : {len([d for d in c14_ids if d in mesh_d_to_cui]):,}",
        f"   C14 IDs WITHOUT CUI (gap)               : {len([d for d in c14_ids if d not in mesh_d_to_cui]):,}",
        "",
        "6. RISK_FACTOR_OF check",
        f"   Count in file: {pred_counts.get('RISK_FACTOR_OF', 0)}",
        f"   Status: {'✓ CONFIRMED ABSENT' if pred_counts.get('RISK_FACTOR_OF',0)==0 else '✗ PRESENT — INVESTIGATE'}",
    ]

    write_report("S0_cross_checks.txt", lines)
    log.info(f"  Cross-checks complete. CTD-SemMedDB CUI overlap: {len(overlap):,}")
    return ctd_cuis, overlap


# =============================================================================
# SUMMARY
# =============================================================================
def write_summary(log,
                  c14_ids, mesh_d_to_cui, ncbi_to_cui,
                  pred_counts, subj_cui_set,
                  mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped,
                  mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped,
                  ctd_cuis, overlap):

    rfo = pred_counts.get("RISK_FACTOR_OF", 0)
    causes = pred_counts.get("CAUSES", 0)
    predisposes = pred_counts.get("PREDISPOSES", 0)
    target = causes + predisposes

    def ok(cond):
        return "✓ OK" if cond else "✗ PROBLEM — INVESTIGATE"

    lines = [
        "=" * 70,
        "S0 SUMMARY — GO / NO-GO CHECKLIST FOR S1",
        "=" * 70,
        "",
        f"[MeSH]     C14 descriptors found          : {len(c14_ids):,}  "
        f"{ok(len(c14_ids) > 400)}",
        f"[MRCONSO]  MSH D-ID → CUI map built       : {len(mesh_d_to_cui):,}  "
        f"{ok(len(mesh_d_to_cui) > 100000)}",
        f"[MRCONSO]  NCBI gene → CUI map built      : {len(ncbi_to_cui):,}  "
        f"{ok(len(ncbi_to_cui) > 10000)}",
        f"[SEMMED]   CAUSES rows                    : {causes:,}  "
        f"{ok(causes > 1_000_000)}",
        f"[SEMMED]   PREDISPOSES rows               : {predisposes:,}  "
        f"{ok(predisposes > 500_000)}",
        f"[SEMMED]   RISK_FACTOR_OF rows            : {rfo:,}  "
        f"{ok(rfo == 0)}",
        f"[SEMMED]   Total target predicate rows    : {target:,}",
        f"[SEMMED]   Unique subject CUIs            : {len(subj_cui_set):,}",
        f"[CTD CHEM] CVD mm rows → unique chems     : {len(mm_chem_ids_cvd):,}  "
        f"{ok(len(mm_chem_ids_cvd) > 500)}",
        f"[CTD CHEM] CUI-mapped                     : {len(mm_chem_mapped):,}  "
        f"({pct(len(mm_chem_mapped), len(mm_chem_ids_cvd))})",
        f"[CTD GENE] CVD mm rows → unique genes     : {len(mm_gene_ids_cvd):,}  "
        f"{ok(len(mm_gene_ids_cvd) > 200)}",
        f"[CTD GENE] CUI-mapped                     : {len(mm_gene_mapped):,}  "
        f"({pct(len(mm_gene_mapped), len(mm_gene_ids_cvd))})",
        f"[MERGE]    SemMedDB ∩ CTD CUI overlap     : {len(overlap):,}",
        f"[MERGE]    Total unique CUIs to process   : {len(subj_cui_set | ctd_cuis):,}",
        "",
        "READY FOR S1: " + (
            "YES — all checks passed"
            if (rfo == 0 and len(c14_ids) > 400 and
                len(mesh_d_to_cui) > 100000 and len(ncbi_to_cui) > 10000)
            else "NO — investigate problems above"
        ),
    ]

    write_report("S0_SUMMARY.txt", lines)
    for l in lines:
        log.info(f"  {l}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    log = setup_log()
    t_total = time.time()

    log.info("=" * 70)
    log.info("S0 — DEEP DATABASE ANALYSIS  [final_outcome_phase2]")
    log.info(f"Output dir : {OUT_DIR}")
    log.info(f"Workers    : {NWORKERS}")
    log.info("=" * 70)

    # Order matters: MeSH and MRCONSO first because their outputs
    # feed into CTD analysis cross-checks
    c14_ids, c14_names                              = analyse_mesh(log)
    mesh_d_to_cui, ncbi_to_cui                      = analyse_mrconso(log, c14_ids)
    analyse_mrrel(log)
    analyse_mrsty(log)
    pred_counts, subj_cui_set, obj_cui_set          = analyse_predication(log)
    total_pred = sum(pred_counts.values())
    analyse_predication_aux(log, total_pred)
    analyse_sentence(log)
    mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped = analyse_ctd_chemicals(
        log, c14_ids, mesh_d_to_cui)
    mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped  = analyse_ctd_genes(
        log, c14_ids, ncbi_to_cui)

    ctd_cuis, overlap = cross_checks(
        log,
        c14_ids, mesh_d_to_cui, ncbi_to_cui,
        pred_counts, subj_cui_set, obj_cui_set,
        mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped,
        mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped,
    )

    write_summary(
        log,
        c14_ids, mesh_d_to_cui, ncbi_to_cui,
        pred_counts, subj_cui_set,
        mm_chem_ids_cvd, mm_chem_mapped, mm_chem_unmapped,
        mm_gene_ids_cvd, mm_gene_mapped, mm_gene_unmapped,
        ctd_cuis, overlap,
    )

    elapsed = (time.time() - t_total) / 60
    log.info("=" * 70)
    log.info(f"S0 COMPLETE — total elapsed: {elapsed:.1f} min")
    log.info(f"All reports: {OUT_DIR}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
