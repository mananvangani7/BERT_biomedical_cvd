#!/usr/bin/env python3
"""
build_gene_lookup.py
==============================================================================
Builds gene_umls_lookup.json from MRCONSO.RRF + MRSTY.RRF.
Run ONCE before gene_ner.py. Skip on subsequent runs if JSON already exists.

Output: gene_umls_lookup.json
  {
    "lookup":         { "norm_surface_form": "CUI", ... },
    "preferred_names":{ "CUI": "canonical_gene_name", ... },
    "ambiguous_cuis": [ "CUI", ... ]   ← CUIs also in chemical lookup
  }

Numbers logged:
  MRSTY rows | gene CUIs | chemical CUIs |
  MRCONSO total rows | rows kept | lookup keys | preferred names | ambiguous CUIs

Env: CVD_NER_26  (no GPU required — pure file I/O, ~5 min)
==============================================================================
"""
import re, json, logging
from pathlib import Path
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
# PATHS — edit before running
# ══════════════════════════════════════════════════════════════════════════════
MRCONSO_PATH = "/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRCONSO.RRF"
MRSTY_PATH   = "/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRSTY.RRF"
OUTPUT_JSON  = "/home/satyartha.p/Manan/CVD_BERT_phase1/umls_lookups/gene_lookup.json"
LOG_PATH     = "/home/satyartha.p/Manan/CVD_BERT_phase1/logs/build_gene_lookup.log"
# ══════════════════════════════════════════════════════════════════════════════

# Source vocabularies to keep (gene-relevant)
GENE_SABS = {"HGNC", "OMIM", "NCI", "MSH", "UNIPROT", "SNOMEDCT_US", "GO"}

# Semantic types for gene/protein concepts
GENE_STYS = {"T116", "T126", "T125", "T192", "T028", "T086", "T123"}

# Semantic types for chemical/drug concepts (for ambiguity detection)
CHEM_STYS = {"T109", "T121", "T195", "T197", "T200"}

# TTY values to include as lookup surface forms
INCLUDE_TTY = {"PT","SY","SYN","AB","ACR","FSY","ET","MH","PN","PSN"}

# Preferred name source priority (first match wins)
PT_SAB_PRIORITY = ["HGNC", "NCI", "MSH", "UNIPROT", "OMIM"]

# Normalisation
DASH_RE   = re.compile(r'[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]')
GREEK_MAP = {
    'α':'alpha','β':'beta','γ':'gamma','δ':'delta','ε':'epsilon',
    'ζ':'zeta','η':'eta','θ':'theta','ι':'iota','κ':'kappa',
    'λ':'lambda','μ':'mu','ν':'nu','ξ':'xi','π':'pi','ρ':'rho',
    'σ':'sigma','τ':'tau','υ':'upsilon','φ':'phi','χ':'chi',
    'ψ':'psi','ω':'omega',
    'Α':'Alpha','Β':'Beta','Γ':'Gamma','Δ':'Delta','Ε':'Epsilon',
    'Λ':'Lambda','Σ':'Sigma','Ω':'Omega',
}

def normalise(s: str) -> str:
    s = DASH_RE.sub('-', s)
    s = ''.join(GREEK_MAP.get(c, c) for c in s)
    return s.lower().strip()


def setup_log():
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("build_gene_lookup")
    log.setLevel(logging.INFO)
    if not log.handlers:
        for h in [logging.StreamHandler(),
                  logging.FileHandler(LOG_PATH, mode="w")]:
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log


def main():
    log = setup_log()
    log.info("=" * 60)
    log.info("BUILD GENE UMLS LOOKUP")
    log.info(f"  MRCONSO : {MRCONSO_PATH}")
    log.info(f"  MRSTY   : {MRSTY_PATH}")
    log.info(f"  Output  : {OUTPUT_JSON}")
    log.info("=" * 60)

    # ── Step 1: MRSTY — collect gene CUIs and chemical CUIs ─────────────────
    gene_cuis: set = set()
    chem_cuis: set = set()
    n_sty = 0
    with open(MRSTY_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 2:
                continue
            n_sty += 1
            cui, tui = parts[0], parts[1]
            if tui in GENE_STYS:
                gene_cuis.add(cui)
            if tui in CHEM_STYS:
                chem_cuis.add(cui)

    log.info(f"  MRSTY rows read               : {n_sty:,}")
    log.info(f"  CUIs with gene STY            : {len(gene_cuis):,}")
    log.info(f"  CUIs with chemical STY        : {len(chem_cuis):,}")

    # ── Step 2: MRCONSO — single streaming pass ──────────────────────────────
    lookup: Dict = {}
    pt_candidates: Dict = defaultdict(list)   # CUI → [(sab_rank, str)]
    n_total = n_kept = n_pt = 0

    with open(MRCONSO_PATH, encoding="utf-8") as f:
        for line in f:
            n_total += 1
            parts = line.rstrip("\n").split("|")
            if len(parts) < 17:
                continue
            cui      = parts[0]
            lat      = parts[1]
            sab      = parts[11]
            tty      = parts[12]
            raw_str  = parts[14]
            suppress = parts[16]

            # English only, unsuppressed, minimum length 2
            if lat != "ENG" or suppress in ("Y", "E") or len(raw_str) < 2:
                continue

            # Must be a gene CUI from a gene SAB with an included TTY
            if cui not in gene_cuis:
                continue
            if sab not in GENE_SABS:
                continue
            if tty not in INCLUDE_TTY:
                continue

            nrm = normalise(raw_str)
            if nrm and len(nrm) >= 2:
                lookup[nrm] = cui
                n_kept += 1

            if tty == "PT":
                rank = PT_SAB_PRIORITY.index(sab) if sab in PT_SAB_PRIORITY else 99
                pt_candidates[cui].append((rank, raw_str))
                n_pt += 1

    log.info(f"  MRCONSO total rows            : {n_total:,}")
    log.info(f"  Rows kept (gene SAB+STY+TTY)  : {n_kept:,}")
    log.info(f"  Lookup keys generated         : {len(lookup):,}")
    log.info(f"  PT rows (preferred name src)  : {n_pt:,}")

    # ── Step 3: preferred names — highest-priority PT per CUI ────────────────
    preferred: Dict = {}
    for cui, cands in pt_candidates.items():
        cands.sort(key=lambda x: x[0])          # sort by SAB rank
        preferred[cui] = cands[0][1]             # best PT string

    # Safety fallback: CUIs with no PT row get a normalised form as name
    for nrm, cui in lookup.items():
        if cui not in preferred:
            preferred[cui] = nrm

    log.info(f"  Preferred names entries       : {len(preferred):,}")

    # ── Step 4: ambiguous CUIs (appear in both gene and chemical STY) ────────
    ambiguous = sorted(gene_cuis & chem_cuis)
    log.info(f"  Ambiguous CUIs (gene+chem)    : {len(ambiguous):,}")

    # ── Step 5: write ─────────────────────────────────────────────────────────
    Path(OUTPUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    out = {
        "lookup":          lookup,
        "preferred_names": preferred,
        "ambiguous_cuis":  ambiguous,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    size_kb = Path(OUTPUT_JSON).stat().st_size // 1024
    log.info(f"  Written: {OUTPUT_JSON}  ({size_kb:,} KB)")
    log.info("build_gene_lookup.py COMPLETE")


if __name__ == "__main__":
    main()