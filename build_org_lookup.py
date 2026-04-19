#!/usr/bin/env python3
"""
build_org_lookup.py
==============================================================================
Builds org_umls_lookup.json from MRCONSO.RRF + MRSTY.RRF.
Run ONCE before org_ner.py.

Output: org_umls_lookup.json
  { "lookup": {...}, "preferred_names": {...}, "ambiguous_cuis": [] }

Env: CVD_NER_26  (~5 min, no GPU)
==============================================================================
"""
import re, json, logging
from pathlib import Path
from collections import defaultdict
from typing import Dict

# ══════════════════════════════════════════════════════════════════════════════
# PATHS — edit before running
# ══════════════════════════════════════════════════════════════════════════════
MRCONSO_PATH = "/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRCONSO.RRF"
MRSTY_PATH   = "/home/satyartha.p/Manan/Pubmed_1995_2025_abst/umls_parquets/MRSTY.RRF"
OUTPUT_JSON  = "/home/satyartha.p/Manan/CVD_BERT_phase1/umls_lookups/org_lookup.json"
LOG_PATH     = "/home/satyartha.p/Manan/CVD_BERT_phase1/logs/build_org_lookup.log"
# ══════════════════════════════════════════════════════════════════════════════

ORG_SABS = {"NCBITAXON", "SNOMEDCT_US", "NCI", "MSH"}
ORG_STYS = {
    "T001",  # Organism
    "T002",  # Plant
    "T004",  # Fungus
    "T005",  # Virus
    "T007",  # Bacterium
    "T008",  # Animal
    "T010",  # Vertebrate
    "T012",  # Bird
    "T013",  # Fish
    "T014",  # Reptile
    "T015",  # Mammal
    "T016",  # Human
}
INCLUDE_TTY = {"PT","SY","SYN","AB","ACR","FSY","ET","MH","PN","PSN","CN"}
PT_SAB_PRIORITY = ["NCBITAXON", "SNOMEDCT_US", "NCI", "MSH"]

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
    log = logging.getLogger("build_org_lookup")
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
    log.info("BUILD ORGANISM UMLS LOOKUP")
    log.info(f"  Output : {OUTPUT_JSON}")
    log.info("=" * 60)

    org_cuis: set = set()
    n_sty = 0
    with open(MRSTY_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 2: continue
            n_sty += 1
            if parts[1] in ORG_STYS:
                org_cuis.add(parts[0])

    log.info(f"  MRSTY rows read               : {n_sty:,}")
    log.info(f"  CUIs with organism STY        : {len(org_cuis):,}")

    lookup: Dict = {}
    pt_candidates: Dict = defaultdict(list)
    n_total = n_kept = n_pt = 0

    with open(MRCONSO_PATH, encoding="utf-8") as f:
        for line in f:
            n_total += 1
            parts = line.rstrip("\n").split("|")
            if len(parts) < 17: continue
            cui, lat, sab, tty, raw_str, suppress = (
                parts[0], parts[1], parts[11], parts[12], parts[14], parts[16])
            if lat != "ENG" or suppress in ("Y","E") or len(raw_str) < 2: continue
            if cui not in org_cuis or sab not in ORG_SABS or tty not in INCLUDE_TTY:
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
    log.info(f"  Rows kept                     : {n_kept:,}")
    log.info(f"  Lookup keys generated         : {len(lookup):,}")
    log.info(f"  PT rows                       : {n_pt:,}")

    preferred: Dict = {}
    for cui, cands in pt_candidates.items():
        cands.sort(key=lambda x: x[0])
        preferred[cui] = cands[0][1]
    for nrm, cui in lookup.items():
        if cui not in preferred: preferred[cui] = nrm

    log.info(f"  Preferred names entries       : {len(preferred):,}")

    out = {"lookup": lookup, "preferred_names": preferred, "ambiguous_cuis": []}
    Path(OUTPUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    size_kb = Path(OUTPUT_JSON).stat().st_size // 1024
    log.info(f"  Written: {OUTPUT_JSON}  ({size_kb:,} KB)")
    log.info("build_org_lookup.py COMPLETE")


if __name__ == "__main__":
    main()
