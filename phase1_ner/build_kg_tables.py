#!/usr/bin/env python3
"""
build_kg_tables.py
================================================================================
CVD Phase 1 — Knowledge Graph Table Builder

PURPOSE
-------
Read the four NER result CSVs produced by chem_ner.py, disease_ner.py,
gene_ner.py, and org_ner.py, and produce flat CSV tables that map directly
to Neo4j nodes and relationships. Download these CSVs from the HPC and load
into Neo4j using the companion Cypher script (kg_load.cypher).

GRAPH SCHEMA
------------
Nodes:
  (:Paper)          — one per PMID, enriched with all paper metadata
  (:Chemical)       — deduplicated on CUI (if resolved) else norm_word
  (:Disease)        — deduplicated on CUI (if resolved) else norm_word
  (:Gene)           — deduplicated on CUI (if resolved) else norm_word
  (:Organism)       — deduplicated on CUI (if resolved) else norm_word
  (:NegatedEntity)  — one per (pmid, entity_type, word) — negated mentions

Relationships:
  (:Paper)-[:MENTIONS_CHEMICAL {confidence, vote_count, negated}]->(:Chemical)
  (:Paper)-[:MENTIONS_DISEASE  {confidence, vote_count, negated}]->(:Disease)
  (:Paper)-[:MENTIONS_GENE     {confidence, vote_count, negated}]->(:Gene)
  (:Paper)-[:MENTIONS_ORGANISM {confidence, vote_count, negated}]->(:Organism)

OUTPUT TABLES (CSV — load directly into Neo4j with LOAD CSV)
-------------------------------------------------------------
  kg_tables/nodes_paper.csv
  kg_tables/nodes_chemical.csv
  kg_tables/nodes_disease.csv
  kg_tables/nodes_gene.csv
  kg_tables/nodes_organism.csv
  kg_tables/nodes_negated.csv
  kg_tables/rels_paper_chemical.csv
  kg_tables/rels_paper_disease.csv
  kg_tables/rels_paper_gene.csv
  kg_tables/rels_paper_organism.csv
  kg_tables/rels_paper_negated.csv
  kg_tables/build_kg_tables.log
  kg_tables/build_summary.txt

INPUTS
------
  results/chemical/chem_NER_BERT3+GLiNER4_threshold2of4_results.csv
  results/disease/disease_NER_BERT3+GLiNER4_threshold2of4_results.csv
  results/gene/gene_NER_BERT3+GLiNER4_threshold2of4_results.csv
  results/organism/org_NER_BERT2+GLiNER3_threshold2of3_results.csv

RUNTIME
-------
  ~10–20 min, CPU only, ~8GB RAM peak

USAGE
-----
  conda activate CVD_NER_26
  python build_kg_tables.py
================================================================================
"""

import csv
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE        = Path("/home/satyartha.p/Manan/CVD_BERT_phase1")
RESULTS_DIR = BASE / "results"
OUT_DIR     = BASE / "kg_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUT_DIR / "build_kg_tables.log"

CHEM_CSV    = RESULTS_DIR / "chemical" / "chem_NER_BERT3+GLiNER4_threshold2of4_results.csv"
DISEASE_CSV = RESULTS_DIR / "disease"  / "disease_NER_BERT3+GLiNER4_threshold2of4_results.csv"
GENE_CSV    = RESULTS_DIR / "gene"     / "gene_NER_BERT3+GLiNER4_threshold2of4_results.csv"
ORG_CSV     = RESULTS_DIR / "organism" / "org_NER_BERT2+GLiNER3_threshold2of3_results.csv"

# ── COLUMN MAPS ────────────────────────────────────────────────────────────────
# Map entity type → column names in the NER result CSVs
# Derived from chem_ner.py / disease_ner.py / gene_ner.py / org_ner.py COL_ORDER
ENTITY_CONFIG = {
    "chemical": {
        "csv":          CHEM_CSV,
        "accepted_col": "chem_accepted_normalized",
        "score_col":    "chem_confidence_scores",
        "cui_col":      "chem_umls_cui",
        "canon_col":    "chem_umls_canonical",
        "negated_col":  "chem_negated",
        "vote_col":     "chem_vote_distribution",
        "total_col":    "chem_total_accepted",
        "node_label":   "Chemical",
        "rel_type":     "MENTIONS_CHEMICAL",
    },
    "disease": {
        "csv":          DISEASE_CSV,
        "accepted_col": "disease_accepted_normalized",
        "score_col":    "disease_confidence_scores",
        "cui_col":      "disease_umls_cui",
        "canon_col":    "disease_umls_canonical",
        "negated_col":  "disease_negated",
        "vote_col":     "disease_vote_distribution",
        "total_col":    "disease_total_accepted",
        "node_label":   "Disease",
        "rel_type":     "MENTIONS_DISEASE",
    },
    "gene": {
        "csv":          GENE_CSV,
        "accepted_col": "gene_accepted_normalized",
        "score_col":    "gene_confidence_scores",
        "cui_col":      "gene_umls_cui",
        "canon_col":    "gene_umls_canonical",
        "negated_col":  "gene_negated",
        "vote_col":     "gene_vote_distribution",
        "total_col":    "gene_total_accepted",
        "node_label":   "Gene",
        "rel_type":     "MENTIONS_GENE",
    },
    "organism": {
        "csv":          ORG_CSV,
        "accepted_col": "org_accepted_normalized",
        "score_col":    "org_confidence_scores",
        "cui_col":      "org_umls_cui",
        "canon_col":    "org_umls_canonical",
        "negated_col":  "org_negated",
        "vote_col":     "org_vote_distribution",
        "total_col":    "org_total_accepted",
        "node_label":   "Organism",
        "rel_type":     "MENTIONS_ORGANISM",
    },
}

# Paper metadata columns preserved from corpus
PAPER_META_COLS = [
    "PMID", "Title", "Year", "Journal",
    "Journal_Abbreviation", "ISSN", "DOI", "Pages", "Matched_Term",
]

# ── LOGGING ───────────────────────────────────────────────────────────────────
def setup_log():
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("build_kg")
    log.setLevel(logging.INFO)
    if not log.handlers:
        for h in (logging.StreamHandler(),
                  logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log

def pct(n, d): return f"{100*n/d:.1f}%" if d else "N/A"

# ── PARSERS ───────────────────────────────────────────────────────────────────
def parse_accepted(cell: str) -> list:
    """
    Parse semicolon-delimited accepted entity string.
    Returns list of normalised word strings.
    e.g. "simvastatin; aspirin; nitric oxide" → ["simvastatin", "aspirin", "nitric oxide"]
    """
    if not cell or str(cell).strip() in ("", "nan"):
        return []
    return [w.strip() for w in str(cell).split(";") if w.strip()]


def parse_scores(cell: str) -> dict:
    """
    Parse confidence score string → {word: score}.
    Format produced by ner_utils_v4.score_str():
    "simvastatin=0.98; aspirin=0.87"
    """
    out = {}
    if not cell or str(cell).strip() in ("", "nan"):
        return out
    for part in str(cell).split(";"):
        part = part.strip()
        if "=" in part:
            word, _, score = part.rpartition("=")
            try:
                out[word.strip()] = float(score.strip())
            except ValueError:
                out[word.strip()] = None
    return out


def parse_cui_map(cell: str) -> dict:
    """
    Parse CUI string → {word: cui}.
    Format: "simvastatin=C0037492; aspirin=C0004057"
    """
    out = {}
    if not cell or str(cell).strip() in ("", "nan"):
        return out
    for part in str(cell).split(";"):
        part = part.strip()
        if "=" in part:
            word, _, cui = part.rpartition("=")
            out[word.strip()] = cui.strip()
    return out


def parse_vote_dist(cell: str, total_models: int = 4) -> dict:
    """
    Parse vote distribution string → {word: vote_count}.
    Format produced by ner_utils_v4.vote_dist_str():
    "simvastatin:3/4; aspirin:2/4"
    """
    out = {}
    if not cell or str(cell).strip() in ("", "nan"):
        return out
    for part in str(cell).split(";"):
        part = part.strip()
        if ":" in part:
            word, _, vote = part.rpartition(":")
            # vote format: "3/4" or just "3"
            try:
                numerator = int(vote.split("/")[0].strip())
                out[word.strip()] = numerator
            except (ValueError, IndexError):
                out[word.strip()] = None
    return out


def parse_negated(cell: str) -> set:
    """
    Parse negated entity string → set of negated words.
    Format: "simvastatin; aspirin"
    """
    if not cell or str(cell).strip() in ("", "nan"):
        return set()
    return {w.strip() for w in str(cell).split(";") if w.strip()}


def normalise_word(w: str) -> str:
    """
    Produce a stable entity ID from a surface form.
    Used when CUI is not available.
    """
    return re.sub(r'\s+', '_', w.lower().strip())


def entity_node_id(word: str, cui: str) -> str:
    """
    Stable node ID for an entity.
    CUI-resolved entities share a node across all papers that mention them.
    Unresolved entities are keyed by normalised surface form.
    """
    if cui and cui not in ("", "nan", "None"):
        return f"CUI:{cui}"
    return f"SURF:{normalise_word(word)}"


# ── MAIN BUILDER ──────────────────────────────────────────────────────────────
def main():
    log = setup_log()
    t0  = time.time()

    log.info("=" * 70)
    log.info("build_kg_tables.py — CVD Phase 1 Knowledge Graph Tables")
    log.info(f"  Output dir : {OUT_DIR}")
    log.info("=" * 70)

    # ── Step 1: Build Paper nodes from chemical CSV (has all PMIDs + metadata)
    log.info("Step 1 — Building Paper node table ...")
    paper_df = pd.read_csv(CHEM_CSV, dtype=str, low_memory=False,
                           usecols=[c for c in PAPER_META_COLS
                                    if c in pd.read_csv(CHEM_CSV, nrows=0).columns])
    paper_df = paper_df.drop_duplicates(subset=["PMID"])
    paper_df.columns = [c.lower() for c in paper_df.columns]
    paper_df.to_csv(OUT_DIR / "nodes_paper.csv", index=False)
    log.info(f"  Paper nodes: {len(paper_df):,}  → nodes_paper.csv")

    # ── Step 2: Process each entity type ─────────────────────────────────────
    global_stats = {}

    # Entity node registries — deduplicated across all papers
    entity_nodes    = {}   # entity_type → {node_id: {node fields}}
    # Relationship tables — one row per (pmid, entity_node_id)
    rel_rows        = defaultdict(list)
    # Negated entity rows
    negated_rows    = []
    negated_node_registry = {}  # (entity_type, word_norm) → node_id

    for etype, cfg in ENTITY_CONFIG.items():
        log.info(f"Step 2.{list(ENTITY_CONFIG.keys()).index(etype)+1} — Processing {etype} ...")
        csv_path = cfg["csv"]

        if not csv_path.exists():
            log.warning(f"  CSV not found: {csv_path} — skipping {etype}")
            continue

        df = pd.read_csv(csv_path, dtype=str, low_memory=False)
        log.info(f"  Loaded {etype}: {len(df):,} rows")

        entity_nodes[etype] = {}
        stats = {
            "abstracts_with_entities": 0,
            "entity_mentions": 0,
            "entity_nodes_created": 0,
            "cui_resolved": 0,
            "cui_unresolved": 0,
            "negated_mentions": 0,
            "rels_created": 0,
        }

        for _, row in tqdm(df.iterrows(), total=len(df),
                           desc=f"  {etype}", unit="abstract"):
            pmid = str(row.get("PMID", "")).strip()
            if not pmid:
                continue

            accepted   = parse_accepted(row.get(cfg["accepted_col"], ""))
            scores     = parse_scores(row.get(cfg["score_col"], ""))
            cui_map    = parse_cui_map(row.get(cfg["cui_col"], ""))
            canon_map  = parse_cui_map(row.get(cfg["canon_col"], ""))
            vote_map   = parse_vote_dist(row.get(cfg["vote_col"], ""))
            negated    = parse_negated(row.get(cfg["negated_col"], ""))

            if not accepted:
                continue
            stats["abstracts_with_entities"] += 1

            for word in accepted:
                stats["entity_mentions"] += 1
                cui    = cui_map.get(word, "")
                canon  = canon_map.get(word, word)
                score  = scores.get(word)
                votes  = vote_map.get(word)
                is_neg = word in negated

                node_id = entity_node_id(word, cui)

                # Register entity node (deduplicated)
                if node_id not in entity_nodes[etype]:
                    entity_nodes[etype][node_id] = {
                        "node_id":        node_id,
                        "word":           word,
                        "norm_word":      normalise_word(word),
                        "cui":            cui if cui else "",
                        "canonical_name": canon if canon else word,
                        "cui_resolved":   "true" if cui else "false",
                        "entity_type":    etype,
                    }
                    stats["entity_nodes_created"] += 1
                    if cui:
                        stats["cui_resolved"] += 1
                    else:
                        stats["cui_unresolved"] += 1

                # Relationship row
                rel_rows[etype].append({
                    "pmid":       pmid,
                    "node_id":    node_id,
                    "word":       word,
                    "confidence": round(score, 4) if score is not None else "",
                    "vote_count": votes if votes is not None else "",
                    "negated":    "true" if is_neg else "false",
                    "entity_type": etype,
                })
                stats["rels_created"] += 1

                # Negated entity rows
                if is_neg:
                    stats["negated_mentions"] += 1
                    neg_key = (etype, normalise_word(word))
                    if neg_key not in negated_node_registry:
                        neg_node_id = f"NEG:{etype}:{normalise_word(word)}"
                        negated_node_registry[neg_key] = neg_node_id
                    negated_rows.append({
                        "pmid":        pmid,
                        "node_id":     negated_node_registry[neg_key],
                        "word":        word,
                        "norm_word":   normalise_word(word),
                        "entity_type": etype,
                        "cui":         cui if cui else "",
                        "canonical_name": canon if canon else word,
                    })

        global_stats[etype] = stats
        log.info(f"  {etype}: abstracts_with_entities={stats['abstracts_with_entities']:,}")
        log.info(f"  {etype}: entity_mentions={stats['entity_mentions']:,}")
        log.info(f"  {etype}: unique_nodes={stats['entity_nodes_created']:,}  "
                 f"cui_resolved={stats['cui_resolved']:,}  "
                 f"unresolved={stats['cui_unresolved']:,}")
        log.info(f"  {etype}: negated_mentions={stats['negated_mentions']:,}")
        log.info(f"  {etype}: relationships={stats['rels_created']:,}")

    # ── Step 3: Write entity node tables ─────────────────────────────────────
    log.info("Step 3 — Writing entity node tables ...")
    node_cols = ["node_id", "word", "norm_word", "cui",
                 "canonical_name", "cui_resolved", "entity_type"]

    for etype in ENTITY_CONFIG:
        if etype not in entity_nodes:
            continue
        rows = list(entity_nodes[etype].values())
        out_path = OUT_DIR / f"nodes_{etype}.csv"
        pd.DataFrame(rows, columns=node_cols).to_csv(out_path, index=False)
        log.info(f"  nodes_{etype}.csv  : {len(rows):,} rows")

    # Negated entity nodes
    if negated_rows:
        neg_node_rows = [
            {
                "node_id":        v,
                "norm_word":      k[1],
                "entity_type":    k[0],
            }
            for k, v in negated_node_registry.items()
        ]
        pd.DataFrame(neg_node_rows).to_csv(
            OUT_DIR / "nodes_negated.csv", index=False)
        log.info(f"  nodes_negated.csv  : {len(neg_node_rows):,} rows")

    # ── Step 4: Write relationship tables ─────────────────────────────────────
    log.info("Step 4 — Writing relationship tables ...")
    rel_cols = ["pmid", "node_id", "word", "confidence",
                "vote_count", "negated", "entity_type"]

    for etype in ENTITY_CONFIG:
        if etype not in rel_rows:
            continue
        rows = rel_rows[etype]
        out_path = OUT_DIR / f"rels_paper_{etype}.csv"
        pd.DataFrame(rows, columns=rel_cols).to_csv(out_path, index=False)
        log.info(f"  rels_paper_{etype}.csv  : {len(rows):,} rows")

    # Negated relationships
    if negated_rows:
        neg_rel_cols = ["pmid", "node_id", "word", "norm_word",
                        "entity_type", "cui", "canonical_name"]
        pd.DataFrame(negated_rows, columns=neg_rel_cols).to_csv(
            OUT_DIR / "rels_paper_negated.csv", index=False)
        log.info(f"  rels_paper_negated.csv : {len(negated_rows):,} rows")

    # ── Step 5: Summary report ─────────────────────────────────────────────────
    elapsed = (time.time() - t0) / 60
    lines = [
        "=" * 70,
        "build_kg_tables.py — SUMMARY",
        "=" * 70,
        "",
        f"  Paper nodes            : {len(paper_df):,}",
        "",
    ]
    total_entity_nodes = sum(
        len(entity_nodes.get(e, {})) for e in ENTITY_CONFIG)
    total_rels = sum(len(rel_rows.get(e, [])) for e in ENTITY_CONFIG)

    for etype, stats in global_stats.items():
        lines += [
            f"  [{etype.upper()}]",
            f"    Abstracts with entities : {stats['abstracts_with_entities']:,}",
            f"    Total entity mentions   : {stats['entity_mentions']:,}",
            f"    Unique entity nodes     : {stats['entity_nodes_created']:,}",
            f"    CUI-resolved nodes      : {stats['cui_resolved']:,}  "
            f"({pct(stats['cui_resolved'], stats['entity_nodes_created'])})",
            f"    Negated mentions        : {stats['negated_mentions']:,}",
            f"    Relationships           : {stats['rels_created']:,}",
            "",
        ]
    lines += [
        f"  Total entity nodes (all types)  : {total_entity_nodes:,}",
        f"  Total relationships (all types) : {total_rels:,}",
        f"  Negated entity nodes            : {len(negated_node_registry):,}",
        f"  Negated relationships           : {len(negated_rows):,}",
        "",
        f"  Elapsed : {elapsed:.1f} min",
        "",
        "  OUTPUT FILES:",
        f"    {OUT_DIR}/nodes_paper.csv",
        f"    {OUT_DIR}/nodes_chemical.csv",
        f"    {OUT_DIR}/nodes_disease.csv",
        f"    {OUT_DIR}/nodes_gene.csv",
        f"    {OUT_DIR}/nodes_organism.csv",
        f"    {OUT_DIR}/nodes_negated.csv",
        f"    {OUT_DIR}/rels_paper_chemical.csv",
        f"    {OUT_DIR}/rels_paper_disease.csv",
        f"    {OUT_DIR}/rels_paper_gene.csv",
        f"    {OUT_DIR}/rels_paper_organism.csv",
        f"    {OUT_DIR}/rels_paper_negated.csv",
        "=" * 70,
    ]
    report = "\n".join(lines)
    print(report)
    with open(OUT_DIR / "build_summary.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    for line in lines:
        log.info(line)

    log.info("build_kg_tables.py COMPLETE")


if __name__ == "__main__":
    main()
