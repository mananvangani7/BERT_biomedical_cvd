# Biomedical NER — Cardiovascular Disease Literature
### CSIR-IGIB Dissertation | Manan Vangani | 2026

Multi-phase biomedical NLP pipeline for named entity recognition and knowledge base construction from cardiovascular disease (CVD) literature. Developed at the CSIR-Institute of Genomics and Integrative Biology (CSIR-IGIB), Delhi, as part of an Integrated B.Tech + M.Tech Biotechnology dissertation at Amity University, Noida.

---

## Overview

| Phase | Status | Description |
|---|---|---|
| **Phase 1** | ✅ Complete | 4-entity ensemble NER pipeline across 584,342 PubMed abstracts with UMLS normalisation and knowledge graph output |
| **Phase 2** | ✅ Complete | CVD risk factor knowledge base construction — tiered RF entity lexicon, predicate expression library, and CVD anchor set from SemMedDB, CTD, and UMLS |

---

## Repository Structure

```
BERT_biomedical_cvd/
│
├── phase1_ner/
│   ├── preprocess_corpus.py          # Corpus preprocessing: language filter, dedup → 584,342 abstracts
│   ├── ner_utils_v4.py               # Shared utilities: loading, cleaning, voting, UMLS lookup, streaming CSV
│   ├── preflight_check.py            # Environment check: loads all models, runs test inference
│   ├── build_chem_lookup.py          # UMLS chemical lookup JSON from MRCONSO + MRSTY
│   ├── build_disease_lookup.py       # UMLS disease lookup JSON
│   ├── build_gene_lookup.py          # UMLS gene lookup JSON
│   ├── build_org_lookup.py           # UMLS organism lookup JSON
│   ├── chem_ner.py                   # Chemical/drug NER — 3 BERT + GLiNER, 2-of-4 vote
│   ├── disease_ner.py                # Disease/disorder NER — 3 BERT + GLiNER, 2-of-4 vote
│   ├── gene_ner.py                   # Gene/protein NER — 3 BERT + GLiNER, 2-of-4 vote
│   ├── org_ner.py                    # Organism NER — 2 BERT + GLiNER, 2-of-3 vote
│   ├── build_kg_tables.py            # Knowledge graph table builder → Neo4j-ready CSVs
│   ├── consensus_main.sh             # SLURM job submission script
│   └── logs/
│       ├── preprocess_corpus.log
│       ├── chem_ner.log
│       ├── disease_ner.log
│       ├── gene_ner.log
│       └── org_ner.log
│
├── phase2_lexicon/
│   ├── S0_analyse_databases.py       # Database audit — read-only, produces go/no-go checklist
│   ├── S1a_build_predicate_library.py# Causal predicate expressions from SemMedDB AUX offsets
│   ├── S1b_build_candidates.py       # RF candidate pool: SemMedDB + CTD → UMLS normalised
│   ├── S2_visualise_signal_space.py  # 8 signal space figures (600 DPI)
│   ├── S3_filter_candidates.py       # 3 sequential filters: CVD anchor, STY, par:chd ratio
│   └── S4_assign_tiers.py            # T1/T2/T3 tier assignment with composite scoring
│
└── neo4j/
    └── kg_load.cypher                # Neo4j LOAD CSV script for knowledge graph import
```

---

## Phase 1 — Ensemble NER Pipeline

### Corpus

745,962 raw PubMed records (1995–2025) → 584,342 after null/short abstract removal, fasttext language filtering (−586 non-English), and PMID-level deduplication (−83,354 duplicates).

### Model Ensemble

Each entity type uses 3 domain-specific BERT models and GLiNER as a fourth independent annotator. An entity is accepted only if ≥2 models agree on it (2-of-4 for chemical/disease/gene; 2-of-3 for organism). Accepted entities are resolved to UMLS CUIs via pre-built type-specific lookup tables derived from MRCONSO + MRSTY.

| Entity | Models | Vote threshold |
|---|---|---|
| Chemical | biobert_chemical_ner · OpenMed-PharmaDetect-278M · BENT-PubMedBERT-Chemical · GLiNER | 2 of 4 |
| Disease | BENT-PubMedBERT-Disease · OpenMed-DiseaseDetect-335M · biobert_diseases_ner · GLiNER | 2 of 4 |
| Gene | BENT-PubMedBERT-Gene · biobert_genetic_ner · SciBERT-JNLPBA · GLiNER | 2 of 4 |
| Organism | OpenMed-SpeciesDetect-335M · OpenMed-SpeciesDetect-109M · GLiNER | 2 of 3 |

> **Organism NER note:** No architecturally independent third BERT model trained on a species corpus (LINNAEUS or Species-800) was available at time of pipeline construction. Organism NER uses a 2-BERT + GLiNER ensemble, documented as a deliberate design decision.

### Phase 1 Results (full corpus — 584,342 abstracts)

| Entity | Abstracts with entities | Entities accepted | UMLS resolved | Negated mentions |
|---|---|---|---|---|
| Chemical | 269,710 | 716,820 | 506,656 (70.7%) | 396,670 |
| Disease | 581,802 | 3,463,588 | 1,852,977 (53.5%) | — |
| Gene | 203,134 | 794,189 | 377,961 (47.6%) | — |
| Organism | 220,636 | 348,104 | 162,633 (46.7%) | — |

### UMLS Lookup Statistics

| Lookup | CUIs with target STY | Lookup keys | File size |
|---|---|---|---|
| Chemical | 727,796 | 314,178 | 22.6 MB |
| Disease | 565,548 | 363,485 | 28.9 MB |
| Gene | 275,836 | 290,308 | 14.7 MB |
| Organism | 446,542 | 62,876 | 3.4 MB |

### Knowledge Graph Output

`build_kg_tables.py` reads the four NER result CSVs and produces Neo4j-ready node and relationship tables. Load into Neo4j with `neo4j/kg_load.cypher`.

**Graph schema:**
```
(:Paper {pmid, title, year, journal, ...})
    -[:MENTIONS_CHEMICAL {confidence, vote_count, negated}]-> (:Chemical {cui, canonical_name, ...})
    -[:MENTIONS_DISEASE  {confidence, vote_count, negated}]-> (:Disease  {cui, canonical_name, ...})
    -[:MENTIONS_GENE     {confidence, vote_count, negated}]-> (:Gene     {cui, canonical_name, ...})
    -[:MENTIONS_ORGANISM {confidence, vote_count, negated}]-> (:Organism {cui, canonical_name, ...})
    -[:HAS_NEGATED_MENTION]->                                 (:NegatedEntity {norm_word, entity_type})
```

Entity nodes are deduplicated on UMLS CUI where resolved (cross-paper canonical concept) or on normalised surface form where unresolved.

**Graph statistics (from execution log — 2026-05-23, elapsed 3.4 min):**

| Entity | Abstracts with entities | Entity mentions | Unique nodes | CUI-resolved | Relationships |
|---|---|---|---|---|---|
| Chemical | 269,706 | 716,820 | 64,398 | 8,644 (13.4%) | 716,820 |
| Disease | 581,802 | 3,508,777 | 583,498 | 10,119 (1.7%) | 3,508,777 |
| Gene | 203,134 | 794,423 | 161,404 | 14,159 (8.8%) | 794,423 |
| Organism | 220,636 | 348,104 | 10,454 | 2,239 (21.4%) | 348,104 |
| **Total** | | **5,368,124** | **819,754** | **35,161** | **5,368,124** |

**Generated tables (11 files, ~900 MB total):**

| File | Rows | Description |
|---|---|---|
| nodes_paper.csv | 584,342 | Paper nodes with full metadata |
| nodes_chemical.csv | 64,398 | Unique Chemical entity nodes |
| nodes_disease.csv | 583,498 | Unique Disease entity nodes |
| nodes_gene.csv | 161,404 | Unique Gene entity nodes |
| nodes_organism.csv | 10,454 | Unique Organism entity nodes |
| nodes_negated.csv | 7 | Unique NegatedEntity nodes |
| rels_paper_chemical.csv | 716,820 | Paper→Chemical relationships |
| rels_paper_disease.csv | 3,508,777 | Paper→Disease relationships |
| rels_paper_gene.csv | 794,423 | Paper→Gene relationships |
| rels_paper_organism.csv | 348,104 | Paper→Organism relationships |
| rels_paper_negated.csv | 8 | Paper→NegatedEntity relationships |

> **Download:** The full kg_tables/ folder and Phase 2 lexicon outputs are available on Google Drive: [Results & Outputs](https://drive.google.com/drive/folders/1cXJlUm1wEsaJaRsdvryvT7Md6IrTCM7j?usp=sharing)  
> Place the CSVs in `neo4j/kg_tables/` and update the `file:///` paths in `kg_load.cypher` before loading into Neo4j.

---

## Phase 2 — CVD Risk Factor Knowledge Base

### Knowledge Sources

| Source | Version | Scale | Role |
|---|---|---|---|
| SemMedDB | v43 (2024) | 119.5M predication rows · 263.2M sentence rows | NLP evidence: CAUSES + PREDISPOSES predicates |
| CTD | 2024 | 108,937 chemical rows · 34,255 gene rows | Human curation: marker/mechanism associations |
| UMLS | 2024AA | 10.5M MRCONSO · 38.6M MRREL · 3.8M MRSTY rows | Concept names, hierarchy, semantic types |
| MeSH | desc2025.xml | 30,956 descriptors · 470 C14 descriptors | CVD anchor definition and RF descriptor sets |

### Three Primary Deliverables

**1. CVD Risk Factor Lexicon — Subject list**

`cvd_rf_lexicon_v6.csv` — 14,866 UMLS-normalised entities tiered by evidence strength.

| Tier | Definition | Count |
|---|---|---|
| T1 | Multi-source confirmed (SemMedDB ∩ CTD) | 1,026 (6.9%) |
| T2 | Top 25% single-source by composite score | 3,558 (23.9%) |
| T3 | Bottom 75% single-source | 10,282 (69.2%) |

T1 entities are confirmed by both automated NLP extraction from 30M abstracts (SemMedDB) and human expert curation (CTD) — the strongest available evidence without manual annotation.

**2. Predicate Expression Library — Predicate list**

`predicate_expression_library_clean.csv` — 813 causal predicate expressions extracted from SemMedDB PREDICATION_AUX sentence offsets. Covers VERB, ADJ, and COMPLEX role types. Top expressions: *induced* (989,246 occurrences), *caused* (315,149), *cause* (134,758), *induce* (108,306).

**3. CVD Anchor Set — Object list**

`03_cvd_anchor_cuis.csv` — 873 UMLS CUIs defining cardiovascular disease outcomes, derived from MeSH C14 tree traversal. Defines what the RF entities cause or predispose to.

### Pipeline — Run Order

```bash
python S0_analyse_databases.py         # ~34 min  — database audit (read-only)
python S1a_build_predicate_library.py  # ~21 min  — predicate library
python S1b_build_candidates.py         # ~7 min   — candidate pool (22,495 candidates)
python S3_filter_candidates.py         # <1 min   — filtering (22,495 → 14,866)
python S4_assign_tiers.py              # <1 min   — T1/T2/T3 assignment
python S2_visualise_signal_space.py    #  ~5 min  — 8 signal space figures (run after S3+S4)
```

### Filtering Summary

| Filter | Rule | Removed | Remaining |
|---|---|---|---|
| Input | — | — | 22,495 |
| CVD anchor removal | CUI in 873 CVD anchor set | 526 (2.3%) | 21,969 |
| Semantic type filter | 21 incompatible UMLS STY types | 5,562 (24.7%) | 16,407 |
| Par:chd ratio filter | 0 < par/(par+chd) < 0.20 | 1,541 (6.9%) | 14,866 |

### Key Design Decisions

- **T1 bypasses scoring.** Multi-source confirmation is a qualitatively different evidence class. Scoring T1 on the same scale as T2 would conflate two distinct evidence types.
- **Composite score = geometric mean of within-stratum percentile ranks.** Raw signal values are not comparable across sources. Percentile ranks normalise scale. Geometric mean requires balanced evidence on both signals.
- **Null-STY entities (681) pass the semantic type filter.** These are deprecated UMLS CUIs — removing them would silently discard valid candidates that failed normalisation, a pipeline error rather than an entity property.
- **Par:chd = 0 entities (3,859) pass the ratio filter.** These have no MRREL data, typically newer or less-studied concepts. Removing them biases against emerging RF candidates.

---

## Environment

```
Python 3.10
PyTorch 2.6.0+cu118
HuggingFace Transformers 5.2.0
GLiNER
spaCy
fasttext
pandas, numpy, scipy, matplotlib
ahocorasick (pyahocorasick)
```

Developed and run on CSIR-IGIB DGX cluster — 8× Tesla V100-SXM2-32GB.

---

## Citation / Attribution

If you use this code or the lexicon outputs in your work, please cite:

> Manan Vangani. *Computational Methods to Mine Named Entity Recognition (NER) from Scientific Literature for Cardiovascular Disease Risk Factors.* Dissertation, Amity University Noida / CSIR-IGIB, 2026.

---

## Contact

**Manan Vangani**  
Integrated B.Tech + M.Tech Biotechnology, Amity University Noida  
CSIR-IGIB Dissertation Project, 2025–2026  
[linkedin.com/in/manan-vangani-924271227](https://linkedin.com/in/manan-vangani-924271227)
