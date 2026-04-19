# Biomedical NER — Cardiovascular Disease Literature (CSIR-IGIB)

Multi-phase biomedical NLP pipeline for entity extraction from cardiovascular disease (CVD) literature. Phase 1 applies a precision-focused ensemble NER pipeline across 584,342 PubMed abstracts (1995–2025). Phase 2 trains domain-specific BERT models for CVD risk factor NER on a silver-standard corpus derived from SemMedDB, CTD, and UMLS.

**Phase 1: Complete** | **Phase 2: In Progress**

---

## Repository Structure

```
phase1/
├── ner_scripts/
│   ├── ner_utils_v4.py          # Shared utilities: model loading, cleaning, voting, UMLS lookup, streaming CSV output
│   ├── preprocess_corpus.py     # Corpus preprocessing: null/short abstract removal, language filtering (fasttext),
│   │                            # PMID deduplication — 745,962 raw → 584,342 final
│   ├── preflight_check.py       # Environment check: loads all 11 BERT models + GLiNER, runs test inference
│   ├── gene_ner.py              # Gene/protein NER — 3 BERT + GLiNER ensemble, 2-of-4 vote threshold
│   ├── disease_ner.py           # Disease/disorder NER — 3 BERT + GLiNER ensemble, 2-of-4 vote threshold
│   ├── chem_ner.py              # Chemical/drug NER — 3 BERT + GLiNER ensemble, 2-of-4 vote threshold
│   ├── org_ner.py               # Organism/species NER — 2 BERT + GLiNER ensemble, 2-of-3 vote threshold
│   └── consensus_main.sh        # Slurm job submission script for HPC execution
├── umls_lookup_builders/
│   ├── build_gene_lookup.py     # Builds gene UMLS lookup JSON from MRCONSO + MRSTY (HGNC, NCI, MSH, UNIPROT, OMIM)
│   ├── build_disease_lookup.py  # Builds disease UMLS lookup JSON (SNOMEDCT_US, NCI, MSH, ICD10CM, OMIM)
│   ├── build_chem_lookup.py     # Builds chemical UMLS lookup JSON (RXNORM, NCI, MSH, CHEBI, DRUGBANK)
│   └── build_org_lookup.py      # Builds organism UMLS lookup JSON (NCBITAXON, SNOMEDCT_US, NCI, MSH)
└── logs/
    ├── preprocess_corpus.log    # Preprocessing run log with corpus reduction stats
    ├── gene_ner.log             # Gene NER run log
    ├── disease_ner.log          # Disease NER run log
    ├── chem_ner.log             # Chemical NER run log
    └── org_ner.log              # Organism NER run log
```

---

## Phase 1 — Ensemble NER Pipeline

### Corpus
584,342 PubMed abstracts (1995–2025) filtered from 745,962 raw records via fasttext language detection and PMID-level deduplication.

### Model Ensemble
Each entity type uses 3 domain-specific BERT models plus GLiNER as a fourth model. An entity is accepted only if at least 2 models agree (2-of-4 for gene/disease/chemical; 2-of-3 for organism). Accepted entities are resolved to UMLS CUIs via pre-built lookup tables.

| Entity | Models |
|---|---|
| Gene | BENT-PubMedBERT-Gene, biobert_genetic_ner, SciBERT-JNLPBA, GLiNER |
| Disease | BENT-PubMedBERT-Disease, OpenMed-DiseaseDetect-335M, biobert_diseases_ner, GLiNER |
| Chemical | biobert_chemical_ner, OpenMed-PharmaDetect-278M, BENT-PubMedBERT-Chemical, GLiNER |
| Organism | OpenMed-SpeciesDetect-335M, OpenMed-SpeciesDetect-109M, GLiNER |

### Phase 1 Results

| Entity | Abstracts with Entities | Entities Accepted | UMLS Resolved |
|---|---|---|---|
| Gene | 203,134 | 794,189 | 377,961 |
| Disease | 581,802 | 3,463,588 | 1,852,977 |
| Chemical | 269,710 | 716,814 | 506,656 |
| Organism | 220,636 | 348,104 | 162,633 |

---

## Phase 2 — CVD Risk Factor NER (In Progress)

Training domain-specific BERT models (BioBERT, PubMedBERT, UMLS-BERT) for CVD risk factor extraction on a silver-standard BIO-tagged corpus constructed from SemMedDB, CTD, and UMLS with evidence-strength-based tiering. Phase 2 scripts will be added on completion.

---

## Environment

Python 3.10, PyTorch 2.6, HuggingFace Transformers, GLiNER, spaCy, fasttext
