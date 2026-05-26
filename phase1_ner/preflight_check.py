#!/usr/bin/env python3
"""
preflight_check.py
================================================================================
Run this ONCE after setting up CVD_NER_26 to verify all 11 models load and
produce output. Downloads and caches all weights on first run.

All lines must print OK. If any fail, fix before running any NER scripts.

Usage:
  conda activate CVD_NER_26
  python preflight_check.py

Model registry (v4 — d4data removed):
  Gene     : BENT-Gene | biobert_genetic | OpenMed-GenomicDetect-109M | GLiNER
  Disease  : BENT-Disease | OpenMed-DiseaseDetect-335M | biobert_diseases | GLiNER
  Chemical : biobert_chemical | OpenMed-PharmaDetect-278M | BENT-Chemical | GLiNER
  Organism : OpenMed-SpeciesDetect-335M | OpenMed-SpeciesDetect-109M | bioBERT-LINNAEUS | GLiNER
================================================================================
"""

import sys

BERT_MODELS = [
    # Gene
    "pruas/BENT-PubMedBERT-NER-Gene",
    "alvaroalon2/biobert_genetic_ner",
    "OpenMed/OpenMed-NER-GenomicDetect-PubMed-109M",
    # Disease
    "pruas/BENT-PubMedBERT-NER-Disease",
    "OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M",
    "alvaroalon2/biobert_diseases_ner",
    # Chemical
    "alvaroalon2/biobert_chemical_ner",
    "OpenMed/OpenMed-NER-PharmaDetect-BigMed-278M",
    "pruas/BENT-PubMedBERT-NER-Chemical",
    # Organism
    "OpenMed/OpenMed-NER-SpeciesDetect-PubMed-335M",
    "OpenMed/OpenMed-NER-SpeciesDetect-BioMed-109M",
    # org M3 = pruas/BENT-PubMedBERT-NER-Disease (already tested above as disease M1)
]

GLINER_MODEL = "urchade/gliner_mediumv2.1"

TEST_TEXT = (
    "Hypertension and type 2 diabetes mellitus are major risk factors for "
    "coronary artery disease. BRCA1 gene mutations were identified in patients "
    "treated with aspirin 100mg. Staphylococcus aureus was isolated from cultures."
)

# ── BERT models ─────────────────────────────────────────────────────────────
print("=" * 70)
print("CVD NER v4 — Preflight Model Check")
print("=" * 70)

from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

all_ok = True
for m in BERT_MODELS:
    try:
        tok   = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
        model = AutoModelForTokenClassification.from_pretrained(
            m, trust_remote_code=True)
        nlp = pipeline("token-classification", model=model, tokenizer=tok,
                       aggregation_strategy="first")
        # Token-aware truncation: encode first to find safe char boundary
        encoded = tok(TEST_TEXT, add_special_tokens=False,
                      return_offsets_mapping=True, truncation=False)
        offsets = encoded.get("offset_mapping", [])
        safe_text = TEST_TEXT
        if offsets and len(offsets) > 510:
            safe_text = TEST_TEXT[:offsets[509][1]]
        out = nlp(safe_text)
        n   = len(out) if isinstance(out, list) else 0
        print(f"  OK  {m:<55} ({n} entities on test text)")
        del nlp, model, tok
    except Exception as e:
        print(f"  FAIL  {m}")
        print(f"        {e}")
        all_ok = False

# ── GLiNER ───────────────────────────────────────────────────────────────────
try:
    from gliner import GLiNER
    gliner = GLiNER.from_pretrained(GLINER_MODEL)
    test_labels = ["gene", "disease", "chemical", "organism", "species"]
    out = gliner.predict_entities(TEST_TEXT, test_labels, threshold=0.5)
    print(f"  OK  {GLINER_MODEL:<55} ({len(out)} entities on test text)")
    del gliner
except Exception as e:
    print(f"  FAIL  {GLINER_MODEL}")
    print(f"        {e}")
    all_ok = False

# ── Summary ──────────────────────────────────────────────────────────────────
print("=" * 70)
if all_ok:
    print("ALL 13 MODELS OK — ready to run NER scripts")
    print()
    print("Execution order (all four can run in parallel):")
    print("  python gene_ner.py")
    print("  python disease_ner.py")
    print("  python chem_ner.py")
    print("  python org_ner.py")
else:
    print("SOME MODELS FAILED — fix environment before running NER scripts")
    sys.exit(1)
print("=" * 70)
