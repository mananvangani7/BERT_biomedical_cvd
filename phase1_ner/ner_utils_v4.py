"""
ner_utils_v4.py  —  Shared utilities for CVD NER Phase 1
=========================================================
Environment : CVD_NER_26  (Python 3.10, PyTorch 2.6, transformers 4.57.6)

CHANGES FROM v3:
  - TRUNCATION FIX: run_ner_pipeline() uses the tokenizer's offset_mapping to
    find the correct character boundary for 512 tokens, then slices text there.
    The old text[:512] was treating a TOKEN count as a CHARACTER count, cutting
    every abstract after ~80 words. Full abstracts are now processed correctly.
    Note: truncation/max_length cannot be passed as call-time kwargs to
    TokenClassificationPipeline in transformers 4.57.6.
  - d4data REMOVED: each entity type now has three dedicated domain-specific
    BERT models + GLiNER = 4 total votes. Threshold unchanged at 2-of-4.
  - STREAMING OUTPUT: NER scripts now write each row directly to the output CSV
    as it is processed (via open_streaming_csv / write_streaming_row). No row
    is ever held in memory beyond a single abstract. JSONL checkpoints are still
    written every CHECKPOINT_EVERY rows for --resume support (PMIDs only).
  - aggregation_strategy="first" kept throughout for consistency.

All 5 NER scripts (ner_utils_v4, gene_ner, disease_ner, chem_ner, org_ner)
import this module. Do not run directly.
"""

import os, re, json, ast, csv, logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

import pandas as pd
import torch
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING & DEVICE
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_path: str, name: str = "ner") -> logging.Logger:
    Path(os.path.dirname(log_path)).mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        sh = logging.StreamHandler()
        fh = logging.FileHandler(log_path, mode="a")
        for h in (sh, fh):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            logger.addHandler(h)
    return logger


def print_device_info(log: logging.Logger):
    log.info("=" * 60)
    log.info(f"PyTorch version : {torch.__version__}")
    log.info(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log.info(f"CUDA version    : {torch.version.cuda}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            log.info(f"  GPU {i}: {p.name}  ({p.total_memory / 1e9:.1f} GB)")
    else:
        log.warning("No GPU — running on CPU (will be slow on 584k abstracts)")
    log.info("=" * 60)


def get_device() -> int:
    return 0 if torch.cuda.is_available() else -1


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_ner_pipeline(model_path: str, device: int, log: logging.Logger):
    """
    Load a HuggingFace token-classification pipeline.
    Works for both safetensors and pickle (.bin) models on PyTorch 2.6.
    aggregation_strategy="first" is used throughout for consistency.
    """
    from transformers import pipeline as hf_pipeline
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    log.info(f"  Loading: {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_path,
        trust_remote_code=True,
        device_map="auto" if device >= 0 else "cpu",
    )
    nlp = hf_pipeline(
        "token-classification",
        model=model,
        tokenizer=tok,
        aggregation_strategy="first",
    )
    log.info(f"  OK: {model_path}")
    return nlp


def run_ner_pipeline(nlp, text: str, log: logging.Logger) -> List[Dict]:
    """
    Run one text through a HF pipeline. Returns list of entity dicts.

    TRUNCATION FIX: transformers 4.57.6 TokenClassificationPipeline does not
    accept truncation/max_length as call-time kwargs. Instead we use the
    tokenizer directly to find the safe character boundary for 512 tokens,
    then slice the text at that boundary before passing to the pipeline.
    This is correct token-aware truncation — the old text[:512] was treating
    the token limit as a character count, cutting every abstract after ~80 words.
    """
    try:
        tokenizer = nlp.tokenizer
        max_tokens = min(
            getattr(tokenizer, "model_max_length", 512),
            512
        )
        # Encode without special tokens to get token count per character
        encoded = tokenizer(text, add_special_tokens=False,
                            return_offsets_mapping=True,
                            truncation=False)
        offsets = encoded.get("offset_mapping", [])
        if offsets and len(offsets) > max_tokens - 2:  # -2 for [CLS]/[SEP]
            # Find the character end position of the last kept token
            last_char_end = offsets[max_tokens - 3][1]  # safe index
            text = text[:last_char_end]
        out = nlp(text)
        return out if isinstance(out, list) else []
    except Exception as exc:
        log.debug(f"NER error ({type(exc).__name__}): {exc}")
        return []


def load_gliner(model_path: str, log: logging.Logger):
    """Load GLiNER model. Requires PyTorch 2.6+."""
    from gliner import GLiNER
    log.info(f"  Loading GLiNER: {model_path}")
    m = GLiNER.from_pretrained(model_path)
    log.info("  GLiNER OK")
    return m


def run_gliner(model, text: str, labels: List[str],
               log: logging.Logger, threshold: float = 0.5) -> List[Dict]:
    """Run GLiNER on one text. Returns entity dicts in HF pipeline format."""
    try:
        raw = model.predict_entities(text, labels, threshold=threshold)
        spans = []
        for e in raw:
            w, s, en = e.get("text", ""), e.get("start", 0), e.get("end", 0)
            if s < en and text[s:en] == w:
                spans.append({
                    "word":         w,
                    "start":        s,
                    "end":          en,
                    "score":        float(e.get("score", 0.0)),
                    "entity_group": e.get("label", ""),
                })
        return spans
    except Exception as exc:
        log.debug(f"GLiNER error: {exc}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISATION CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

GREEK_MAP = {
    'α':'alpha','β':'beta','γ':'gamma','δ':'delta','ε':'epsilon',
    'ζ':'zeta','η':'eta','θ':'theta','ι':'iota','κ':'kappa',
    'λ':'lambda','μ':'mu','ν':'nu','ξ':'xi','π':'pi','ρ':'rho',
    'σ':'sigma','τ':'tau','υ':'upsilon','φ':'phi','χ':'chi',
    'ψ':'psi','ω':'omega',
    'Α':'Alpha','Β':'Beta','Γ':'Gamma','Δ':'Delta','Ε':'Epsilon',
    'Ζ':'Zeta','Η':'Eta','Θ':'Theta','Ι':'Iota','Κ':'Kappa',
    'Λ':'Lambda','Μ':'Mu','Ν':'Nu','Ξ':'Xi','Π':'Pi',
    'Ρ':'Rho','Σ':'Sigma','Τ':'Tau','Υ':'Upsilon','Φ':'Phi',
    'Χ':'Chi','Ψ':'Psi','Ω':'Omega',
}

DASH_RE     = re.compile(r'[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]')
BOUNDARY_RE = re.compile(r'^[\s.,;:!?\'"`()\[\]{}/\\-]+|[\s.,;:!?\'"`()\[\]{}/\\-]+$')
DOSAGE_RE   = re.compile(
    r'\s+\d+\.?\d*\s*(?:mg|μg|mcg|mmol|mmol/L|mL|IU|ng|pg|g/L|g|kg)\b',
    re.IGNORECASE)
LOCUS_RE    = re.compile(r'\s+\d{1,2}[pq]\d{1,2}(?:\.\d+)?$')
NEG_CUES    = re.compile(
    r'\b(no|not|without|absent|absence|lack|lacking|lack of|free of|'
    r'negative for|failed to|did not|does not|cannot|could not|never|'
    r'neither|nor|ruled out|excluded|denies|denying)\b',
    re.IGNORECASE)

JACCARD_THRESH = 0.5
TOTAL_MODELS   = 4   # 3 BERT + 1 GLiNER
VOTE_THRESHOLD = 2   # accept if ≥ 2 of 4 models agree

BLOCKLISTS: Dict[str, Set[str]] = {
    "gene": {
        'patients','patient','study','studies','results','result','figure',
        'methods','method','data','analysis','group','groups','model','models',
        'table','tables','control','controls','sample','samples','case','cases',
        'treatment','treatments','effect','effects','association','associations',
        'risk','risks','factor','factors','gene','genes','protein','proteins',
        'expression','level','levels','activity','function','role','type','types',
        'family','domain','region','site','sites','form','forms',
        'variant','variants','mutation','mutations',
    },
    "disease": {
        'disease','diseases','disorder','disorders','condition','conditions',
        'pathology','symptom','symptoms','syndrome','syndromes',
        'patient','patients','case','cases','sign','signs','history',
        'complication','complications','status','event','events',
        'outcome','outcomes','study','studies','data','analysis','result','results',
    },
    "chemical": {
        'chemical','chemicals','compound','compounds','molecule','molecules',
        'drug','drugs','medication','medications','substance','substances',
        'treatment','treatments','therapy','therapies','agent','agents',
        'dose','dosage','concentration','level','levels','solution','extract',
        'study','studies','data','analysis','sample','samples',
    },
    "organism": {
        'organism','organisms','species','animal','animals','bacteria',
        'strain','strains','model','models','cell','cells','line','lines',
        'type','types','sample','samples','group','groups',
        'subject','subjects','patient','patients','study','studies',
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING STATS COUNTER
# ─────────────────────────────────────────────────────────────────────────────

class RunningStats:
    def __init__(self):
        self._d: Dict[str, int] = {}

    def inc(self, key: str, n: int = 1):
        self._d[key] = self._d.get(key, 0) + n

    def get(self, key: str) -> int:
        return self._d.get(key, 0)

    def log_summary(self, log: logging.Logger, label: str = ""):
        log.info(f"  Stats{(' — ' + label) if label else ''}:")
        for k, v in sorted(self._d.items()):
            log.info(f"    {k:<45}: {v:>10,}")


# ─────────────────────────────────────────────────────────────────────────────
# ABBREVIATION EXPANSION  (Schwartz-Hearst lightweight)
# ─────────────────────────────────────────────────────────────────────────────

def extract_abbreviations(text: str) -> Dict[str, str]:
    abbrevs: Dict[str, str] = {}
    pat = re.compile(r'([A-Za-z][^\(]{2,60}?)\s*\(([A-Z][A-Za-z0-9\-]{1,10})\)')
    for m in pat.finditer(text):
        long_form  = m.group(1).strip()
        short_form = m.group(2).strip()
        lf_chars   = [w[0].lower() for w in long_form.split() if w]
        sf_chars   = list(short_form.lower())
        if len(sf_chars) >= 2:
            matched = lf_idx = 0
            for sc in sf_chars:
                while lf_idx < len(lf_chars):
                    if lf_chars[lf_idx] == sc:
                        matched += 1; lf_idx += 1; break
                    lf_idx += 1
            if matched >= len(sf_chars) * 0.5:
                abbrevs[short_form] = long_form
    return abbrevs


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1 — ENTITY CLEANING
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CleanedEntity:
    word:          str
    start:         int
    end:           int
    score:         float
    model_idx:     int
    norm_word:     str  = ""
    expanded_word: str  = ""   # abbreviation expansion (e.g. "HTN" → "hypertension")
    locus:         str  = ""
    dosage:        str  = ""
    offset_ok:     bool = True


def normalise_for_clustering(word: str) -> str:
    w = DASH_RE.sub('-', word)
    w = ''.join(GREEK_MAP.get(c, c) for c in w)
    return w.lower().strip()


def _balanced_parens(s: str) -> bool:
    d = 0
    for c in s:
        if c == '(':   d += 1
        elif c == ')':
            d -= 1
            if d < 0: return False
    return d == 0


def clean_entity(ent: Dict, text: str, model_idx: int, entity_type: str,
                 abbrevs: Optional[Dict[str, str]] = None,
                 strip_dosage: bool = False, strip_locus: bool = False,
                 stats: Optional[RunningStats] = None) -> Optional[CleanedEntity]:
    """Layer 1 cleaning. Returns CleanedEntity or None if span is discarded."""
    word = ent.get("word", "").strip()
    if not word:
        if stats: stats.inc("l1_drop_empty_word")
        return None

    start = ent.get("start", 0)
    end   = ent.get("end",   len(word))
    if start < 0 or end > len(text) or start >= end:
        if stats: stats.inc("l1_drop_bad_offsets")
        return None

    try:    offset_ok = (text[start:end] == word)
    except: offset_ok = False

    w = BOUNDARY_RE.sub('', word)
    if not w:
        if stats: stats.inc("l1_drop_empty_after_boundary")
        return None
    if all(c in '()[]{}' for c in w) and not _balanced_parens(w):
        if stats: stats.inc("l1_drop_unbalanced_parens")
        return None

    dosage_str = ""
    if strip_dosage:
        dm = DOSAGE_RE.search(w)
        if dm:
            dosage_str = dm.group().strip()
            w = DOSAGE_RE.sub('', w).strip()
            if stats: stats.inc("l1_dosage_stripped")

    locus_str = ""
    if strip_locus:
        lm = LOCUS_RE.search(w)
        if lm:
            locus_str = lm.group().strip()
            w = LOCUS_RE.sub('', w).strip()
            if stats: stats.inc("l1_locus_stripped")

    if not w or len(w) < 2:
        if stats: stats.inc("l1_drop_too_short")
        return None

    # Pure numeric
    if re.fullmatch(r'\d+\.?\d*', w):
        if stats: stats.inc("l1_drop_pure_numeric")
        return None

    norm_w = normalise_for_clustering(w)
    bl = BLOCKLISTS.get(entity_type, set())
    if w.lower() in bl or norm_w in bl:
        if stats: stats.inc("l1_drop_blocklist")
        return None

    # Use pre-computed abbreviation map (passed in from per-abstract call)
    expanded = (abbrevs or {}).get(w, "")

    return CleanedEntity(
        word=w, start=start, end=end,
        score=float(ent.get("score", 0.0)),
        model_idx=model_idx,
        norm_word=norm_w,
        expanded_word=expanded,
        locus=locus_str,
        dosage=dosage_str,
        offset_ok=offset_ok,
    )


# ─────────────────────────────────────────────────────────────────────────────
# NEGATION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

_spacy_nlp = None

def _get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            _spacy_nlp = spacy.load("en_core_web_sm")
        except Exception:
            _spacy_nlp = False
    return _spacy_nlp


def detect_negation(entities: List[CleanedEntity],
                    text: str) -> Tuple[List[CleanedEntity], List[str]]:
    nlp_sp = _get_spacy()
    if not nlp_sp:
        return entities, []
    doc   = nlp_sp(text)
    sents = [(s.start_char, s.end_char) for s in doc.sents]
    positives, negated = [], []
    for ent in entities:
        sent_text = sent_start = None
        for (ss, se) in sents:
            if ss <= ent.start < se:
                sent_text, sent_start = text[ss:se], ss
                break
        if sent_text is None:
            positives.append(ent); continue
        window = sent_text[:ent.start - sent_start]
        if NEG_CUES.search(window):
            negated.append(f"{ent.word}|{ent.start}:{ent.end}")
        else:
            positives.append(ent)
    return positives, negated


# ─────────────────────────────────────────────────────────────────────────────
# VOTING & CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def _token_set(w: str) -> set:
    return set(re.split(r'\W+', w.lower())) - {''}


def jaccard(a: str, b: str) -> float:
    sa, sb = _token_set(a), _token_set(b)
    if not sa and not sb: return 1.0
    return len(sa & sb) / len(sa | sb)


def offsets_overlap(e1: CleanedEntity, e2: CleanedEntity) -> bool:
    return e1.start < e2.end and e2.start < e1.end


def cluster_entities(ents: List[CleanedEntity]) -> List[List[CleanedEntity]]:
    clusters: List[List[CleanedEntity]] = []
    for ent in ents:
        placed = False
        for cl in clusters:
            rep = cl[0]
            if offsets_overlap(ent, rep):
                cl.append(ent); placed = True; break
            if jaccard(ent.norm_word or ent.word,
                       rep.norm_word  or rep.word) >= JACCARD_THRESH:
                cl.append(ent); placed = True; break
        if not placed:
            clusters.append([ent])
    return clusters


def vote_clusters(clusters: List[List[CleanedEntity]],
                  total_models: int = TOTAL_MODELS,
                  vote_threshold: int = VOTE_THRESHOLD) -> Tuple[List[Dict], List[Dict]]:
    accepted, all_scored = [], []
    for cl in clusters:
        contributors = list({e.model_idx for e in cl})
        vote_count   = len(contributors)
        conf         = round(vote_count / total_models, 3)
        rep          = max(cl, key=lambda e: e.score)
        entry = {
            "word":     rep.word,
            "start":    rep.start,
            "end":      rep.end,
            "score":    conf,
            "models":   sorted(contributors),
            "locus":    rep.locus,
            "dosage":   rep.dosage,
            "norm_word":   rep.norm_word,
            "expanded": rep.expanded_word,
        }
        all_scored.append(entry)
        if vote_count >= vote_threshold:
            accepted.append(entry)
    return accepted, all_scored


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2 — BOUNDARY CORRECTION (genes only, full logic for all types)
# ─────────────────────────────────────────────────────────────────────────────

_GENE_MOD_RE = re.compile(
    r'^(non[-\s]?small|non|type|subunit|receptor|binding|kinase|'
    r'factor|inhibitor|homolog|like|related|alpha|beta|gamma|'
    r'[IVX]+|[0-9]+[a-z]?|[A-Z][a-z]*)$'
)


def _tok_spans(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r'\S+', text)]


def _expand_gene(ent: Dict, text: str,
                 tspans: List[Tuple[int, int, str]], window: int = 3) -> Dict:
    s, e = ent['start'], ent['end']
    idxs = [i for i, (ts, te, _) in enumerate(tspans) if ts < e and te > s]
    if not idxs:
        return ent
    first, last = idxs[0], idxs[-1]
    best_s = s
    for i in range(first - 1, max(first - window - 1, -1), -1):
        ts, _, tok = tspans[i]
        if _GENE_MOD_RE.match(tok): best_s = ts
        else: break
    best_e = e
    for i in range(last + 1, min(last + window + 1, len(tspans))):
        _, te, tok = tspans[i]
        if _GENE_MOD_RE.match(tok): best_e = te
        else: break
    ent['start'], ent['end'] = best_s, best_e
    return ent


def layer2_correction(entities: List[Dict], text: str, entity_type: str) -> List[Dict]:
    tspans = _tok_spans(text)
    out = []
    for ent in entities:
        if entity_type == "gene":
            ent = _expand_gene(ent, text, tspans)
        s, e = ent['start'], ent['end']
        if 0 <= s < e <= len(text):
            ent['word'] = text[s:e]
            out.append(ent)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# UMLS LOOKUP
# ─────────────────────────────────────────────────────────────────────────────

def load_umls_lookup(path: str, log: logging.Logger) -> Dict[str, Dict]:
    """
    Load a *_umls_lookup.json produced by build_*_lookup.py.

    Build scripts write:
      {
        "lookup":          { "norm_surface_form": "CUI", ... },
        "preferred_names": { "CUI": "canonical_name", ... },
        "ambiguous_cuis":  [ "CUI", ... ]
      }

    This function merges them into a flat dict keyed by norm_surface_form:
      { "norm_surface_form": {"CUI": "...", "canonical_name": "..."}, ... }

    Returns empty dict (gracefully) if file is missing.
    """
    if not path or not os.path.exists(path):
        log.warning(f"UMLS lookup not found: {path} — UMLS columns will be empty")
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    raw_lookup  = data.get("lookup", {})
    pref_names  = data.get("preferred_names", {})

    merged: Dict[str, Dict] = {}
    for norm_form, cui in raw_lookup.items():
        merged[norm_form] = {
            "CUI":            cui,
            "canonical_name": pref_names.get(cui, ""),
        }

    log.info(f"UMLS lookup loaded: {len(merged):,} entries from {path}")
    return merged


def umls_lookup(norm_word: str, lookup: Dict[str, Dict],
                expanded_word: str = "") -> Tuple[str, str]:
    """Return (CUI, canonical_name) or ('', '') if not found.
    Tries norm_word first, then the normalised expanded_word (abbreviation expansion).
    """
    hit = lookup.get(norm_word)
    if not hit and expanded_word:
        hit = lookup.get(normalise_for_clustering(expanded_word))
    if hit:
        return hit.get("CUI", ""), hit.get("canonical_name", "")
    return "", ""


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINTING
# ─────────────────────────────────────────────────────────────────────────────

CHECKPOINT_EVERY = 2000


def save_checkpoint(rows: List[Dict], ckpt_dir: str,
                    n_total: int, log: logging.Logger):
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(ckpt_dir, f"ckpt_{n_total:08d}.jsonl")
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + '\n')
    log.info(f"  Checkpoint: {path}  ({len(rows)} rows)")


def load_done_pmids(ckpt_dir: str, log: logging.Logger) -> Set[str]:
    done: Set[str] = set()
    if not os.path.isdir(ckpt_dir):
        return done
    fnames = sorted(f for f in os.listdir(ckpt_dir) if f.endswith('.jsonl'))
    for fname in fnames:
        with open(os.path.join(ckpt_dir, fname)) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "PMID" in obj:
                        done.add(str(obj["PMID"]))
                except Exception:
                    pass
    log.info(f"Resume: {len(done):,} PMIDs already processed from {len(fnames)} checkpoint files")
    return done


def flush_checkpoints_to_csv(ckpt_dir: str, out_csv: str,
                              col_order: List[str], log: logging.Logger):
    """
    Assemble all JSONL checkpoints into the final CSV.
    Only used when streaming was not active (e.g. when appending resumed rows
    that were processed before streaming was introduced).
    """
    fnames = sorted(f for f in os.listdir(ckpt_dir) if f.endswith('.jsonl'))
    rows = []
    for fname in tqdm(fnames, desc="Reading checkpoints", unit="file"):
        with open(os.path.join(ckpt_dir, fname)) as f:
            for line in f:
                try: rows.append(json.loads(line))
                except Exception: pass
    df = pd.DataFrame(rows)
    for c in col_order:
        if c not in df.columns: df[c] = ""
    df = df[col_order]
    df.to_csv(out_csv, index=False)
    log.info(f"Final CSV written: {out_csv}  ({len(df):,} rows)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING CSV OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

def open_streaming_csv(out_csv: str, col_order: List[str],
                       append: bool = False) -> Tuple[object, csv.DictWriter]:
    """
    Open the output CSV for row-by-row streaming writes.

    Returns (file_handle, writer). The caller is responsible for closing
    the file handle when done.

    If append=True (--resume path) the file is opened in append mode and
    the header is NOT re-written. If append=False a fresh file is created
    and the header is written immediately.

    Usage:
        fh, writer = U.open_streaming_csv(OUTPUT_CSV, COL_ORDER, append=resuming)
        U.write_streaming_row(fh, writer, row_dict, COL_ORDER)
        fh.close()
    """
    Path(os.path.dirname(out_csv)).mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    fh = open(out_csv, mode, newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=col_order,
                            extrasaction="ignore", lineterminator="\n")
    if not append:
        writer.writeheader()
        fh.flush()
    return fh, writer


def write_streaming_row(fh, writer: csv.DictWriter, row: Dict,
                        col_order: List[str]):
    """
    Write one row to the streaming CSV. Missing columns are filled with "".
    Flushes the file handle after every write so the CSV is always readable
    even if the job is killed mid-run.
    """
    filled = {c: row.get(c, "") for c in col_order}
    writer.writerow(filled)
    fh.flush()



# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT FORMATTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def raw_str(ents: List[Dict]) -> str:
    return "; ".join(f"{e.get('word','')}({e.get('score',0):.2f})" for e in ents)

def word_str(ents: List[Dict]) -> str:
    return "; ".join(e.get('word','') for e in ents if e.get('word'))

def score_str(ents: List[Dict]) -> str:
    return "; ".join(f"{e.get('word','')}:{e.get('score',0):.3f}" for e in ents)

def locus_str(ents: List[Dict]) -> str:
    return "; ".join(f"{e['word']}={e['locus']}" for e in ents if e.get('locus'))

def dosage_str(ents: List[Dict]) -> str:
    return "; ".join(f"{e['word']}={e['dosage']}" for e in ents if e.get('dosage'))

def vote_dist_str(all_scored: List[Dict], total_models: int = TOTAL_MODELS) -> str:
    dist: Dict[int, int] = {}
    for e in all_scored:
        v = len(e.get("models", []))
        dist[v] = dist.get(v, 0) + 1
    return "; ".join(f"{v}/{total_models}={n}" for v, n in sorted(dist.items()))


# ─────────────────────────────────────────────────────────────────────────────
# CORPUS LOADER
# ─────────────────────────────────────────────────────────────────────────────

PASSTHROUGH_COLS = [
    "PMID", "Title", "Abstract", "Year",
    "Journal", "Journal_Abbreviation", "ISSN", "DOI",
    "Pages", "Matched_Term",
]


def load_corpus(path: str, log: logging.Logger) -> pd.DataFrame:
    log.info(f"Loading corpus: {path}")
    df = pd.read_csv(path, low_memory=False)
    log.info(f"Raw corpus shape: {df.shape}")
    rename = {}
    for c in df.columns:
        if c.lower() == "journal_abbreviation" and c != "Journal_Abbreviation":
            rename[c] = "Journal_Abbreviation"
        if c.lower() == "matched_term" and c != "Matched_Term":
            rename[c] = "Matched_Term"
    if rename:
        df = df.rename(columns=rename)
    for req in ["PMID", "Title", "Abstract", "Year"]:
        if req not in df.columns:
            raise ValueError(f"Required column missing: {req}")
    df = df.dropna(subset=["Abstract"]).reset_index(drop=True)
    df["Abstract"] = df["Abstract"].astype(str)
    df["PMID"]     = df["PMID"].astype(str)
    df["Title"]    = df["Title"].fillna("").astype(str)
    df["Year"]     = df["Year"].fillna("").astype(str)
    for c in PASSTHROUGH_COLS:
        if c not in df.columns: df[c] = ""
        else: df[c] = df[c].fillna("").astype(str)
    log.info(f"Corpus after dropna: {len(df):,} rows")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM SAMPLE PRINTER
# ─────────────────────────────────────────────────────────────────────────────

def print_random_samples(df: pd.DataFrame, entity_type: str,
                         n: int = 10, log: logging.Logger = None):
    _print = log.info if log else print
    sample = df.sample(min(n, len(df)), random_state=42)
    _print("=" * 80)
    _print(f"RANDOM SAMPLE — {entity_type.upper()}  ({len(sample)} of {len(df):,} rows)")
    _print("=" * 80)
    for _, row in sample.iterrows():
        _print(f"  PMID    : {row.get('PMID','')}")
        _print(f"  Year    : {row.get('Year','')}")
        _print(f"  Journal : {str(row.get('Journal',''))[:60]}")
        _print(f"  Title   : {str(row.get('Title',''))[:100]}")
        for col in df.columns:
            if col.startswith(entity_type + "_") or col in ("offset_failures", "processing_notes"):
                _print(f"  {col:<40}: {str(row.get(col,''))[:120]}")
        _print("-" * 80)
    _print("=" * 80)
