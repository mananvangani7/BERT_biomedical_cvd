#!/usr/bin/env python3
"""
S1a_build_predicate_library.py
================================================================================
CVD Risk Factor Pipeline — Script 1a  [final_outcome_phase2]

PURPOSE
-------
Build the Predicate Expression Library from SemMedDB PREDICATION_AUX.

SENTENCE FILE STRUCTURE  (verified by diag_file_anatomy.py, 2026-05-07)
------------------------------------------------------------------------
The SENTENCE file is NOT consistently quoted CSV. Field count per line
ranges from 9 to 30 depending on how many commas are in the sentence text.

Fixed layout regardless of field count:
  fields[0]    = SENTENCE_ID
  fields[1]    = PMID
  fields[2]    = TYPE (ti/ab)
  fields[3]    = NUMBER
  fields[4]    = SENT_START         ← char offset where sentence begins
  fields[5:-3] = SENT_TEXT parts    ← rejoin with "," to get full sentence
  fields[-3]   = END_OFFSET         ← always a number
  fields[-2]   = ""
  fields[-1]   = ""

Correct parse:
  fields    = line.rstrip("\\n").split(",")
  sent_text = ",".join(fields[5:-3]).strip().strip('"')

WHY PREVIOUS VERSIONS FAILED
------------------------------
Method A — split(",",5) + rsplit(",",2):
  rsplit strips 2 tokens from right, but fields[5] is only the text fragment
  BEFORE the first internal comma. The rest of the sentence is in fields[6..].
  Result: sent_text is truncated. For most spans ps/pe still land correctly
  because rsplit ALSO leaves the end_offset glued to the text, making
  len(text_A) > len(correct_text). Spans near the end of the sentence then
  pass the bounds check but slice into the "end_offset" trailer, producing
  garbage like "ion ca", "to in", "ons ca".

Method B — fields[5:-3] rejoin:
  Correctly recovers the full sentence regardless of internal comma count.
  Verified on 10 ground-truth PIDs: all extractions correct, 10/10 in-bounds.
  Method B and csv.reader give identical results on all tested cases.

OFFSET METHOD  (verified on 10 ground-truth end-to-end traces)
------
  ps = int(col9)  - sent_start
  pe = int(col10) - sent_start
  expr = sent_text[ps:pe].strip().lower()

AUX ROLE GATE  (decided by diag_aux_roles.py + diag_aux_extraction.py)
------
  VERB    → kept  : cause, induce, lead, result, produce        5/5 causal
  ADJ     → kept  : induced, responsible                        5/5 causal
  COMPLEX → kept  : increase the risk, contribute to the dev.   5/5 causal
  NOM     → dropped : offsets point at noun heads — pulls in gene names,
                      acronyms, and non-predicate nominals alongside
                      legitimate forms (cause, risk factor). Too noisy.
  PREP    → dropped : due to, because of — prepositional
  INFER   → dropped : extracts subject/object fragments, 0/5 causal
  SPEC    → dropped
  MOD/HEAD→ dropped

CLEAN FILTER
------
  1. Starts with alpha
  2. Single tokens of <= 3 chars rejected  ← artifact fragments (e, ri, ca)
     Single tokens of >= 4 chars kept      ← real predicates (induced, causes)
  3. First token length > 1   ← removes offset fragments (e ri, s caus)
  4. Last token length > 1
  5. Two-token forms: freq >= 5

OUTPUTS  (all under final_outcome_phase2)
------
  libraries/predicate_expression_library.csv        — raw
  libraries/predicate_expression_library_clean.csv  — used by S5
  logs/S1a_predicate_library.log
  libraries/S1a_predicate_frequency.png

RUNTIME: ~20 min
================================================================================
"""

import csv
import logging
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE      = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
SEM_DIR   = Path("/home/satyartha.p/Manan/Pubmed_1995_2025_abst/SEM_MED")
PRED_FILE = SEM_DIR / "semmedVER43_2024_R_PREDICATION.23327.csv"
AUX_FILE  = SEM_DIR / "semmedVER43_2024_R_PREDICATION_AUX.23327.csv"
SENT_FILE = SEM_DIR / "semmedVER43_2024_R_SENTENCE.23327.csv"
OUT_DIR   = BASE / "libraries"
LOG_DIR   = BASE / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUT_RAW   = OUT_DIR / "predicate_expression_library.csv"
OUT_CLEAN = OUT_DIR / "predicate_expression_library_clean.csv"
OUT_FIG   = OUT_DIR / "S1a_predicate_frequency.png"

TARGET_PREDS  = {"CAUSES", "PREDISPOSES", "RISK_FACTOR_OF"}
# NOM dropped: produces gene names, acronyms, and non-predicate nominals
# alongside legitimate forms — too noisy to filter cleanly.
# VERB + ADJ + COMPLEX covers all genuine predicate language.
TRUSTED_ROLES = {"VERB", "ADJ", "COMPLEX"}


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_log():
    log_path = LOG_DIR / "S1a_predicate_library.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    log = logging.getLogger("S1a")
    log.setLevel(logging.INFO)
    if not log.handlers:
        for h in (logging.StreamHandler(),
                  logging.FileHandler(log_path, mode="w")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log


# ── Clean filter (unchanged from run_final_4) ─────────────────────────────────

import re as _re

# Single-token predicates that are explicitly valid.
# Everything else that is a single token is either a gene name, acronym,
# or truncated offset fragment and gets rejected.
_VALID_SINGLE = {
    # Causal verbs — all inflections
    "cause", "causes", "caused", "causing",
    "induce", "induces", "induced", "inducing",
    "lead", "leads", "led", "leading",
    "result", "results", "resulted", "resulting",
    "produce", "produces", "produced", "producing",
    "trigger", "triggers", "triggered", "triggering",
    "promote", "promotes", "promoted", "promoting",
    "contribute", "contributes", "contributed", "contributing",
    "increase", "increases", "increased", "increasing",
    "predict", "predicts", "predicted", "predicting", "predictive",
    "predispose", "predisposes", "predisposed", "predisposing",
    "precipitate", "precipitates", "precipitated", "precipitating",
    "provoke", "provokes", "provoked", "provoking",
    "evoke", "evokes", "evoked", "evoking",
    "culminate", "culminates", "culminated", "culminating",
    "generate", "generates", "generated", "generating",
    "account", "accounts", "accounted", "accounting",
    "induct", "inducts", "inducted", "inducting",
    # Participial adjectives / descriptors
    "responsible", "causative", "attributable", "secondary", "driven",
    "predisposes", "predisposing",
    # Predicate nominals that are genuinely informative
    "pathogenesis", "etiology", "aetiology", "consequence", "consequences",
    "sequel", "sequels", "genesis",
}

# Roots that must appear somewhere in a multi-token expression.
_CAUSAL_ROOTS = {
    "caus", "induc", "lead", "result", "produc", "trigger",
    "promot", "contribut", "increas", "predispos", "precipit",
    "generat", "provok", "evok", "culminat", "predict",
    "attribut", "responsibl", "driven", "risk", "predic",
    "second",
}

def _has_causal_root(expr: str) -> bool:
    e = expr.lower()
    return any(root in e for root in _CAUSAL_ROOTS)


def is_clean(expr: str, freq: int) -> bool:
    """
    Return True if the expression is a legitimate predicate phrase.

    Rules:
      1. Starts with alpha character
      2. Single tokens: must be in _VALID_SINGLE allowlist
         (blocks gene names, acronyms, truncated words like 'caus', 'induc')
      3. First token length > 1   ← removes offset fragments
      4. Last token length > 1
      5. Two-token forms: freq >= 5
      6. Multi-token: must contain at least one causal root
      7. Hyphen-prefix fragment (e-induc, n-caus): rejected
    """
    if not expr or not expr[0].isalpha():
        return False

    tokens = expr.split()

    # Rule 2: single tokens must be in explicit allowlist
    if len(tokens) == 1:
        return expr.lower() in _VALID_SINGLE

    # Rule 3 & 4
    if len(tokens[0]) == 1:
        return False
    if len(tokens[-1]) == 1:
        return False

    # Rule 5
    if len(tokens) == 2 and freq < 5:
        return False

    # Rule 6: multi-token must contain a causal root
    if not _has_causal_root(expr):
        return False

    # Rule 7: hyphen-prefix fragment (e-induc, n-caus etc.)
    if _re.match(r'^[a-z]-\w', expr):
        return False

    return True


# ── Step 1: scan PREDICATION ──────────────────────────────────────────────────

def scan_predication(log):
    log.info("Step 1: Scanning PREDICATION ...")
    pred_to_sent = {}
    pred_to_type = {}
    total = 0
    with open(PRED_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            total += 1
            try:
                row   = next(csv.reader([line]))
                ptype = row[3].strip().strip('"')
                if ptype not in TARGET_PREDS:
                    continue
                pid = row[0].strip().strip('"')
                sid = row[1].strip().strip('"')
                if pid and sid:
                    pred_to_sent[pid] = sid
                    pred_to_type[pid] = ptype
            except Exception:
                pass
            if total % 10_000_000 == 0:
                log.info(f"  {total:,} rows  {len(pred_to_sent):,} target IDs so far")
    log.info(f"  Rows scanned          : {total:,}")
    log.info(f"  Target predication IDs: {len(pred_to_sent):,}")
    log.info(f"  Unique sentence IDs   : {len(set(pred_to_sent.values())):,}")
    return pred_to_sent, pred_to_type


# ── Step 2: build sentence map ────────────────────────────────────────────────

def _parse_sentence_line(line: str):
    """
    Parse one SENTENCE file line → (sid, sent_start, sent_text) or None.

    Field count is variable (9–30+) because sentence text may contain commas.
    Last 3 fields are always: end_offset, "", "".
    First 5 fields are always: SID, PMID, TYPE, NUMBER, SENT_START.

    sent_text = rejoin of fields[5:-3] with ","
    Verified correct on 10 ground-truth cases. Method A (rsplit) fails for
    spans near the end of the sentence — it leaves end_offset glued to text,
    passing the bounds check but slicing into trailer garbage.
    """
    fields = line.rstrip("\n").split(",")
    if len(fields) < 9:
        return None
    sid = fields[0].strip().strip('"')
    sent_start_str = fields[4].strip().strip('"')
    if not sent_start_str.lstrip('-').isdigit():
        return None
    sent_start = int(sent_start_str)
    sent_text  = ",".join(fields[5:-3]).strip().strip('"')
    return sid, sent_start, sent_text


def build_sentence_map(pred_to_sent, log):
    log.info("Step 2: Building sentence map ...")
    log.info("  Parse: fields[5:-3] rejoined — verified correct for 9-30 field lines")
    needed    = set(pred_to_sent.values())
    remaining = set(needed)
    sent_map  = {}
    n = 0
    with open(SENT_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            n += 1
            try:
                parsed = _parse_sentence_line(line)
                if parsed is None:
                    continue
                sid, sent_start, sent_text = parsed
                if sid not in remaining:
                    continue
                if sent_text:
                    sent_map[sid] = (sent_start, sent_text)
                    remaining.discard(sid)
                    if not remaining:
                        break
            except Exception:
                pass
            if n % 10_000_000 == 0:
                log.info(f"  {n:,} lines  {len(sent_map):,} found")
    log.info(f"  Lines read      : {n:,}")
    log.info(f"  Sentences found : {len(sent_map):,}")
    log.info(f"  IDs not found   : {len(remaining):,}")
    return sent_map


# ── Step 3: extract predicate phrases from PREDICATION_AUX ───────────────────

def extract_predicates(pred_to_sent, pred_to_type, sent_map, log):
    log.info("Step 3: Scanning PREDICATION_AUX ...")
    log.info(f"  Trusted roles : {sorted(TRUSTED_ROLES)}")
    log.info(f"  Dropped roles : PREP INFER SPEC MOD/HEAD")

    expr_counts  = defaultdict(int)
    expr_ptype   = {}
    expr_example = {}

    n_rows         = 0
    n_hit          = 0
    n_no_sent      = 0
    n_bad          = 0
    n_empty        = 0
    n_skipped_role = 0

    role_counts  = defaultdict(int)
    role_kept    = defaultdict(int)
    role_skipped = defaultdict(int)

    with open(AUX_FILE, encoding="latin-1", errors="ignore") as f:
        for line in f:
            n_rows += 1
            try:
                row = next(csv.reader([line]))
                if len(row) < 11:
                    continue

                pid = row[1].strip().strip('"')   # col 1 = predication_id
                if pid not in pred_to_sent:
                    continue
                n_hit += 1

                role = row[8].strip().strip('"').upper()
                role_counts[role] += 1
                if role not in TRUSTED_ROLES:
                    n_skipped_role += 1
                    role_skipped[role] += 1
                    continue
                role_kept[role] += 1

                sid = pred_to_sent[pid]
                entry = sent_map.get(sid)
                if not entry:
                    n_no_sent += 1
                    continue

                sent_start, sent_text = entry

                try:
                    ps = int(row[9].strip().strip('"'))  - sent_start
                    pe = int(row[10].strip().strip('"')) - sent_start
                except ValueError:
                    n_bad += 1
                    continue

                if ps < 0 or pe > len(sent_text) or ps >= pe:
                    n_bad += 1
                    continue

                # Reject if span reaches the end of a truncated sentence.
                # SemMedDB truncates long sentences mid-word. If pe == len(sent_text)
                # and the sentence ends on an alphabetic character, the offset ran
                # off the end of a cut sentence and the extraction is unreliable.
                if pe == len(sent_text) and sent_text and sent_text[-1].isalpha():
                    n_bad += 1
                    continue

                expr = sent_text[ps:pe].strip().lower()
                if not expr:
                    n_empty += 1
                    continue

                expr_counts[expr] += 1
                if expr not in expr_ptype:
                    expr_ptype[expr]   = pred_to_type.get(pid, "")
                    expr_example[expr] = sent_text[:300]

            except Exception:
                n_bad += 1

            if n_rows % 10_000_000 == 0:
                log.info(
                    f"  {n_rows:,} AUX rows  "
                    f"{n_hit:,} hits  "
                    f"{len(expr_counts):,} unique so far"
                )

    log.info(f"  AUX rows scanned        : {n_rows:,}")
    log.info(f"  Target PRED hits        : {n_hit:,}")
    log.info(f"  Skipped (dropped role)  : {n_skipped_role:,}")
    log.info(f"  No sentence found       : {n_no_sent:,}")
    log.info(f"  Bad / out-of-bounds / truncated : {n_bad:,}")
    log.info(f"  Empty span              : {n_empty:,}")
    log.info(f"  Unique expressions      : {len(expr_counts):,}")
    log.info(f"  Role breakdown (target hits only):")
    for role in sorted(role_counts):
        kept    = role_kept.get(role, 0)
        skipped = role_skipped.get(role, 0)
        total_r = role_counts[role]
        status  = "KEPT   " if role in TRUSTED_ROLES else "SKIPPED"
        log.info(
            f"    {status}  {role:<12}  {total_r:>9,}  "
            f"(kept={kept:,}  skipped={skipped:,})"
        )

    df = pd.DataFrame([
        {
            "expression":       e,
            "frequency":        c,
            "predicate_type":   expr_ptype.get(e, ""),
            "example_sentence": expr_example.get(e, ""),
        }
        for e, c in expr_counts.items()
    ]).sort_values("frequency", ascending=False).reset_index(drop=True)

    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log = setup_log()
    t0  = time.time()

    log.info("=" * 65)
    log.info("S1a — Predicate Expression Library  [final_outcome_phase2]")
    log.info(f"  Output           : {BASE}")
    log.info(f"  Sentence parse   : fields[5:-3] rejoin (variable field count)")
    log.info(f"  Offset method    : int(col9) - sent_start, int(col10) - sent_start")
    log.info(f"  Trusted roles    : {sorted(TRUSTED_ROLES)}")
    log.info(f"  Dropped roles    : NOM PREP INFER SPEC MOD/HEAD")
    log.info(f"  Target predicates: {sorted(TARGET_PREDS)}")
    log.info(f"  Clean filter     : applied as separate output")
    log.info("=" * 65)

    pred_to_sent, pred_to_type = scan_predication(log)
    sent_map = build_sentence_map(pred_to_sent, log)
    df = extract_predicates(pred_to_sent, pred_to_type, sent_map, log)

    # ── Raw output ────────────────────────────────────────────────────────────
    df.to_csv(OUT_RAW, index=False)
    log.info(f"  Raw library : {OUT_RAW}  ({len(df):,} expressions)")

    # ── Clean output ──────────────────────────────────────────────────────────
    df["clean"] = df.apply(
        lambda r: is_clean(str(r["expression"]), int(r["frequency"])), axis=1
    )
    df_clean = df[df["clean"]].drop(columns=["clean"]).reset_index(drop=True)
    df_clean.to_csv(OUT_CLEAN, index=False)
    log.info(f"  Clean library: {OUT_CLEAN}  ({len(df_clean):,} expressions)")
    log.info(f"  Removed by clean filter: {len(df) - len(df_clean):,}")

    # ── Figure ────────────────────────────────────────────────────────────────
    if not df_clean.empty:
        fig, ax = plt.subplots(figsize=(16, 11))
        top40 = df_clean.head(40)
        ax.barh(top40["expression"][::-1], top40["frequency"][::-1], color="steelblue")
        ax.set_title("Top 40 Clean Predicate Expressions  [final_outcome_phase2]",
                     fontsize=14, pad=14)
        ax.set_xlabel("Frequency", fontsize=13)
        ax.tick_params(labelsize=9)
        plt.tight_layout(pad=2)
        fig.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    log.info("=" * 65)
    log.info("S1a COMPLETE")
    log.info(f"  Raw expressions   : {len(df):,}")
    log.info(f"  Clean expressions : {len(df_clean):,}")
    log.info(f"  Total occurrences : {int(df['frequency'].sum()):,}")
    log.info(f"  Median frequency  : {df['frequency'].median()}")
    log.info(f"  Elapsed           : {elapsed/60:.1f} min")
    log.info(f"  Top 30 clean expressions:")
    for _, r in df_clean.head(30).iterrows():
        log.info(f"    {int(r['frequency']):>10,}  {r['expression']}")
    log.info("=" * 65)


if __name__ == "__main__":
    main()