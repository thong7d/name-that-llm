"""Forensic stylometry feature extractor (pure numpy/pandas/re, offline-safe)."""

import re
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "char_len",
    "word_count",
    "avg_word_len",
    "sentence_count",
    "avg_sentence_words",
    "uppercase_ratio",
    "digit_ratio",
    "whitespace_ratio",
    "curly_single_quote_cnt",
    "curly_double_quote_cnt",
    "straight_single_quote_cnt",
    "straight_double_quote_cnt",
    "spaced_em_dash_cnt",
    "em_dash_cnt",
    "en_dash_cnt",
    "hyphen_cnt",
    "comma_rate",
    "period_rate",
    "semicolon_cnt",
    "colon_cnt",
    "excl_cnt",
    "quest_cnt",
    "paren_cnt",
    "newline_cnt",
    "markdown_bold_cnt",
]


def extract_stylometry_matrix(texts: pd.Series | list[str]) -> np.ndarray:
    """Extract 25 deterministic forensic stylometry features per passage."""
    rows = []
    for raw in texts:
        t = "" if raw is None else str(raw)
        n_chars = max(len(t), 1)
        words = t.split()
        n_words = max(len(words), 1)
        sentences = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sents = max(len(sentences), 1)

        n_upper = sum(1 for c in t if c.isupper())
        n_digit = sum(1 for c in t if c.isdigit())
        n_space = sum(1 for c in t if c.isspace())

        rows.append([
            float(len(t)),
            float(len(words)),
            float(sum(len(w) for w in words) / n_words),
            float(len(sentences)),
            float(len(words) / n_sents),
            float(n_upper / n_chars),
            float(n_digit / n_chars),
            float(n_space / n_chars),
            float(t.count("’") + t.count("‘")),
            float(t.count("“") + t.count("”")),
            float(t.count("'")),
            float(t.count('"')),
            float(t.count(" — ")),
            float(t.count("—")),
            float(t.count("–")),
            float(t.count("-")),
            float(t.count(",") / n_words),
            float(t.count(".") / n_words),
            float(t.count(";")),
            float(t.count(":")),
            float(t.count("!")),
            float(t.count("?")),
            float(t.count("(") + t.count(")")),
            float(t.count("\n")),
            float(t.count("**")),
        ])
    return np.asarray(rows, dtype=np.float32)
