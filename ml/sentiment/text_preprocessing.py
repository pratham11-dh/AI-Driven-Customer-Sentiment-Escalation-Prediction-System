"""Text cleaning shared by training and inference.

Keep this file the single source of truth: the inference script imports the
same function, so the model never sees text cleaned differently at serving time.
"""
from __future__ import annotations

import html
import re
import unicodedata

import emoji

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w{1,30}")
WHITESPACE_RE = re.compile(r"\s+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")          # "sooooo" -> "sooo"
ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})
CONTROL_RE =re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏﻿]")


def clean_text(text: str | None, demojize: bool = True) -> str:
    """Normalise one message.

    - HTML entities decoded (&amp; -> &), Unicode NFKC normalised.
    - URLs -> "http", @handles -> "@user" (the TweetEval convention; removes PII
      and stops the model memorising specific accounts).
    - Emojis -> text aliases (":pouting_face:" -> "pouting face"), because
      DistilBERT's vocabulary maps most emojis to [UNK] and they carry sentiment.
    - Characters repeated 4+ times shortened to 3, control/zero-width chars removed,
      whitespace collapsed. Case is kept; the uncased tokenizer lowercases.
    - Punctuation such as "!" and "?" is kept: it carries sentiment.
    """
    if text is None:
        return ""
    t = html.unescape(str(text))
    # TweetEval train/validation contain literal "," and "’" escapes
    # (11% of train rows); the test split has real characters. Decode them.
    t = ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), t)
    t = unicodedata.normalize("NFKC", t)
    t = t.translate(QUOTES)
    t = CONTROL_RE.sub(" ", t)
    t = URL_RE.sub("http", t)
    t = MENTION_RE.sub("@user", t)
    if demojize:
        t = emoji.demojize(t, delimiters=(" ", " "))
        t = re.sub(r"(?<=\w)_(?=\w)", " ", t) if t else t
    t = REPEAT_CHAR_RE.sub(r"\1\1\1", t)
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


def dedup_key(text: str) -> str:
    """Key used to find duplicates: cleaned, lower-cased, punctuation-light."""
    t = clean_text(text).lower()
    t = re.sub(r"[^\w\s]", "", t)
    return WHITESPACE_RE.sub(" ", t).strip()
