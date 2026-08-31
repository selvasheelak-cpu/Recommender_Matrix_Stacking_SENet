from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd


POS_WORDS = {
    "excellent", "great", "good", "perfect", "love", "amazing", "satisfied",
    "recommended", "recommend", "best", "useful", "happy", "quality", "worth"
}
NEG_WORDS = {
    "bad", "poor", "terrible", "awful", "broken", "damaged", "hate",
    "waste", "worst", "disappointed", "fake", "useless", "refund"
}


@dataclass(frozen=True)
class ReliabilityConfig:
    base_score: float = 1.0
    min_review_chars: int = 20
    short_review_penalty: float = 0.20
    exact_duplicate_penalty: float = 0.25
    near_duplicate_penalty: float = 0.15
    rating_text_mismatch_penalty: float = 0.20
    duplicate_user_item_penalty: float = 0.25
    burst_posting_penalty: float = 0.15
    repetitive_user_template_penalty: float = 0.10
    minimum_score: float = 0.10
    near_duplicate_similarity: float = 0.92
    burst_window_hours: int = 1
    burst_count_threshold: int = 8


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def lexicon_polarity(text: str) -> float:
    tokens = normalize_text(text).split()
    if not tokens:
        return 0.0
    pos = sum(t in POS_WORDS for t in tokens)
    neg = sum(t in NEG_WORDS for t in tokens)
    return (pos - neg) / max(1, pos + neg)


def rating_text_mismatch(rating: float, polarity: float) -> bool:
    if rating >= 4 and polarity < -0.20:
        return True
    if rating <= 2 and polarity > 0.20:
        return True
    return False


def near_duplicate_flags(texts: pd.Series, threshold: float = 0.92) -> np.ndarray:
    """
    Conservative near-duplicate screening within hash buckets.
    It avoids an O(n^2) all-pairs comparison by only comparing texts with the
    same first 32 normalized characters and similar length.
    """
    norm = texts.fillna("").map(normalize_text)
    buckets: dict[str, list[int]] = {}
    flags = np.zeros(len(norm), dtype=bool)
    for pos, text in enumerate(norm.tolist()):
        key = f"{text[:32]}::{len(text)//20}"
        bucket = buckets.setdefault(key, [])
        for prev in bucket[-20:]:
            other = norm.iloc[prev]
            if text and other and SequenceMatcher(None, text, other).ratio() >= threshold:
                flags[pos] = True
                break
        bucket.append(pos)
    return flags


def burst_flags(df: pd.DataFrame, window_hours: int, count_threshold: int) -> np.ndarray:
    flags = np.zeros(len(df), dtype=bool)
    if "timestamp" not in df or df["timestamp"].isna().all():
        return flags

    work = df[["user_id", "timestamp"]].copy()
    work["_pos"] = np.arange(len(work))
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    for _, g in work.dropna(subset=["timestamp"]).groupby("user_id"):
        if len(g) < count_threshold:
            continue
        g = g.sort_values("timestamp")
        times = g["timestamp"].astype("int64").to_numpy()
        positions = g["_pos"].to_numpy()
        left = 0
        window_ns = int(window_hours * 3600 * 1e9)
        for right in range(len(g)):
            while times[right] - times[left] > window_ns:
                left += 1
            if right - left + 1 >= count_threshold:
                flags[positions[left:right + 1]] = True
    return flags


def repetitive_user_template_flags(df: pd.DataFrame) -> np.ndarray:
    flags = np.zeros(len(df), dtype=bool)
    norm = df["review_text"].fillna("").map(normalize_text)
    for _, idx in df.groupby("user_id").groups.items():
        idx = list(idx)
        if len(idx) < 3:
            continue
        prefixes = [norm.iloc[i][:40] for i in idx]
        counts = Counter(p for p in prefixes if p)
        repeated = {p for p, c in counts.items() if c >= 3}
        for i in idx:
            if norm.iloc[i][:40] in repeated:
                flags[i] = True
    return flags


def score_reviews(df: pd.DataFrame, cfg: ReliabilityConfig) -> tuple[pd.DataFrame, dict]:
    required = {"user_id", "item_id", "rating", "review_text"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for reliability screening: {sorted(missing)}")

    out = df.reset_index(drop=True).copy()
    out["normalized_review_text"] = out["review_text"].fillna("").map(normalize_text)
    out["text_polarity"] = out["review_text"].fillna("").map(lexicon_polarity)

    short = out["normalized_review_text"].str.len().to_numpy() < cfg.min_review_chars
    exact_dup = out["normalized_review_text"].duplicated(keep=False).to_numpy()
    near_dup = near_duplicate_flags(out["review_text"], cfg.near_duplicate_similarity)
    mismatch = np.array([
        rating_text_mismatch(float(r), float(p))
        for r, p in zip(out["rating"], out["text_polarity"])
    ])
    duplicate_user_item = out.duplicated(["user_id", "item_id"], keep=False).to_numpy()
    burst = burst_flags(out, cfg.burst_window_hours, cfg.burst_count_threshold)
    repetitive = repetitive_user_template_flags(out)

    out["flag_short_review"] = short
    out["flag_exact_duplicate"] = exact_dup
    out["flag_near_duplicate"] = near_dup
    out["flag_rating_text_mismatch"] = mismatch
    out["flag_duplicate_user_item"] = duplicate_user_item
    out["flag_burst_posting"] = burst
    out["flag_repetitive_template"] = repetitive

    score = np.full(len(out), cfg.base_score, dtype=float)
    score -= short * cfg.short_review_penalty
    score -= exact_dup * cfg.exact_duplicate_penalty
    score -= near_dup * cfg.near_duplicate_penalty
    score -= mismatch * cfg.rating_text_mismatch_penalty
    score -= duplicate_user_item * cfg.duplicate_user_item_penalty
    score -= burst * cfg.burst_posting_penalty
    score -= repetitive * cfg.repetitive_user_template_penalty
    out["reliability_score"] = np.clip(score, cfg.minimum_score, 1.0)

    flag_cols = [c for c in out.columns if c.startswith("flag_")]
    summary = {
        "rows": int(len(out)),
        "mean_reliability": float(out["reliability_score"].mean()) if len(out) else None,
        "min_reliability": float(out["reliability_score"].min()) if len(out) else None,
        "max_reliability": float(out["reliability_score"].max()) if len(out) else None,
        "flag_rates": {c: float(out[c].mean()) for c in flag_cols},
    }
    return out, summary
