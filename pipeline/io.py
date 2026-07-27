from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


TEXT_COLUMNS = ("text", "comment_body", "title", "body", "content", "selftext")
DATE_COLUMNS = ("created_utc", "created_at", "timestamp", "date", "datetime")


def _first_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lookup = {str(column).lower().strip(): column for column in frame.columns}
    return next((lookup[name] for name in candidates if name in lookup), None)


def _parse_dates(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.8:
        unit = "ms" if numeric.dropna().median() > 10_000_000_000 else "s"
        return pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def load_reddit_csv(path: str | Path, keyword: str | None = None) -> pd.DataFrame:
    """Load common Reddit/Kaggle schemas into id, text, created_at, subreddit."""
    frame = pd.read_csv(path, low_memory=False)
    text_col = _first_column(frame, TEXT_COLUMNS)
    date_col = _first_column(frame, DATE_COLUMNS)
    if not text_col or not date_col:
        raise ValueError(
            f"Could not identify text/date columns. Found: {list(frame.columns)}; "
            f"expected one of {TEXT_COLUMNS} and {DATE_COLUMNS}. "
            "A real timestamp is required for trend analysis; use scripts/download_kaggle.py "
            "to fetch the supported timestamped dataset."
        )
    text = frame[text_col].fillna("").astype(str)
    if text_col == "title":
        body_col = "selftext" if "selftext" in frame.columns else "body" if "body" in frame.columns else None
        if body_col:
            text = (text + ". " + frame[body_col].fillna("").astype(str)).str.strip(". ")
    raw_score = frame["score"] if "score" in frame.columns else pd.Series(0, index=frame.index)
    result = pd.DataFrame({
        "id": frame.get("id", frame.get("comment_id", pd.Series(range(len(frame))))).astype(str),
        "text": text.str.replace(r"\s+", " ", regex=True).str.strip(),
        "created_at": _parse_dates(frame[date_col]),
        "subreddit": frame.get("subreddit", "unknown"),
        "score": pd.to_numeric(raw_score, errors="coerce").fillna(0),
    })
    result = result[result["text"].str.len().ge(5) & result["created_at"].notna()]
    result = result.drop_duplicates(subset=["id", "text"]).sort_values("created_at")
    if keyword:
        result = result[result["text"].str.contains(re.escape(keyword), case=False, na=False)]
    return result.reset_index(drop=True)
