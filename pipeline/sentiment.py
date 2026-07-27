from __future__ import annotations

import pandas as pd


def _analyzer():
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer

    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def label_from_compound(score: float) -> str:
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def add_sentiment(frame: pd.DataFrame) -> pd.DataFrame:
    """Add VADER polarity scores and standard labels to a copy of frame."""
    result = frame.copy()
    scores = result["text"].fillna("").map(_analyzer().polarity_scores).apply(pd.Series)
    scores = scores.rename(columns={name: f"sentiment_{name}" for name in scores.columns})
    result = pd.concat([result, scores], axis=1)
    result["sentiment"] = result["sentiment_compound"].map(label_from_compound)
    return result
