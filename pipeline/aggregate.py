from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_trends(frame: pd.DataFrame, frequency: str = "W") -> pd.DataFrame:
    data = frame.copy()
    data["period"] = pd.to_datetime(data["created_at"], utc=True).dt.tz_convert(None).dt.to_period(frequency).dt.start_time
    trend = data.groupby("period", as_index=False).agg(
        post_count=("id", "count"),
        mean_sentiment=("sentiment_compound", "mean"),
        positive_share=("sentiment", lambda values: (values == "positive").mean()),
        negative_share=("sentiment", lambda values: (values == "negative").mean()),
    )
    trend["sentiment_change"] = trend["mean_sentiment"].diff()
    rolling = trend["sentiment_change"].rolling(8, min_periods=3)
    scale = rolling.std().replace(0, np.nan)
    trend["shift_zscore"] = (trend["sentiment_change"] - rolling.mean()) / scale
    trend["is_shift"] = trend["shift_zscore"].abs().ge(2)
    return trend


def aggregate_topic_volume(frame: pd.DataFrame, frequency: str = "W") -> pd.DataFrame:
    data = frame.copy()
    data["period"] = pd.to_datetime(data["created_at"], utc=True).dt.tz_convert(None).dt.to_period(frequency).dt.start_time
    return data.groupby(["period", "topic_id", "topic_name"], as_index=False).agg(
        post_count=("id", "count"), mean_sentiment=("sentiment_compound", "mean")
    )


def explain_shifts(frame: pd.DataFrame, trend: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    """Associate detected shifts with topics whose volume is highest nearby."""
    rows: list[dict] = []
    dated = frame.assign(created_at=pd.to_datetime(frame["created_at"], utc=True))
    for shift in trend[trend["is_shift"]].itertuples():
        center = pd.Timestamp(shift.period, tz="UTC")
        nearby = dated[dated["created_at"].between(center - pd.Timedelta(days=window_days), center + pd.Timedelta(days=window_days + 6))]
        if nearby.empty:
            continue
        coherent = nearby[nearby["topic_id"] != -1]
        candidates = coherent if not coherent.empty else nearby
        dominant = candidates.groupby(["topic_id", "topic_name"], as_index=False).agg(
            volume=("id", "count"), mean_sentiment=("sentiment_compound", "mean")
        ).sort_values("volume", ascending=False).iloc[0]
        rows.append({
            "period": shift.period,
            "sentiment_change": shift.sentiment_change,
            "shift_zscore": shift.shift_zscore,
            "dominant_topic": dominant.topic_name,
            "topic_volume": int(dominant.volume),
            "topic_sentiment": dominant.mean_sentiment,
        })
    return pd.DataFrame(rows)


def key_findings(frame: pd.DataFrame, trend: pd.DataFrame, shifts: pd.DataFrame) -> list[str]:
    """Produce concise, reproducible findings from the current artifacts."""
    topic_counts = frame[frame["topic_id"] != -1]["topic_name"].value_counts()
    if topic_counts.empty:
        topic_counts = frame["topic_name"].value_counts()
    top_topic = topic_counts.index[0]
    top_share = topic_counts.iloc[0] / max(topic_counts.sum(), 1)
    positive = (frame["sentiment"] == "positive").mean()
    negative = (frame["sentiment"] == "negative").mean()
    findings = [
        f"The largest modeled theme was '{top_topic}', representing {top_share:.1%} of non-outlier posts.",
        f"The sentiment mix was {positive:.1%} positive and {negative:.1%} negative (VADER thresholds).",
    ]
    if not shifts.empty:
        strongest = shifts.loc[shifts["shift_zscore"].abs().idxmax()]
        direction = "improved" if strongest["sentiment_change"] > 0 else "declined"
        findings.append(
            f"The strongest detected shift was the period beginning {pd.Timestamp(strongest['period']).date()}: "
            f"sentiment {direction} by {abs(strongest['sentiment_change']):.2f}, alongside '{strongest['dominant_topic']}'."
        )
    else:
        findings.append("No weekly sentiment change crossed the two-standard-deviation alert threshold.")
    return findings
