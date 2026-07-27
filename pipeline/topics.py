from __future__ import annotations

from pathlib import Path

import pandas as pd


def add_topics(
    frame: pd.DataFrame,
    model_dir: str | Path | None = None,
    min_topic_size: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit BERTopic and return document assignments plus topic metadata."""
    from bertopic import BERTopic

    if len(frame) < 5:
        raise ValueError("BERTopic needs at least five valid documents.")
    effective_min = min(min_topic_size, max(2, len(frame) // 5))
    model = BERTopic(
        language="english",
        min_topic_size=effective_min,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, probabilities = model.fit_transform(frame["text"].tolist())
    result = frame.copy()
    result["topic_id"] = topics
    result["topic_probability"] = probabilities if probabilities is not None else pd.NA
    info = model.get_topic_info().rename(columns={"Topic": "topic_id", "Name": "topic_name"})
    names = info.set_index("topic_id")["topic_name"]
    result["topic_name"] = result["topic_id"].map(names).fillna("Outlier")
    if model_dir:
        target = Path(model_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(target), serialization="safetensors", save_ctfidf=True)
    return result, info

