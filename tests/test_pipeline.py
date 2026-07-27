import pandas as pd

from pipeline.aggregate import aggregate_topic_volume, aggregate_trends, key_findings
from pipeline.io import load_reddit_csv
from pipeline.sentiment import label_from_compound


def test_vader_threshold_labels():
    assert label_from_compound(0.05) == "positive"
    assert label_from_compound(-0.05) == "negative"
    assert label_from_compound(0.0) == "neutral"


def test_aggregations():
    frame = pd.DataFrame({
        "id": ["a", "b", "c"],
        "created_at": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-09"], utc=True),
        "sentiment_compound": [0.5, -0.5, 0.2],
        "sentiment": ["positive", "negative", "positive"],
        "topic_id": [0, 0, 1],
        "topic_name": ["homework", "homework", "writing"],
    })
    trends = aggregate_trends(frame, "W")
    topics = aggregate_topic_volume(frame, "W")
    assert trends["post_count"].sum() == 3
    assert topics["post_count"].sum() == 3
    findings = key_findings(frame, trends, pd.DataFrame())
    assert len(findings) == 3
    assert "homework" in findings[0]


def test_loader_prefers_title_when_body_is_sparse(tmp_path):
    source = tmp_path / "reddit.csv"
    pd.DataFrame({
        "title": ["First title", "Second title"],
        "body": [None, "Extra body"],
        "created_utc": [1_700_000_000, 1_700_000_001],
    }).to_csv(source, index=False)
    loaded = load_reddit_csv(source)
    assert len(loaded) == 2
    assert loaded.loc[1, "text"] == "Second title. Extra body"
