from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.aggregate import aggregate_topic_volume, aggregate_trends, explain_shifts, key_findings
from pipeline.io import load_reddit_csv
from pipeline.sentiment import add_sentiment
from pipeline.topics import add_topics


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze timestamped Reddit posts/comments.")
    parser.add_argument("--input", required=True, help="Raw Kaggle CSV")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    parser.add_argument("--keyword", default=None, help="Optional case-insensitive text filter")
    parser.add_argument("--frequency", choices=["D", "W"], default="W")
    parser.add_argument("--min-topic-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Optional development row limit")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    posts = load_reddit_csv(args.input, keyword=args.keyword)
    if args.limit:
        posts = posts.head(args.limit)
    posts = add_sentiment(posts)
    posts, topic_info = add_topics(posts, "models/bertopic", args.min_topic_size)
    trends = aggregate_trends(posts, args.frequency)
    topic_trends = aggregate_topic_volume(posts, args.frequency)
    shifts = explain_shifts(posts, trends)

    posts.to_parquet(output / "posts.parquet", index=False)
    trends.to_csv(output / "sentiment_trends.csv", index=False)
    topic_trends.to_csv(output / "topic_trends.csv", index=False)
    topic_info.to_csv(output / "topics.csv", index=False)
    shifts.to_csv(output / "sentiment_shifts.csv", index=False)
    (output / "findings.md").write_text(
        "# Key findings\n\n" + "\n".join(f"{number}. {finding}" for number, finding in enumerate(key_findings(posts, trends, shifts), 1)) + "\n",
        encoding="utf-8",
    )
    print(f"Processed {len(posts):,} documents into {output}")


if __name__ == "__main__":
    main()
