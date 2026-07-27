from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="ChatGPT Reddit Listening", page_icon="📡", layout="wide")
st.title("ChatGPT on Reddit: social listening")
st.caption("VADER sentiment · BERTopic themes · weekly/daily signal monitoring")

findings_path = PROCESSED / "findings.md"
if findings_path.exists():
    with st.expander("Key findings", expanded=True):
        st.markdown(findings_path.read_text(encoding="utf-8"))


@st.cache_data
def load_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    posts = pd.read_parquet(PROCESSED / "posts.parquet")
    shifts_path = PROCESSED / "sentiment_shifts.csv"
    shifts = pd.read_csv(shifts_path, parse_dates=["period"]) if shifts_path.exists() else pd.DataFrame()
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True)
    return posts, shifts


if not (PROCESSED / "posts.parquet").exists():
    st.error("No processed data found. Run `python -m pipeline.run --input data/raw/<file>.csv` first.")
    st.stop()

posts, shifts = load_outputs()
minimum = posts["created_at"].min().date()
maximum = posts["created_at"].max().date()

with st.sidebar:
    st.header("Filters")
    date_range = st.date_input("Date range", (minimum, maximum), min_value=minimum, max_value=maximum)
    sentiments = st.multiselect("Sentiment", ["positive", "neutral", "negative"], default=["positive", "neutral", "negative"])
    topics = sorted(posts["topic_name"].dropna().unique())
    selected_topics = st.multiselect("Topics", topics, default=topics)
    frequency = st.radio("Aggregation", ["Weekly", "Daily"], horizontal=True)

start, end = date_range if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else (minimum, maximum)
filtered = posts[
    posts["created_at"].dt.date.between(start, end)
    & posts["sentiment"].isin(sentiments)
    & posts["topic_name"].isin(selected_topics)
].copy()

if filtered.empty:
    st.warning("No posts match the current filters.")
    st.stop()

period = "W-MON" if frequency == "Weekly" else "D"
filtered["period"] = filtered["created_at"].dt.tz_convert(None).dt.to_period(period).dt.start_time
trend = filtered.groupby("period", as_index=False).agg(mean_sentiment=("sentiment_compound", "mean"), posts=("id", "count"))

c1, c2, c3 = st.columns(3)
c1.metric("Posts", f"{len(filtered):,}")
c2.metric("Mean sentiment", f"{filtered['sentiment_compound'].mean():.2f}")
c3.metric("Topics", filtered["topic_id"].nunique())

st.subheader("Sentiment trend")
fig = px.line(trend, x="period", y="mean_sentiment", markers=True, hover_data=["posts"])
fig.add_hline(y=0, line_dash="dot", line_color="gray")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns([1, 1])
with left:
    st.subheader("Topic distribution")
    distribution = filtered.groupby("topic_name", as_index=False).size().sort_values("size", ascending=True)
    st.plotly_chart(px.bar(distribution, x="size", y="topic_name", orientation="h", labels={"size": "Posts", "topic_name": "Topic"}), use_container_width=True)
with right:
    st.subheader("Detected sentiment shifts")
    if shifts.empty:
        st.info("No ≥2σ shifts were detected in the selected run.")
    else:
        st.dataframe(shifts, hide_index=True, use_container_width=True)

st.subheader("Posts")
query = st.text_input("Search text")
table = filtered[filtered["text"].str.contains(query, case=False, na=False)] if query else filtered
st.dataframe(
    table[["created_at", "subreddit", "sentiment", "sentiment_compound", "topic_name", "text"]].sort_values("created_at", ascending=False),
    hide_index=True,
    use_container_width=True,
    column_config={"text": st.column_config.TextColumn(width="large"), "sentiment_compound": st.column_config.NumberColumn(format="%.2f")},
)
