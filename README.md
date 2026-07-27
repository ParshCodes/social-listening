# Reddit Pulse 📡

### Turning thousands of Reddit posts into a clear view of sentiment, conversation themes, and emerging shifts.

Reddit Pulse is an end-to-end social listening project built in Python. It takes raw, timestamped Reddit posts, scores their sentiment, discovers themes without predefined labels, and surfaces changes over time in an interactive Streamlit dashboard.

I built it to answer the questions a brand, communications, or insights team would actually ask:

- What are people talking about?
- Is the conversation becoming more positive or negative?
- Which topic is driving a sudden change?
- What were people saying during that period?

## What it does

| Capability | Implementation |
|---|---|
| Data ingestion | Normalizes common Reddit and Kaggle CSV schemas |
| Sentiment analysis | VADER compound scores and positive/neutral/negative labels |
| Topic discovery | BERTopic with semantic embeddings and c-TF-IDF labels |
| Trend monitoring | Daily or weekly sentiment and topic-volume aggregation |
| Shift detection | Flags unusually large sentiment changes against a rolling baseline |
| Exploration | Streamlit filters for date, sentiment, topic, and post text |

## Dashboard

The dashboard brings the analysis into one place:

- a sentiment trend line with post volume in the hover details;
- a topic distribution chart;
- automatically detected sentiment shifts and the dominant topic nearby;
- a searchable post table for reviewing the conversation behind the numbers.

Each pipeline run also creates a short findings report covering the largest theme, the overall sentiment mix, and the strongest detected shift. This keeps the summary tied to the data rather than hard-coded in the app.

## Findings from the full run

The current analysis covers **5,176 posts**, with **70 discovered topics** and an overall mean sentiment of **-0.14**.

1. **COVID-19 testing was the largest coherent theme.** BERTopic's `positive / coronavirus / covid19 / test` cluster represented 8.4% of posts assigned to a topic. Even the largest cluster occupied less than one-tenth of the conversation, suggesting the dataset covers a broad mix of news rather than one overwhelmingly dominant story.
2. **Negative language substantially outweighed positive language.** VADER classified 48.2% of posts as negative and 23.5% as positive—a 24.7 percentage-point gap. That direction is plausible for a news-focused dataset, although sentiment toward an event should not be confused with sentiment toward a person or brand mentioned in it.
3. **The strongest weekly shift began March 31, 2025.** Mean sentiment improved by 0.75 versus the prior period. The nearby posts were initially associated with BERTopic's `-1` outlier bucket, whose most visible terms included “Trump.” Because `-1` is not a coherent modeled topic, this date is best treated as an investigation lead rather than an event-level explanation.

These findings are descriptive, not causal. A production analysis would inspect the posts around March 31 and compare them with a verified news-event calendar before attributing the shift to a specific event.

## How the pipeline works

```text
Kaggle CSV
    │
    ▼
Clean and normalize text + timestamps
    │
    ├──► VADER sentiment scoring
    │
    └──► BERTopic theme discovery
              │
              ▼
Daily/weekly aggregation + shift detection
              │
              ▼
Parquet/CSV artifacts → Streamlit dashboard
```

### 1. Prepare the data

The loader detects common text and timestamp fields, combines titles with post bodies, removes empty records and duplicates, and produces a consistent analysis schema.

### 2. Score sentiment

VADER assigns each post a compound score from `-1` to `1`:

- `≥ 0.05` → positive
- `≤ -0.05` → negative
- everything between → neutral

VADER is fast, transparent, and well suited to short social text. It is not perfect—sarcasm, irony, and context-heavy language can still fool it.

### 3. Discover topics

BERTopic turns sentence embeddings into clusters and generates readable topic labels using c-TF-IDF. Unlike a fixed keyword taxonomy, this lets themes emerge from the discussion itself. Topic `-1` represents posts BERTopic considers outliers.

### 4. Detect meaningful changes

The project tracks average sentiment and topic volume by day or week. It flags a shift when the period-over-period sentiment change is at least two rolling standard deviations from its recent baseline. The most active nearby topic is included as an investigative lead—not as proof that the topic caused the change.

## Dataset

The project uses the Kaggle [Reddit News Dataset](https://www.kaggle.com/datasets/assil22/reddit-news-dataset): 5,176 timestamped English-language posts from `r/news`, `r/worldnews`, and `r/politics`, spanning 2015–2025 in the downloaded version used during development.

The dataset includes titles, optional post bodies, scores, URLs, timestamps, and comment counts. It was originally collected with PRAW and is published under CC BY-NC-SA 4.0. Raw data is downloaded locally and excluded from Git so it remains governed by the source dataset's terms.

The CLI also accepts `--keyword` when the analysis needs to focus on a specific product, brand, or event.

## Run locally

Python 3.10 or 3.11 is recommended.

### 1. Create an environment

```bash
git clone <repository-url>
cd social-listening

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Download the data

```bash
python scripts/download_kaggle.py
```

Kaggle may request authentication. Follow the Kaggle API prompt if credentials are not already configured.

### 3. Run the analysis

Start with a smaller development run:

```bash
python -m pipeline.run \
  --input data/raw/reddit_news.csv \
  --frequency W \
  --limit 1000 \
  --min-topic-size 15
```

Process the complete dataset by removing `--limit 1000`. The first BERTopic run downloads an embedding model and can take several minutes.

### 4. Open the dashboard

```bash
streamlit run app/streamlit_app.py
```

Streamlit will print a local address, usually [http://localhost:8501](http://localhost:8501).

## Generated outputs

The pipeline writes reproducible artifacts to `data/processed/`:

| File | Purpose |
|---|---|
| `posts.parquet` | Post-level text, sentiment, and topic assignments |
| `sentiment_trends.csv` | Aggregated sentiment and detected shifts |
| `topic_trends.csv` | Topic volume and sentiment by period |
| `topics.csv` | BERTopic labels and metadata |
| `sentiment_shifts.csv` | Flagged dates and associated themes |
| `findings.md` | Three automatically generated findings |

The fitted BERTopic model is saved under `models/bertopic`.

## Project structure

```text
social-listening/
├── app/                 # Streamlit dashboard
├── data/
│   ├── raw/             # Downloaded source data
│   └── processed/       # Generated analysis artifacts
├── notebooks/           # Space for exploratory analysis
├── pipeline/            # Ingestion, NLP, aggregation, and CLI
├── scripts/             # Kaggle download helper
├── tests/               # Lightweight pipeline tests
└── requirements.txt
```

## Quality and limitations

Run the test suite with:

```bash
pytest -q
```

This project treats social listening as a signal, not ground truth. Reddit users are not representative of the general population; VADER can miss linguistic nuance; BERTopic labels require human review; and temporal correlation does not establish causation. In a production setting, I would add model evaluation, analyst-approved topic names, source coverage checks, and event annotations from a verified external calendar.

## Tech stack

`Python` · `pandas` · `VADER` · `BERTopic` · `Sentence Transformers` · `scikit-learn` · `Plotly` · `Streamlit` · `PyArrow`
