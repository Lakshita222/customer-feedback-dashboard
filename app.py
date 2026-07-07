"""
Customer Feedback Analysis Dashboard
--------------------------------------
A Streamlit dashboard for exploring customer feedback data:
- CSV upload
- Rating distribution
- Sentiment analysis (lexicon-based, no external model download needed)
- Monthly trend analysis
- Region filter
- Clean, card-based UI

Run with:
    streamlit run app.py
"""

import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------------
# Page configuration & global style
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1F2937;
        margin-bottom: 0rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1rem 1rem 0.5rem 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #F3F4F6;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
    }
    .block-container {
        padding-top: 1.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------------
# Lightweight lexicon-based sentiment analyzer (no model download required)
# --------------------------------------------------------------------------------
POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved", "loves",
    "happy", "fantastic", "wonderful", "best", "perfect", "nice", "helpful",
    "friendly", "fast", "easy", "smooth", "satisfied", "recommend", "pleased",
    "impressive", "quality", "efficient", "responsive", "reliable", "clean",
    "affordable", "convenient", "outstanding", "superb", "delight", "delighted",
    "enjoy", "enjoyed", "brilliant", "solid", "polite", "professional", "quick",
    "worth", "comfortable", "seamless", "flawless", "top", "positive"
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "horrible", "hate", "hated", "worst",
    "disappointed", "disappointing", "slow", "rude", "unhelpful", "broken",
    "issue", "issues", "problem", "problems", "complaint", "complain", "late",
    "delay", "delayed", "difficult", "confusing", "expensive", "overpriced",
    "waste", "annoying", "frustrated", "frustrating", "faulty", "defective",
    "unacceptable", "refund", "cancel", "cancelled", "error", "errors", "bug",
    "bugs", "crash", "crashed", "useless", "disgusting", "negative", "never",
    "not", "dislike", "damaged", "missing", "failed", "fail"
}

NEGATIONS = {"not", "no", "never", "n't", "cannot", "cant", "won't", "wont"}


def clean_text(text: str) -> list:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return text.split()


def analyze_sentiment(text: str):
    """Simple rule-based polarity score in range [-1, 1] with negation handling."""
    if text is None or str(text).strip() == "" or str(text).lower() == "nan":
        return 0.0, "Neutral"

    tokens = clean_text(text)
    score = 0
    negate = False

    for i, tok in enumerate(tokens):
        if tok in NEGATIONS:
            negate = True
            continue
        polarity = 0
        if tok in POSITIVE_WORDS:
            polarity = 1
        elif tok in NEGATIVE_WORDS:
            polarity = -1

        if polarity != 0:
            if negate:
                polarity *= -1
                negate = False
            score += polarity

    # normalize by token count (bounded)
    norm = score / max(1, np.sqrt(len(tokens)))
    norm = max(-1.0, min(1.0, norm / 2))

    if norm > 0.1:
        label = "Positive"
    elif norm < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    return round(norm, 3), label


@st.cache_data(show_spinner=False)
def run_sentiment_pipeline(series: pd.Series):
    results = series.fillna("").apply(analyze_sentiment)
    scores = results.apply(lambda x: x[0])
    labels = results.apply(lambda x: x[1])
    return scores, labels


# --------------------------------------------------------------------------------
# Data loading / synthetic sample
# --------------------------------------------------------------------------------
REQUIRED_COLS_HINT = """
Your CSV should ideally contain columns similar to:
- **date** (or feedback_date) — e.g. 2024-01-15
- **rating** — numeric, e.g. 1-5
- **region** — e.g. North, South, East, West
- **feedback** (or review/comment/text) — free text feedback
- **customer_name** (optional)
- **product** (optional)

Missing columns will be auto-generated or handled gracefully where possible.
"""


@st.cache_data(show_spinner=False)
def generate_sample_data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "East", "West", "Central"]
    products = ["Alpha Plan", "Beta Plan", "Gamma Plan", "Delta Plan"]

    positive_samples = [
        "Great service, very happy with the support team.",
        "Amazing product quality, I love it!",
        "Excellent experience, fast delivery and friendly staff.",
        "The app is smooth and easy to use, highly recommend.",
        "Fantastic value for money, will buy again.",
        "Customer support was helpful and quick to resolve my issue.",
    ]
    negative_samples = [
        "Terrible experience, the product arrived broken.",
        "Very disappointed with the slow and rude customer service.",
        "Had a lot of issues with billing, quite frustrating.",
        "The app keeps crashing, really annoying bug.",
        "Overpriced for such poor quality, would not recommend.",
        "Delayed delivery and no response from support, unacceptable.",
    ]
    neutral_samples = [
        "The product works as expected, nothing special.",
        "Average experience overall, could be better.",
        "It's okay, does the job for now.",
        "Received the order on time, standard packaging.",
    ]

    all_samples = positive_samples + negative_samples + neutral_samples
    weights = (
        [3] * len(positive_samples)
        + [2] * len(negative_samples)
        + [1] * len(neutral_samples)
    )
    weights = np.array(weights) / sum(weights)

    dates = pd.date_range(end=datetime.today(), periods=n, freq="D")
    dates = rng.choice(dates, size=n)

    feedback_text = rng.choice(all_samples, size=n, p=weights)
    ratings = []
    for txt in feedback_text:
        if txt in positive_samples:
            ratings.append(rng.integers(4, 6))
        elif txt in negative_samples:
            ratings.append(rng.integers(1, 3))
        else:
            ratings.append(rng.integers(2, 5))

    df = pd.DataFrame({
        "date": dates,
        "customer_name": [f"Customer {i+1}" for i in range(n)],
        "region": rng.choice(regions, size=n),
        "product": rng.choice(products, size=n),
        "rating": ratings,
        "feedback": feedback_text,
    })
    df = df.sort_values("date").reset_index(drop=True)
    return df


def find_column(df, candidates):
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    return None


@st.cache_data(show_spinner=False)
def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    date_col = find_column(df, ["date", "feedback_date", "created_at", "timestamp", "review_date"])
    rating_col = find_column(df, ["rating", "score", "stars", "star_rating"])
    region_col = find_column(df, ["region", "location", "state", "country", "area"])
    text_col = find_column(df, ["feedback", "review", "comment", "comments", "text", "review_text", "message"])
    name_col = find_column(df, ["customer_name", "name", "customer", "user"])
    product_col = find_column(df, ["product", "category", "product_name", "service"])

    rename_map = {}
    if date_col:
        rename_map[date_col] = "date"
    if rating_col:
        rename_map[rating_col] = "rating"
    if region_col:
        rename_map[region_col] = "region"
    if text_col:
        rename_map[text_col] = "feedback"
    if name_col:
        rename_map[name_col] = "customer_name"
    if product_col:
        rename_map[product_col] = "product"

    df = df.rename(columns=rename_map)

    # Ensure required columns exist
    if "date" not in df.columns:
        df["date"] = pd.date_range(end=datetime.today(), periods=len(df), freq="D")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = df["date"].fillna(pd.Timestamp(datetime.today()))

    if "rating" not in df.columns:
        df["rating"] = np.nan
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    if "region" not in df.columns:
        df["region"] = "Unspecified"
    df["region"] = df["region"].fillna("Unspecified").astype(str)

    if "feedback" not in df.columns:
        text_like_cols = [c for c in df.columns if df[c].dtype == object]
        df["feedback"] = df[text_like_cols[0]] if text_like_cols else ""
    df["feedback"] = df["feedback"].fillna("").astype(str)

    if "customer_name" not in df.columns:
        df["customer_name"] = [f"Customer {i+1}" for i in range(len(df))]

    if "product" not in df.columns:
        df["product"] = "General"
    df["product"] = df["product"].fillna("General").astype(str)

    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["month_label"] = df["date"].dt.strftime("%b %Y")

    return df


# --------------------------------------------------------------------------------
# Sidebar — data source & filters
# --------------------------------------------------------------------------------
st.sidebar.title("📁 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload feedback CSV", type=["csv"])
use_sample = False

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {len(raw_df)} rows from uploaded file.")
    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")
        st.stop()
else:
    st.sidebar.info("No file uploaded — using sample data.")
    with st.sidebar.expander("Expected CSV format"):
        st.markdown(REQUIRED_COLS_HINT)
    raw_df = generate_sample_data()
    use_sample = True

df = standardize_dataframe(raw_df)

# Run sentiment analysis (cached)
with st.spinner("Analyzing sentiment..."):
    df["sentiment_score"], df["sentiment_label"] = run_sentiment_pipeline(df["feedback"])

# --------------------------------------------------------------------------------
# Sidebar — Filters
# --------------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.title("🔍 Filters")

regions = sorted(df["region"].dropna().unique().tolist())
selected_regions = st.sidebar.multiselect("Region", options=regions, default=regions)

min_date, max_date = df["date"].min(), df["date"].max()
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date(),
)

rating_min, rating_max = int(np.nanmin(df["rating"])) if df["rating"].notna().any() else 1, \
                          int(np.nanmax(df["rating"])) if df["rating"].notna().any() else 5
selected_rating_range = st.sidebar.slider(
    "Rating range", min_value=1, max_value=max(5, rating_max),
    value=(min(rating_min, 1), max(rating_max, 5))
)

sentiment_options = ["Positive", "Neutral", "Negative"]
selected_sentiments = st.sidebar.multiselect("Sentiment", options=sentiment_options, default=sentiment_options)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit, Pandas, NumPy & Plotly")

# Apply filters
mask = (
    df["region"].isin(selected_regions)
    & df["sentiment_label"].isin(selected_sentiments)
    & df["rating"].between(selected_rating_range[0], selected_rating_range[1], inclusive="both")
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
    mask &= (df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)

filtered_df = df[mask].copy()

# --------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------
st.markdown('<div class="main-title">📊 Customer Feedback Analysis Dashboard</div>', unsafe_allow_html=True)
subtitle = "Sample dataset (upload your own CSV from the sidebar)" if use_sample else "Analysis of your uploaded feedback data"
st.markdown(f'<div class="sub-title">{subtitle}</div>', unsafe_allow_html=True)

if filtered_df.empty:
    st.warning("No records match the selected filters. Try widening your filter selection.")
    st.stop()

# --------------------------------------------------------------------------------
# KPI row
# --------------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

avg_rating = filtered_df["rating"].mean()
total_reviews = len(filtered_df)
pos_pct = (filtered_df["sentiment_label"] == "Positive").mean() * 100
neg_pct = (filtered_df["sentiment_label"] == "Negative").mean() * 100
top_region = filtered_df["region"].value_counts().idxmax() if not filtered_df.empty else "-"

col1.metric("Total Feedback", f"{total_reviews:,}")
col2.metric("Average Rating", f"{avg_rating:.2f} ⭐" if pd.notna(avg_rating) else "N/A")
col3.metric("Positive Sentiment", f"{pos_pct:.1f}%")
col4.metric("Negative Sentiment", f"{neg_pct:.1f}%")
col5.metric("Top Region", top_region)

st.markdown("")

# --------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------
tab_overview, tab_sentiment, tab_trend, tab_data = st.tabs(
    ["⭐ Rating Distribution", "💬 Sentiment Analysis", "📈 Monthly Trend", "🗂️ Raw Data"]
)

CHART_TEMPLATE = "plotly_white"
COLOR_SEQ = px.colors.qualitative.Set2

# ---- Tab 1: Rating Distribution ----
with tab_overview:
    c1, c2 = st.columns([1.3, 1])

    with c1:
        rating_counts = (
            filtered_df["rating"].dropna().astype(int).value_counts().sort_index()
        )
        fig_rating = px.bar(
            x=rating_counts.index,
            y=rating_counts.values,
            labels={"x": "Rating", "y": "Number of Reviews"},
            title="Rating Distribution",
            color=rating_counts.index,
            color_continuous_scale="Blues",
            text=rating_counts.values,
        )
        fig_rating.update_layout(template=CHART_TEMPLATE, coloraxis_showscale=False, showlegend=False)
        fig_rating.update_traces(textposition="outside")
        st.plotly_chart(fig_rating, use_container_width=True)

    with c2:
        region_rating = filtered_df.groupby("region")["rating"].mean().sort_values(ascending=False)
        fig_region_rating = px.bar(
            x=region_rating.values,
            y=region_rating.index,
            orientation="h",
            labels={"x": "Average Rating", "y": "Region"},
            title="Average Rating by Region",
            color=region_rating.values,
            color_continuous_scale="Blues",
        )
        fig_region_rating.update_layout(template=CHART_TEMPLATE, coloraxis_showscale=False)
        st.plotly_chart(fig_region_rating, use_container_width=True)

    fig_box = px.box(
        filtered_df.dropna(subset=["rating"]),
        x="region",
        y="rating",
        color="region",
        title="Rating Spread by Region",
        color_discrete_sequence=COLOR_SEQ,
    )
    fig_box.update_layout(template=CHART_TEMPLATE, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

# ---- Tab 2: Sentiment Analysis ----
with tab_sentiment:
    c1, c2 = st.columns([1, 1.3])

    with c1:
        sentiment_counts = filtered_df["sentiment_label"].value_counts()
        color_map = {"Positive": "#22C55E", "Neutral": "#9CA3AF", "Negative": "#EF4444"}
        fig_pie = px.pie(
            names=sentiment_counts.index,
            values=sentiment_counts.values,
            title="Overall Sentiment Split",
            color=sentiment_counts.index,
            color_discrete_map=color_map,
            hole=0.45,
        )
        fig_pie.update_traces(textinfo="percent+label")
        fig_pie.update_layout(template=CHART_TEMPLATE)
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        sentiment_region = (
            filtered_df.groupby(["region", "sentiment_label"]).size().reset_index(name="count")
        )
        fig_stack = px.bar(
            sentiment_region,
            x="region",
            y="count",
            color="sentiment_label",
            title="Sentiment by Region",
            color_discrete_map=color_map,
            barmode="stack",
        )
        fig_stack.update_layout(template=CHART_TEMPLATE, legend_title_text="Sentiment")
        st.plotly_chart(fig_stack, use_container_width=True)

    fig_scatter = px.scatter(
        filtered_df,
        x="rating",
        y="sentiment_score",
        color="sentiment_label",
        color_discrete_map=color_map,
        title="Rating vs Sentiment Score",
        labels={"sentiment_score": "Sentiment Score (-1 to 1)"},
        hover_data=["region", "product"] if "product" in filtered_df.columns else None,
        opacity=0.7,
    )
    fig_scatter.update_layout(template=CHART_TEMPLATE)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Sample Feedback by Sentiment")
    sel_sentiment_view = st.radio("View examples of:", sentiment_options, horizontal=True)
    examples = (
        filtered_df[filtered_df["sentiment_label"] == sel_sentiment_view]
        .sort_values("sentiment_score", ascending=(sel_sentiment_view == "Negative"))
        .head(5)[["date", "region", "rating", "feedback", "sentiment_score"]]
    )
    st.dataframe(examples, use_container_width=True, hide_index=True)

# ---- Tab 3: Monthly Trend ----
with tab_trend:
    monthly = (
        filtered_df.groupby("month")
        .agg(avg_rating=("rating", "mean"), total_reviews=("rating", "count"))
        .reset_index()
        .sort_values("month")
    )
    monthly_sentiment = (
        filtered_df.groupby(["month", "sentiment_label"]).size().reset_index(name="count")
    )

    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=monthly["month"], y=monthly["avg_rating"],
            mode="lines+markers", name="Average Rating",
            line=dict(color="#3B82F6", width=3),
        )
    )
    fig_trend.update_layout(
        title="Average Rating Over Time",
        template=CHART_TEMPLATE,
        yaxis_title="Average Rating",
        xaxis_title="Month",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    fig_volume = px.bar(
        monthly, x="month", y="total_reviews",
        title="Feedback Volume by Month",
        labels={"total_reviews": "Number of Reviews", "month": "Month"},
        color_discrete_sequence=["#6366F1"],
    )
    fig_volume.update_layout(template=CHART_TEMPLATE)
    st.plotly_chart(fig_volume, use_container_width=True)

    color_map = {"Positive": "#22C55E", "Neutral": "#9CA3AF", "Negative": "#EF4444"}
    fig_month_sentiment = px.area(
        monthly_sentiment, x="month", y="count", color="sentiment_label",
        title="Sentiment Trend Over Time",
        color_discrete_map=color_map,
        groupnorm=None,
    )
    fig_month_sentiment.update_layout(template=CHART_TEMPLATE, legend_title_text="Sentiment")
    st.plotly_chart(fig_month_sentiment, use_container_width=True)

# ---- Tab 4: Raw Data ----
with tab_data:
    st.subheader("Filtered Dataset")
    st.write(f"Showing {len(filtered_df)} of {len(df)} total records.")
    display_cols = [c for c in ["date", "customer_name", "region", "product",
                                 "rating", "feedback", "sentiment_label", "sentiment_score"]
                     if c in filtered_df.columns]
    st.dataframe(filtered_df[display_cols].sort_values("date", ascending=False), use_container_width=True, hide_index=True)

    csv_export = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Filtered Data as CSV",
        data=csv_export,
        file_name="filtered_feedback.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Customer Feedback Analysis Dashboard · Built with Streamlit, Pandas, NumPy & Plotly")
