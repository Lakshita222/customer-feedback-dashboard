# 📊 Customer Feedback Analysis Dashboard

A clean, interactive Streamlit dashboard for analyzing customer feedback data.

🔗 **Live App:** [customer-feedback-dashboard.streamlit.app](https://customer-feedback-dashboard-hcjllja3ldaxuwszrdcme9.streamlit.app/)

## Features
- **CSV Upload** — upload your own feedback data, or explore the app with built-in sample data
- **Rating Distribution** — bar charts, average rating by region, and rating spread (box plots)
- **Sentiment Analysis** — lexicon-based sentiment scoring (Positive / Neutral / Negative), pie chart, sentiment-by-region breakdown, rating-vs-sentiment scatter plot, and sample feedback viewer
- **Monthly Trend Analysis** — average rating over time, feedback volume by month, sentiment trend over time
- **Region Filter** — plus filters for date range, rating range, and sentiment
- **Clean UI** — card-style KPIs, tabbed layout, custom styling

No external API keys or model downloads are required — sentiment analysis uses a lightweight built-in keyword-based algorithm with negation handling.

## Run Locally

1. Clone the repo:
   ```bash
   git clone https://github.com/Lakshita222/customer-feedback-dashboard.git
   cd customer-feedback-dashboard
   ```

2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Mac/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the app:
   ```bash
   streamlit run app.py
   ```

5. Open the URL shown in your terminal (usually `http://localhost:8501`).

## CSV Format

Upload a CSV with columns similar to (names are auto-detected, case-insensitive):

| Column | Alternatives accepted | Description |
|---|---|---|
| `date` | feedback_date, created_at, timestamp, review_date | Date of feedback |
| `rating` | score, stars, star_rating | Numeric rating (e.g. 1–5) |
| `region` | location, state, country, area | Customer region |
| `feedback` | review, comment, comments, text, review_text, message | Free-text feedback |
| `customer_name` | name, customer, user | Customer name (optional) |
| `product` | category, product_name, service | Product/category (optional) |

If a column is missing, the app will generate reasonable defaults so the dashboard still works.

A sample file `sample_feedback.csv` is included for quick testing — upload it from the sidebar.

## Project Structure
```
customer-feedback-dashboard/
├── app.py                  # Main Streamlit application
├── requirements.txt         # Python dependencies
├── sample_feedback.csv      # Example dataset to test the dashboard
└── README.md                # This file
```

## Deployment
This app is deployed on [Streamlit Community Cloud](https://share.streamlit.io). Any changes pushed to the `main` branch on GitHub are automatically reflected on the live app after a redeploy.