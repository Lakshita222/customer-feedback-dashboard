"""
Sales Dashboard - Streamlit App
--------------------------------
Run with: streamlit run sales_dashboard.py

Features:
- Revenue KPI
- Profit KPI
- Sales by Region
- Sales by Category
- Monthly Trend
- Top Products
- Interactive filters (Region, Category, Date range)
- Plotly visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ----------------------------------------------------------------------------
# Page Config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Sales Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Sample Data Generation (replace this with pd.read_csv("your_file.csv") etc.)
# ----------------------------------------------------------------------------
@st.cache_data
def generate_sample_data(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    regions = ["North", "South", "East", "West", "Central"]
    categories = ["Electronics", "Furniture", "Clothing", "Groceries", "Toys"]
    products_by_category = {
        "Electronics": ["Laptop", "Smartphone", "Headphones", "Tablet", "Smartwatch"],
        "Furniture": ["Office Chair", "Sofa", "Bookshelf", "Dining Table", "Bed Frame"],
        "Clothing": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Cap"],
        "Groceries": ["Coffee", "Rice", "Olive Oil", "Snack Pack", "Juice"],
        "Toys": ["Board Game", "Action Figure", "Puzzle", "RC Car", "Doll House"],
    }

    start_date = datetime(2024, 1, 1)
    end_date = datetime(2025, 12, 31)
    date_range_days = (end_date - start_date).days

    rows = []
    for _ in range(n_rows):
        category = rng.choice(categories)
        product = rng.choice(products_by_category[category])
        region = rng.choice(regions)
        order_date = start_date + timedelta(days=int(rng.integers(0, date_range_days)))

        unit_price = rng.uniform(10, 1200)
        quantity = int(rng.integers(1, 12))
        revenue = unit_price * quantity
        cost_ratio = rng.uniform(0.45, 0.85)  # cost as a fraction of revenue
        cost = revenue * cost_ratio
        profit = revenue - cost

        rows.append({
            "Order Date": order_date,
            "Region": region,
            "Category": category,
            "Product": product,
            "Quantity": quantity,
            "Unit Price": round(unit_price, 2),
            "Revenue": round(revenue, 2),
            "Cost": round(cost, 2),
            "Profit": round(profit, 2),
        })

    df = pd.DataFrame(rows)
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    return df


df = generate_sample_data()

# ----------------------------------------------------------------------------
# Sidebar Filters
# ----------------------------------------------------------------------------
st.sidebar.header("🔎 Filters")

min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()

date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

regions_selected = st.sidebar.multiselect(
    "Region",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique()),
)

categories_selected = st.sidebar.multiselect(
    "Category",
    options=sorted(df["Category"].unique()),
    default=sorted(df["Category"].unique()),
)

st.sidebar.markdown("---")
st.sidebar.caption("Tip: adjust filters to update all charts and KPIs instantly.")

# Handle single-date selection edge case
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_date, max_date

# ----------------------------------------------------------------------------
# Apply Filters
# ----------------------------------------------------------------------------
mask = (
    (df["Order Date"].dt.date >= start_d)
    & (df["Order Date"].dt.date <= end_d)
    & (df["Region"].isin(regions_selected))
    & (df["Category"].isin(categories_selected))
)
filtered_df = df.loc[mask].copy()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📊 Sales Performance Dashboard")
st.caption(f"Showing data from **{start_d}** to **{end_d}**")

if filtered_df.empty:
    st.warning("No data matches the selected filters. Please adjust your selections.")
    st.stop()

# ----------------------------------------------------------------------------
# KPIs
# ----------------------------------------------------------------------------
total_revenue = filtered_df["Revenue"].sum()
total_profit = filtered_df["Profit"].sum()
total_orders = len(filtered_df)
profit_margin = (total_profit / total_revenue * 100) if total_revenue else 0
avg_order_value = total_revenue / total_orders if total_orders else 0

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("💰 Total Revenue", f"${total_revenue:,.0f}")
kpi2.metric("📈 Total Profit", f"${total_profit:,.0f}")
kpi3.metric("🧾 Profit Margin", f"{profit_margin:.1f}%")
kpi4.metric("🛒 Avg Order Value", f"${avg_order_value:,.2f}")

st.markdown("---")

# ----------------------------------------------------------------------------
# Row 1: Sales by Region | Sales by Category
# ----------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Sales by Region")
    region_df = (
        filtered_df.groupby("Region", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
        .sort_values("Revenue", ascending=False)
    )
    fig_region = px.bar(
        region_df,
        x="Region",
        y="Revenue",
        color="Region",
        text_auto=".2s",
        title="Revenue by Region",
    )
    fig_region.update_layout(showlegend=False, yaxis_title="Revenue ($)")
    st.plotly_chart(fig_region, use_container_width=True)

with col2:
    st.subheader("Sales by Category")
    category_df = (
        filtered_df.groupby("Category", as_index=False)
        .agg(Revenue=("Revenue", "sum"))
        .sort_values("Revenue", ascending=False)
    )
    fig_category = px.pie(
        category_df,
        names="Category",
        values="Revenue",
        title="Revenue Share by Category",
        hole=0.45,
    )
    fig_category.update_traces(textinfo="percent+label")
    st.plotly_chart(fig_category, use_container_width=True)

# ----------------------------------------------------------------------------
# Row 2: Monthly Trend
# ----------------------------------------------------------------------------
st.subheader("Monthly Revenue & Profit Trend")
monthly_df = (
    filtered_df.groupby("Month", as_index=False)
    .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
    .sort_values("Month")
)

fig_trend = go.Figure()
fig_trend.add_trace(go.Scatter(
    x=monthly_df["Month"], y=monthly_df["Revenue"],
    mode="lines+markers", name="Revenue", line=dict(width=3),
))
fig_trend.add_trace(go.Scatter(
    x=monthly_df["Month"], y=monthly_df["Profit"],
    mode="lines+markers", name="Profit", line=dict(width=3, dash="dash"),
))
fig_trend.update_layout(
    xaxis_title="Month",
    yaxis_title="Amount ($)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_trend, use_container_width=True)

# ----------------------------------------------------------------------------
# Row 3: Top Products
# ----------------------------------------------------------------------------
st.subheader("Top 10 Products by Revenue")
top_products = (
    filtered_df.groupby("Product", as_index=False)
    .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"), Quantity=("Quantity", "sum"))
    .sort_values("Revenue", ascending=False)
    .head(10)
)
fig_top_products = px.bar(
    top_products.sort_values("Revenue"),
    x="Revenue",
    y="Product",
    orientation="h",
    color="Revenue",
    color_continuous_scale="Blues",
    text_auto=".2s",
    title="Top 10 Products",
)
fig_top_products.update_layout(yaxis_title="", xaxis_title="Revenue ($)")
st.plotly_chart(fig_top_products, use_container_width=True)

# ----------------------------------------------------------------------------
# Data Table (optional expand)
# ----------------------------------------------------------------------------
with st.expander("📋 View Filtered Raw Data"):
    st.dataframe(
        filtered_df.sort_values("Order Date", ascending=False),
        use_container_width=True,
    )
    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data as CSV",
        data=csv,
        file_name="filtered_sales_data.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Built with Streamlit & Plotly · Sample data is randomly generated for demonstration.")