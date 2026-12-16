import streamlit as st  # Web framework for building the interactive ML dashboard
import pandas as pd  # Loads and aggregates forecast and historical CSV files
import plotly.express as px  # Creates interactive hoverable line and bar charts

# Configure browser tab title and wide layout
st.set_page_config(page_title="Retail Demand Forecaster", layout="wide")

# Dashboard header and description
st.title("Retail Sales Demand & Top-Product Forecaster")
st.markdown("30-Day Global LightGBM Inventory Forecast & Top-Selling Product Leaderboard")

# Cache data loading so switching filters does not reload CSV files repeatedly
@st.cache_data
def load_data():
    hist = pd.read_csv("historical_sales.csv", parse_dates=["date"])  # Loads past sales
    forecast = pd.read_csv("future_forecasts.csv", parse_dates=["date"])  # Loads 30-day predictions
    return hist, forecast

hist_df, forecast_df = load_data()

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
st.sidebar.header("Dashboard Controls")
top_n = st.sidebar.slider("Leaderboard Top N Products", min_value=5, max_value=50, value=10)
selected_product = st.sidebar.selectbox(
    "Select Product for Trajectory Chart",
    options=sorted(forecast_df["product_id"].unique())
)

# ==========================================
# TOP KPI METRICS ROW
# ==========================================
# Aggregate 30-day predicted volume per product and sort highest to lowest
leaderboard = (
    forecast_df.groupby("product_id", as_index=False)["predicted_sales"]
    .sum()
    .rename(columns={"predicted_sales": "total_30d_units"})
    .sort_values("total_30d_units", ascending=False)
    .reset_index(drop=True)
)
leaderboard["rank"] = leaderboard.index + 1  # Assigns 1-based ranking

col1, col2, col3 = st.columns(3)  # Creates 3 equal-width metric cards
col1.metric("Top Predicted Product", leaderboard.loc[0, "product_id"])
col2.metric("Top Product 30-Day Volume", f"{leaderboard.loc[0, 'total_30d_units']:,.0f} units")
col3.metric("Total Store 30-Day Demand", f"{leaderboard['total_30d_units'].sum():,.0f} units")

st.divider()  # Adds a clean horizontal line separator

# ==========================================
# MAIN VISUALIZATIONS (2 COLUMNS)
# ==========================================
left_col, right_col = st.columns([1, 1.3])  # Makes right chart slightly wider than left table

with left_col:
    st.subheader(f"Top {top_n} Products Leaderboard (Next 30 Days)")
    top_table = leaderboard[["rank", "product_id", "total_30d_units"]].head(top_n)
    st.dataframe(top_table, use_container_width=True, hide_index=True)  # Interactive sortable table

with right_col:
    st.subheader(f"Daily Demand Trajectory: {selected_product}")
    
    # Filter last 60 days of actual history for visual context
    prod_hist = hist_df[hist_df["product_id"] == selected_product].tail(60).copy()
    prod_hist["type"] = "Actual Historical Sales"
    prod_hist = prod_hist.rename(columns={"sales": "units"})
    
    # Filter 30 days of future predictions for the selected product
    prod_fore = forecast_df[forecast_df["product_id"] == selected_product].copy()
    prod_fore["type"] = "30-Day Forecast (LightGBM)"
    prod_fore = prod_fore.rename(columns={"predicted_sales": "units"})
    
    # Combine actuals and forecast into one DataFrame for Plotly
    chart_df = pd.concat([prod_hist[["date", "units", "type"]], prod_fore[["date", "units", "type"]]])
    
    # Render interactive Plotly line chart
    fig = px.line(
        chart_df,
        x="date",
        y="units",
        color="type",
        markers=True,
        color_discrete_map={
            "Actual Historical Sales": "#636EFA",
            "30-Day Forecast (LightGBM)": "#EF553B"
        }
    )
    fig.update_layout(xaxis_title="Date", yaxis_title="Daily Units Sold", legend_title="")
    st.plotly_chart(fig, use_container_width=True)
