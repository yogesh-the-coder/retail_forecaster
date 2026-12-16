import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import joblib

# ==========================================
# STEP 1: LOAD REAL KAGGLE RETAIL DATASET
# ==========================================
def load_kaggle_data(filepath="train.csv", store_id=1):
    # Read the Kaggle CSV and parse the 'date' column as datetime objects
    df = pd.read_csv(filepath, parse_dates=["date"])
    
    # Filter for a single store (e.g., Store 1) so each product has 1 daily time series
    # Alternative: Use df.groupby(["date", "item"], as_index=False)["sales"].sum() for chain-wide totals
    df = df[df["store"] == store_id].copy()
    
    # Format item IDs to clean strings (e.g., 1 -> "ITEM_01") so LightGBM treats them as categories
    df["product_id"] = "ITEM_" + df["item"].astype(str).str.zfill(2)
    
    # Keep only the 3 core columns required by the downstream pipeline
    df = df[["date", "product_id", "sales"]].sort_values(["product_id", "date"]).reset_index(drop=True)
    return df

# ==========================================
# STEP 2: FEATURE ENGINEERING (NO LEAKAGE)
# ==========================================
def create_features(df):
    df = df.copy()
    df = df.sort_values(["product_id", "date"]).reset_index(drop=True)
    
    # Calendar features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 4).astype(int)
    
    # Categorical product ID
    df["product_id_cat"] = df["product_id"].astype("category")
    
    # Safe >= 30-day lags for direct 30-day multi-horizon forecasting
    df["lag_30"] = df.groupby("product_id")["sales"].shift(30)
    df["lag_37"] = df.groupby("product_id")["sales"].shift(37)
    df["rolling_mean_7_lag30"] = (
        df.groupby("product_id")["sales"]
        .transform(lambda x: x.shift(30).rolling(window=7).mean())
    )
    return df

# ==========================================
# STEP 3: TRAIN-TEST SPLIT & MODEL TRAINING
# ==========================================
def run_pipeline():
    raw_df = load_kaggle_data("train.csv", store_id=1)  # Loads 50 real products across 5 years
    featured_df = create_features(raw_df)
    model_df = featured_df.dropna().reset_index(drop=True)
    
    features = [
        "product_id_cat", "day_of_week", "day_of_month", 
        "month", "is_weekend", "lag_30", "lag_37", "rolling_mean_7_lag30"
    ]
    target = "sales"
    
    # Chronological 30-day validation split
    cutoff_date = model_df["date"].max() - pd.Timedelta(days=30)
    train_df = model_df[model_df["date"] <= cutoff_date]
    test_df = model_df[model_df["date"] > cutoff_date]
    
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    
    test_preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_preds)
    print(f"Validation MAE across 50 real products: {mae:.2f} units/day")
    
    # ==========================================
    # STEP 4: FORECAST NEXT 30 FUTURE DAYS
    # ==========================================
    last_date = raw_df["date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq="D")
    products = raw_df["product_id"].unique()
    
    future_rows = pd.DataFrame(
        [(d, p) for p in products for d in future_dates],
        columns=["date", "product_id"]
    )
    future_rows["sales"] = np.nan
    
    combined_df = pd.concat([raw_df, future_rows], ignore_index=True)
    combined_featured = create_features(combined_df)
    
    future_X = combined_featured[combined_featured["date"] > last_date].copy()
    future_X["predicted_sales"] = np.maximum(0, model.predict(future_X[features])).round(1)
    
    joblib.dump(model, "lgbm_forecaster.pkl")
    raw_df.to_csv("historical_sales.csv", index=False)
    future_X[["date", "product_id", "predicted_sales"]].to_csv("future_forecasts.csv", index=False)
    print("Saved model and real dataset forecasts successfully!")

if __name__ == "__main__":
    run_pipeline()
