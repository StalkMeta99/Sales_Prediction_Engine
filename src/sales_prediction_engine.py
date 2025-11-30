import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA

# ------------------
# Config
# ------------------

DATA_PATH = os.path.join("data", "quarterly_sales.csv")
OUTPUT_DIR = "outputs"
ARIMA_ORDER = (1, 1, 1)  # (p, d, q)
TEST_HORIZON = 4         # last N quarters used as test set
USE_LOG_TRANSFORM = True


@dataclass
class Metrics:
    mae: float
    rmse: float
    mape: float
    r2: float


# ------------------
# Utility functions
# ------------------

def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def train_test_split_time_series(df: pd.DataFrame, horizon: int):
    if len(df) <= horizon:
        raise ValueError("Not enough data points for the chosen test horizon.")
    return df.iloc[:-horizon].copy(), df.iloc[-horizon:].copy()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)
    return Metrics(mae=mae, rmse=rmse, mape=mape, r2=r2)


# ------------------
# ARIMA Model
# ------------------

def fit_arima(train_series: pd.Series):
    model = ARIMA(train_series, order=ARIMA_ORDER)
    fitted = model.fit()
    return fitted


def forecast_arima(model, steps: int) -> np.ndarray:
    forecast = model.forecast(steps=steps)
    return np.array(forecast)


# ------------------
# Plotting
# ------------------

def plot_forecasts(df: pd.DataFrame,
                   test_df: pd.DataFrame,
                   arima_pred: np.ndarray,
                   out_path: str) -> None:
    plt.figure(figsize=(10, 5))

    # Full historical data
    plt.plot(df["date"], df["sales"], label="Actual (History)")

    # ARIMA predictions for test period
    plt.plot(test_df["date"], arima_pred, marker="o", linestyle="--", label="ARIMA Forecast")

    plt.title("Quarterly Sales Forecast: ARIMA")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ------------------
# Main pipeline
# ------------------

def main():
    print("=== Sales Prediction Engine (ARIMA only) ===")

    ensure_output_dir(OUTPUT_DIR)

    # 1. Load data
    print(f"Loading data from {DATA_PATH} ...")
    df = load_data(DATA_PATH)

    print(f"Total records: {len(df)}")
    print(df.head())

    # Optional: log-transform for stability
    if USE_LOG_TRANSFORM:
        df["sales_log"] = np.log1p(df["sales"])
        target_col = "sales_log"
    else:
        target_col = "sales"

    # 2. Train/test split
    train_df, test_df = train_test_split_time_series(df[["date", target_col]], TEST_HORIZON)
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

    # 3. ARIMA
    print("\nTraining ARIMA model...")
    arima_model = fit_arima(train_df[target_col])
    print("ARIMA model fitted.")

    arima_forecast = forecast_arima(arima_model, steps=len(test_df))

    # 4. Invert log transform if used
    if USE_LOG_TRANSFORM:
        y_test = np.expm1(test_df[target_col].values)
        arima_pred = np.expm1(arima_forecast)
    else:
        y_test = test_df[target_col].values
        arima_pred = arima_forecast

    # 5. Evaluation
    print("\nEvaluating ARIMA model on test set...")

    arima_metrics = compute_metrics(y_test, arima_pred)

    print("\n=== ARIMA Metrics ===")
    print(f"MAE:  {arima_metrics.mae:.2f}")
    print(f"RMSE: {arima_metrics.rmse:.2f}")
    print(f"MAPE: {arima_metrics.mape:.2f}%")
    print(f"R²:   {arima_metrics.r2:.4f}")

    # 6. Save comparison
    comparison_df = pd.DataFrame({
        "date": test_df["date"],
        "actual_sales": y_test,
        "arima_pred": arima_pred,
    })

    comparison_csv_path = os.path.join(OUTPUT_DIR, "forecast_comparison.csv")
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"\nSaved forecast comparison to: {comparison_csv_path}")

    # 7. Plot & save
    plot_path = os.path.join(OUTPUT_DIR, "forecast_plot.png")
    full_df_for_plot = df[["date", "sales"]].copy()  # original scale
    plot_forecasts(full_df_for_plot, test_df.assign(sales=y_test), arima_pred, plot_path)
    print(f"Saved forecast plot to: {plot_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
