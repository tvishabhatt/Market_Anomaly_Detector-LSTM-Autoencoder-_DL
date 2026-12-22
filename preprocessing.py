import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def engineer_features(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    df["Daily_Return"] = df["Close"].pct_change()
    df["Price_Range_Pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["Volatility"] = df["Daily_Return"].rolling(window=10).std()
    df["Volume_Change"] = df["Volume"].pct_change()
    df["High_Low_Ratio"] = df["High"] / df["Low"] - 1
    df["Open_Close_Pct"] = (df["Close"] - df["Open"]) / df["Open"]

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df


def validate_columns(df):
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def score_window(model, scaler, features, sequence_length, threshold, engineered_df):
    """Score ONLY the most recent window (single verdict)."""
    if len(engineered_df) < sequence_length:
        raise ValueError(
            f"Need at least {sequence_length} rows after feature engineering, got {len(engineered_df)}."
        )

    window = engineered_df[features].iloc[-sequence_length:]
    window_scaled = scaler.transform(window)
    window_scaled = np.clip(window_scaled, -2, 3)
    window_scaled = window_scaled.reshape(1, sequence_length, len(features))

    recon = model.predict(window_scaled, verbose=0)
    error = float(np.mean(np.abs(window_scaled - recon)))
    return error, error > threshold


def score_all_windows(model, scaler, features, sequence_length, threshold, engineered_df):
    """Score EVERY valid window in the data (used for both historical + uploaded-file charts)."""
    X = engineered_df[features]
    X_scaled = scaler.transform(X)
    X_scaled = np.clip(X_scaled, -2, 3)

    sequences = []
    for i in range(sequence_length, len(X_scaled) + 1):
        sequences.append(X_scaled[i - sequence_length:i])
    sequences = np.array(sequences)

    if len(sequences) == 0:
        return []

    preds = model.predict(sequences, verbose=0)
    errors = np.mean(np.abs(sequences - preds), axis=(1, 2))

    results = []
    for offset, err in enumerate(errors):
        row_idx = sequence_length - 1 + offset
        date = engineered_df["Date"].iloc[row_idx]
        close = float(engineered_df["Close"].iloc[row_idx])
        results.append({
            "date": date.strftime("%Y-%m-%d"),
            "close": close,
            "reconstruction_error": float(err),
            "is_anomaly": bool(err > threshold)
        })

    return results
