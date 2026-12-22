import io
import json
import os
import sys
import joblib
import pandas as pd
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from charts import make_chart
from preprocessing import engineer_features, score_all_windows, score_window, validate_columns


os.chdir(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)


# ---------------------------------------------------------
# 1) Load the model files
# ---------------------------------------------------------
for name in ["lstm_autoencoder.keras", "scaler.pkl", "config.json"]:
    if not os.path.exists("models/" + name):
        print("\nERROR: the file models/" + name + " is missing.")
        sys.exit()

model = load_model("models/lstm_autoencoder.keras")
scaler = joblib.load("models/scaler.pkl")
config = json.load(open("models/config.json"))

FEATURES = config["features"]
SEQUENCE_LENGTH = config["sequence_length"]
THRESHOLD = config["threshold"]


# ---------------------------------------------------------
# 2) Helpers: score a table of prices and prepare page data
# ---------------------------------------------------------
def score_table(engineered):
    return score_all_windows(
        model=model,
        scaler=scaler,
        features=FEATURES,
        sequence_length=SEQUENCE_LENGTH,
        threshold=THRESHOLD,
        engineered_df=engineered,
    )


def find_events(results):
    """Group anomaly days that are close together into one event."""
    events = []
    last_date = None

    for r in results:
        if not r["is_anomaly"]:
            continue
        date = pd.Timestamp(r["date"])

        # more than 7 days since the last anomaly day? start a new event
        if last_date is None or (date - last_date).days > 7:
            events.append({"start": r["date"], "end": r["date"], "days": 0, "peak": 0})

        events[-1]["end"] = r["date"]
        events[-1]["days"] += 1
        events[-1]["peak"] = round(max(events[-1]["peak"], r["reconstruction_error"]), 4)
        last_date = date

    return events


def make_page_data(results):
    dates = [r["date"] for r in results]
    errors = [r["reconstruction_error"] for r in results]
    closes = [r["close"] for r in results]
    flags = [r["is_anomaly"] for r in results]

    return {
        "total": len(results),
        "flagged": sum(flags),
        "error_chart": make_chart(dates, errors, flags, "Reconstruction error", THRESHOLD),
        "price_chart": make_chart(dates, closes, flags, "Close price"),
        "events": find_events(results),
    }


# ---------------------------------------------------------
# 3) Historical results (worked out ONCE, when the server starts)
# ---------------------------------------------------------
print("Calculating historical results... please wait a moment.")

history = engineer_features(pd.read_csv("dataset/SPX.csv"))
history_results = score_table(history)

# keep only the last 20% (the test period the model never trained on)
start = int(len(history_results) * 0.8)
HISTORICAL = make_page_data(history_results[start:])

print("Ready! Open http://127.0.0.1:5000")


# ---------------------------------------------------------
# 4) The page
# ---------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    data = None
    error = None

    # POST = the person pressed the "Analyze" button
    if request.method == "POST":
        file = request.files.get("file")

        if file is None or not file.filename.lower().endswith(".csv"):
            error = "Please choose a .csv file."
        else:
            try:
                raw = pd.read_csv(io.BytesIO(file.read()))
                missing = validate_columns(raw)
                if missing:
                    error = "Missing column(s): " + ", ".join(missing)
                else:
                    engineered = engineer_features(raw)
                    latest_error, latest_is_anomaly = score_window(
                        model=model,
                        scaler=scaler,
                        features=FEATURES,
                        sequence_length=SEQUENCE_LENGTH,
                        threshold=THRESHOLD,
                        engineered_df=engineered,
                    )
                    data = make_page_data(score_table(engineered))
                    data["filename"] = file.filename
                    data["latest_error"] = round(latest_error, 4)
                    data["latest_is_anomaly"] = latest_is_anomaly
            except ValueError as e:
                error = str(e)        # e.g. "Need at least 30 rows..."
            except Exception:
                error = "Could not read that file. Check the columns contain numbers and dates."

    return render_template(
        "index.html",
        data=data,
        error=error,
        historical=HISTORICAL,
        threshold=round(THRESHOLD, 4),
    )


if __name__ == "__main__":
    app.run(port=5000)