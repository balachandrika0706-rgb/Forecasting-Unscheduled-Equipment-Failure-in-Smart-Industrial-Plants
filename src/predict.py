
import pickle
import pandas as pd
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_model.pkl"


# Load the saved model bundle
with open(MODEL_PATH, "rb") as file:
    model_bundle = pickle.load(file)


model = model_bundle["model"]
THRESHOLD = model_bundle["threshold"]

INPUT_COLUMNS = model_bundle["input_columns"]


def prepare_input(input_data):
    """
    Validate input and prepare equipment data
    for model prediction.
    """

    input_df = pd.DataFrame([input_data])

    missing_columns = [
        col for col in INPUT_COLUMNS
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input columns: {missing_columns}"
        )

    input_df = input_df[INPUT_COLUMNS].copy()

    # Convert observation date
    input_df["observation_date"] = pd.to_datetime(
        input_df["observation_date"],
        errors="raise"
    )

    # Extract date features
    input_df["year"] = input_df["observation_date"].dt.year
    input_df["month"] = input_df["observation_date"].dt.month
    input_df["day_of_week"] = (
        input_df["observation_date"].dt.day_of_week
    )
    input_df["day_of_year"] = (
        input_df["observation_date"].dt.day_of_year
    )

    input_df = input_df.drop(
        columns=["observation_date"]
    )

    return input_df


def predict_equipment_failure(input_data):
    """
    Predict whether equipment will experience
    an unscheduled failure within the next 7 days.
    """

    prepared_data = prepare_input(input_data)

    failure_probability = model.predict_proba(
        prepared_data
    )[0][1]

    prediction = int(
        failure_probability >= THRESHOLD
    )

    return {
        "prediction": prediction,
        "result": (
            "Failure predicted within 7 days"
            if prediction == 1
            else "No failure predicted within 7 days"
        ),
        "failure_probability": round(
            float(failure_probability), 4
        ),
        "threshold": THRESHOLD
    }


def predict_from_csv(file_path):
    """
    Generate predictions for multiple equipment records.
    """

    input_df = pd.read_csv(file_path)

    missing_columns = [
        col for col in INPUT_COLUMNS
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input columns: {missing_columns}"
        )

    input_df = input_df[INPUT_COLUMNS].copy()

    input_df["observation_date"] = pd.to_datetime(
        input_df["observation_date"],
        errors="raise"
    )

    input_df["year"] = input_df["observation_date"].dt.year
    input_df["month"] = input_df["observation_date"].dt.month
    input_df["day_of_week"] = (
        input_df["observation_date"].dt.day_of_week
    )
    input_df["day_of_year"] = (
        input_df["observation_date"].dt.day_of_year
    )

    input_df = input_df.drop(
        columns=["observation_date"]
    )

    probabilities = model.predict_proba(input_df)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    results = pd.DataFrame({
        "failure_probability": probabilities,
        "prediction": predictions
    })

    results["result"] = results["prediction"].map({
        0: "No failure predicted within 7 days",
        1: "Failure predicted within 7 days"
    })

    return results
