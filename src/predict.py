
import pickle
import pandas as pd
from pathlib import Path

# 1. Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Load trained model
with open(BASE_DIR / "models" / "final_xgboost_model.pkl", "rb") as file:
    model = pickle.load(file)

# 3. Load selected threshold
with open(BASE_DIR / "models" / "final_threshold.pkl", "rb") as file:
    threshold = pickle.load(file)

# 4. Get expected feature names from model
FEATURE_COLUMNS = model.get_booster().feature_names

print("Model loaded successfully!")
print("Threshold:", threshold)
print("Expected features:", len(FEATURE_COLUMNS))


# 5. Prediction function
def predict_failure(input_data):

    # Convert input into DataFrame
    input_df = pd.DataFrame(input_data).copy()

    # Check for missing features
    missing_features = [
        col for col in FEATURE_COLUMNS
        if col not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Arrange features in the correct order
    input_df = input_df[FEATURE_COLUMNS]

    # Generate failure probabilities
    probabilities = model.predict_proba(input_df)[:, 1]

    # Apply selected threshold
    predictions = (probabilities >= threshold).astype(int)

    # Prepare results
    results = pd.DataFrame({
        "Failure_Probability": probabilities,
        "Predicted_Failure": predictions
    })

    return results
