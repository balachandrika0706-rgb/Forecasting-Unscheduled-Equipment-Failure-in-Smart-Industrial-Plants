

import pandas as pd
from pathlib import Path

# 1. Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Load training dataset
DATA_PATH = BASE_DIR / "data" / "processed" / "IoT_Operations_training_safe.csv"

train_df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", train_df.shape)

# 3. Convert observation date
train_df["observation_date"] = pd.to_datetime(
    train_df["observation_date"]
)

# 4. Separate features and target
target_column = "unscheduled_failure_within_7d"

X = train_df.drop(columns=[
    target_column,
    "asset_id",
    "observation_date",
    "sensor_alert_rate_30d"
])

y = train_df[target_column]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# 5. Encode categorical columns
encoding_mappings = {
    "asset_age_group": {
        "New": 0, "Medium": 1, "Old": 2, "Very Old": 3
    },
    "maintenance_status": {
        "Recently Maintained": 0,
        "Moderate": 1,
        "Maintenance Due": 2,
        "Overdue": 3
    },
    "failure_history": {
        "No Previous Failure": 0,
        "Few Failures": 1,
        "Frequent Failures": 2
    },
    "current_imbalance_category": {
        "Low": 0, "Moderate": 1, "High": 2, "Very High": 3
    }
}

for column, mapping in encoding_mappings.items():
    X[column] = X[column].map(mapping)

print("\nCategorical encoding completed!")

# 6. Check missing values
print("\nTotal missing values:", X.isnull().sum().sum())

# 7. Time-based train-validation split
dates = train_df["observation_date"]
unique_dates = sorted(dates.unique())

cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
training_end = cutoff_date - pd.Timedelta(days=7)

train_mask = dates < training_end
val_mask = dates >= cutoff_date

X_subtrain = X.loc[train_mask]
y_subtrain = y.loc[train_mask]

X_val = X.loc[val_mask]
y_val = y.loc[val_mask]

# 8. Verify data
print("\nTraining Features:", X_subtrain.shape)
print("Validation Features:", X_val.shape)

print("\nTraining data types:")
print(X_subtrain.dtypes.value_counts())

print("\nValidation data types:")
print(X_val.dtypes.value_counts())

print("\nTraining missing values:", X_subtrain.isnull().sum().sum())
print("Validation missing values:", X_val.isnull().sum().sum())

print("\nTraining Last Date:", dates[train_mask].max())
print("Validation First Date:", dates[val_mask].min())


# 9. Apply Random Oversampling

from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)

X_train_ros, y_train_ros = ros.fit_resample(
    X_subtrain,
    y_subtrain
)

print("\nRandom Oversampling completed!")

print("\nBefore Oversampling:")
print(y_subtrain.value_counts())

print("\nAfter Oversampling:")
print(y_train_ros.value_counts())

print("\nOversampled Training Shape:", X_train_ros.shape)
print("Validation Shape:", X_val.shape)


# 10. Train Tuned XGBoost Model

from xgboost import XGBClassifier

best_xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

# Train the model
best_xgb_model.fit(X_train_ros, y_train_ros)

print("\nXGBoost model training completed!")
print("Best Parameters:")
print(best_xgb_model.get_params())

print("\nModel training data shape:", X_train_ros.shape)


# 11. Evaluate model on validation data

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Predict failure probabilities
y_val_prob = best_xgb_model.predict_proba(X_val)[:, 1]

# Apply selected threshold
final_threshold = 0.4

y_val_pred = (y_val_prob >= final_threshold).astype(int)

# Calculate evaluation metrics
print("\nValidation Model Evaluation")

print("Accuracy:", accuracy_score(y_val, y_val_pred))
print("Precision:", precision_score(y_val, y_val_pred))
print("Recall:", recall_score(y_val, y_val_pred))
print("F1 Score:", f1_score(y_val, y_val_pred))
print("F2 Score:", fbeta_score(y_val, y_val_pred, beta=2))
print("ROC-AUC:", roc_auc_score(y_val, y_val_prob))
print("Average Precision:", average_precision_score(y_val, y_val_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))

print("\nClassification Report:")
print(classification_report(y_val, y_val_pred))

# 12. Save Final Model as Pickle File

import pickle

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save trained XGBoost model
with open(MODEL_DIR / "final_xgboost_model.pkl", "wb") as file:
    pickle.dump(best_xgb_model, file)

# Save selected threshold
with open(MODEL_DIR / "final_threshold.pkl", "wb") as file:
    pickle.dump(final_threshold, file)

print("\nFinal model saved successfully!")
print("Model path:", MODEL_DIR / "final_xgboost_model.pkl")
print("Threshold saved:", final_threshold)