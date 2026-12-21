
# Forecasting Unscheduled Equipment Failure in Smart Industrial Plants

## 1. Project Overview

This project focuses on predicting unscheduled equipment failures in smart industrial plants using machine learning.

Industrial equipment is monitored through IoT sensors that collect information such as vibration, temperature, pressure, motor current and operating conditions.

The objective is to predict whether an industrial asset is likely to experience an unscheduled failure within the next seven days.

This predictive approach can help maintenance teams identify potentially failing equipment and plan maintenance activities in advance.

## 2. Problem Statement

Unscheduled equipment failures can lead to production downtime, maintenance expenses and operational disruptions.

Traditional maintenance approaches may not identify potential failures early enough.

This project uses historical equipment and sensor data to develop a supervised machine learning classification model that predicts failures within a seven-day period.

## 3. Project Objectives

- Analyze industrial equipment and IoT sensor data.
- Perform data cleaning and preprocessing.
- Conduct exploratory data analysis (EDA).
- Perform feature engineering and feature selection.
- Train and compare multiple classification algorithms.
- Tune the selected model's hyperparameters.
- Optimize the classification threshold.
- Evaluate the final model using an independent test dataset.

## 4. Dataset Description

The dataset contains industrial equipment observations and sensor measurements.

Important features include:

- Asset age
- Vibration RMS
- Vibration kurtosis
- Bearing temperature
- Motor current
- Pressure measurements
- Sensor alerts
- Operating hours
- Maintenance history
- Previous failures
- Operating environment

**Target variable:** `unscheduled_failure_within_7d`

- 0 – No unscheduled failure
- 1 – Unscheduled failure within seven days

## 5. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Jupyter Notebook
- Joblib

## 6. Project Workflow

1. Data Understanding
2. Exploratory Data Analysis
3. Data Preprocessing
4. Feature Engineering
5. Feature Selection
6. Train-Validation-Test Splitting
7. Class Imbalance Handling using Random Oversampling
8. Model Training
9. Model Comparison
10. Hyperparameter Tuning
11. Classification Threshold Optimization
12. Final Model Evaluation
13. Feature Importance Analysis

## 7. Machine Learning Algorithms

The following six algorithms were evaluated:

1. Random Forest
2. Logistic Regression
3. Decision Tree
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. XGBoost

The Tuned XGBoost Classifier was selected as the final model.

## 8. Hyperparameter Tuning

Grid Search was used to evaluate eight combinations of XGBoost hyperparameters.

Selected configuration:

- n_estimators = 200
- max_depth = 3
- learning_rate = 0.1

The best combination was selected based on validation Average Precision.

## 9. Threshold Optimization

Different classification thresholds were evaluated to improve failure detection.

The threshold of 0.4 achieved the highest validation F2 score among the tested thresholds.

F2 score was considered because detecting actual failures (recall) was given greater importance than precision.

## 10. Final Model Performance

The final model was evaluated using an independent test dataset.

| Metric | Test Result |
|---|---:|
| Accuracy | 70.90% |
| Precision | 30.09% |
| Recall | 76.35% |
| F1 Score | 43.17% |
| F2 Score | 58.40% |
| ROC-AUC | 81.59% |
| Average Precision | 55.57% |

### Confusion Matrix

| | Predicted No Failure | Predicted Failure |
|---|---:|---:|
| Actual No Failure | 11,170 | 4,793 |
| Actual Failure | 639 | 2,063 |

The model detected 2,063 of the 2,702 actual failure records in the test dataset.

It also produced 4,793 false-positive predictions, indicating that reducing false alarms is an important area for future improvement.

## 11. Feature Importance

The five most important features identified by the tuned XGBoost model were:

1. Vibration RMS
2. Vibration Kurtosis
3. Number of sensor alerts in the last seven days
4. Asset age
5. AI health index score

These features were particularly useful to the trained model when predicting equipment failures.

## 12. Project Reports

The `reports` folder contains:

- `model_comparison.csv`
- `feature_importance.csv`
- `final_model_evaluation.csv`
- `final_confusion_matrix.csv`

## 13. Saved Model

The final trained model and selected classification threshold are saved in the `models` folder.

- `final_xgboost_model.joblib`
- `final_threshold.joblib`

## 14. Future Enhancements

- Improve precision and reduce false-positive alarms.
- Perform SHAP-based model explainability.
- Develop an interactive prediction dashboard.
- Integrate real-time IoT sensor data.
- Evaluate the model under different industrial operating conditions.

## 15. Conclusion

This project demonstrates the use of supervised machine learning for forecasting unscheduled equipment failures in smart industrial plants.

The Tuned XGBoost Classifier achieved 76.35% recall and 81.59% ROC-AUC on the independent test dataset.

The results demonstrate the potential of machine learning for predictive maintenance while highlighting the need for further improvements in reducing false alarms.

