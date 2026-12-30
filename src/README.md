DriftGuard-AI

Intelligent Fraud Detection & Data Drift Monitoring Platform

DriftGuard-AI is a machine-learning-based platform designed to identify potentially fraudulent financial transactions and monitor changes in incoming transaction data. It combines multiple classification models with data drift analysis through an interactive Streamlit dashboard.

Project Overview

Financial fraud detection is challenging because fraudulent transactions are relatively rare and transaction patterns can change over time.

DriftGuard-AI addresses these challenges by:

- Predicting potentially fraudulent transactions.
- Comparing multiple machine-learning models.
- Supporting single and batch transaction predictions.
- Monitoring data drift using statistical analysis.
- Displaying model performance and drift insights through an interactive dashboard.

Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- SciPy
- Joblib
- Git and Git LFS

Machine Learning Models

The platform includes four machine-learning models:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM

Models are compared using metrics such as accuracy, recall, and Precision-Recall AUC.

Key Features

1. Dashboard

Interactive overview of the fraud detection system and its monitoring results.

2. Fraud Prediction

Predicts whether an individual transaction is potentially fraudulent using transaction-related features.

3. Batch Prediction

Accepts CSV transaction data and generates predictions for multiple records.

4. Model Performance

Displays model comparison results and performance visualizations.

5. Data Drift Monitoring

Uses the Kolmogorov-Smirnov (KS) statistical test to identify changes in feature distributions between training and incoming data.

6. Automatic Drift Alerts

Displays alerts when feature-level drift is detected and provides severity-based summaries.

7. Drift Report

Provides feature-level drift information and CSV report downloads.

Project Structure

DriftGuard-AI/
│
├── dashboard/
│   ├── app.py
│   ├── README.md
│   └── requirements.txt
│
├── experiments/
│   ├── processed/
│   └── visualizations/
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   └── best_threshold.pkl
│
├── src/
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── random_forest.py
│   ├── xgboost_model.py
│   ├── lightgbm_model.py
│   ├── model_comparison.py
│   ├── model_visualization.py
│   ├── model_curves.py
│   └── drift_detection.py
│
├── tests/
├── .gitignore
├── .gitattributes
└── requirements.txt

Installation and Setup

1. Clone the repository

git clone https://github.com/sagadevan2432006-creator/DriftGuard-AI.git
cd DriftGuard-AI

2. Create a virtual environment

python -m venv .venv

3. Activate the environment

Windows PowerShell:

.venv\Scripts\Activate

4. Install dependencies

pip install -r requirements.txt

5. Run the Streamlit dashboard

streamlit run dashboard/app.py

Open the local URL displayed in your terminal.

Data Drift Detection

DriftGuard-AI compares feature distributions between training data and incoming transaction data using the KS test.

The monitoring system provides:

- KS statistics
- Drift detection status
- Feature-level severity indicators
- Drift percentage
- Automatic alerts
- Downloadable drift reports

Model Evaluation

The models are evaluated using classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

Because fraud datasets are imbalanced, precision, recall, and PR-AUC are particularly important when evaluating model performance.

Important Notes

- The original datasets are not included in this repository.
- Model files are tracked using Git Large File Storage (Git LFS).
- Download the LFS model files when cloning the repository.
- Prediction results depend on the input data and selected classification threshold.
- Drift detection indicates distribution changes; it does not independently prove that model accuracy has decreased.

Future Improvements

- Real-time transaction monitoring.
- Improved fraud detection using advanced ensemble techniques.
- Automated model retraining.
- Model explainability using SHAP.
- Production deployment and API integration.

Author

Sagadevan S

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: "sagadevan2432006-creator" (https://github.com/sagadevan2432006-creator)

---

DriftGuard-AI – Intelligent Fraud Detection and Data Drift Monitoring Using Machine Learning.