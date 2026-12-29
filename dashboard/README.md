🛡️ DriftGuard AI

Intelligent Fraud Detection & Data Drift Monitoring

DriftGuard AI is a machine learning-powered platform designed to identify potentially fraudulent transactions and monitor changes in transaction data.

🚀 Key Features

- Fraud prediction using four machine learning models.
- Single transaction fraud prediction.
- Batch prediction using CSV uploads.
- Adjustable fraud detection threshold.
- Model performance comparison.
- ROC and Precision-Recall visualizations.
- Statistical data drift monitoring using the Kolmogorov-Smirnov test.
- Feature-level drift severity analysis.
- Automatic drift alerts.
- Model health indicator based on detected data drift.
- Downloadable prediction and drift reports.

🤖 Machine Learning Models

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Streamlit
- Matplotlib
- SciPy
- Joblib

📂 Project Structure

DriftGuard-AI/
│
├── dashboard/
│   └── app.py
│
├── data/
│
├── experiments/
│   ├── processed/
│   └── visualizations/
│
├── models/
│
├── notebooks/
├── research/
├── src/
│
├── README.md
└── requirements.txt

⚙️ Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd DriftGuard-AI

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run dashboard/app.py

📊 Application Modules

1. Dashboard

Displays available models, model comparison results and visualizations.

2. Fraud Prediction

Predicts the fraud probability of an individual transaction.

3. Batch Prediction

Processes uploaded transaction CSV files and generates predictions.

4. Model Performance

Displays model comparison tables and evaluation visualizations.

5. Drift Monitoring

Analyzes data distribution changes and displays drift alerts and severity reports.

📈 Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

The fraud detection threshold is selected using validation data.

⚠️ Important Note

Fraud predictions are model-generated risk estimates and should not be treated as confirmed fraud without further investigation.

The model health indicator currently reflects data drift, not independently measured live prediction performance.

👨‍💻 Project

DriftGuard AI – Intelligent Fraud Detection & Data Drift Monitoring

Developed as a Machine Learning and AI project.