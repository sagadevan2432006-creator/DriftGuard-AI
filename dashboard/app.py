import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DriftGuard AI", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
VISUAL_DIR = os.path.join(BASE_DIR, "experiments", "visualizations")
PROCESSED_DIR = os.path.join(BASE_DIR, "experiments", "processed")

FEATURES = [
    "TransactionAmt", "LogTransactionAmt", "TransactionHour",
    "TransactionDay", "CardFrequency", "CardMissing", "EmailMissing"
]
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost_model.pkl",
    "LightGBM": "lightgbm_model.pkl",
}

@st.cache_resource
def load_models():
    loaded, errors = {}, {}
    for name, filename in MODEL_FILES.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.isfile(path):
            try:
                loaded[name] = joblib.load(path)
            except Exception as exc:
                errors[name] = str(exc)
    return loaded, errors

@st.cache_data
def load_csv_report(filename):
    path = os.path.join(PROCESSED_DIR, filename)
    if not os.path.isfile(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def get_model_features(model):
    return list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else FEATURES.copy()

def get_fraud_probabilities(model, data):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Selected model does not support predict_proba().")
    probabilities = model.predict_proba(data)
    classes = list(getattr(model, "classes_", []))
    if classes:
        if 1 not in classes:
            raise ValueError("Model does not contain fraud class 1.")
        fraud_index = classes.index(1)
    else:
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError("Unexpected predict_proba() output.")
        fraud_index = 1
    return probabilities[:, fraud_index]

def prepare_prediction_data(data, model):
    prepared = data.copy()
    if "TransactionAmt" not in prepared.columns:
        if "LogTransactionAmt" not in prepared.columns:
            raise ValueError("CSV must contain TransactionAmt or LogTransactionAmt.")
        prepared["TransactionAmt"] = np.expm1(
            pd.to_numeric(prepared["LogTransactionAmt"], errors="coerce")
        )
    model_features = get_model_features(model)
    missing = [col for col in model_features if col not in prepared.columns]
    if missing:
        raise ValueError(
            f"Missing required model features: {missing}. "
            "Upload the processed feature CSV used during model training."
        )
    prepared = prepared[model_features].copy()
    for col in model_features:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
    if prepared.isna().any().any():
        bad = prepared.columns[prepared.isna().any()].tolist()
        raise ValueError(f"Missing or non-numeric values in: {bad}")
    return prepared

def normalize_drift_report(report):
    required = {"Feature", "KS Statistic", "Status"}
    missing = sorted(required - set(report.columns))
    if missing:
        raise ValueError(f"Drift report is missing columns: {missing}")
    cleaned = report.copy()
    cleaned["Feature"] = cleaned["Feature"].astype(str).str.strip()
    cleaned["Status"] = cleaned["Status"].astype(str).str.strip().str.upper()
    cleaned["KS Statistic"] = pd.to_numeric(cleaned["KS Statistic"], errors="coerce")
    cleaned = cleaned.dropna(subset=["KS Statistic"])
    cleaned = cleaned[cleaned["Status"].isin(["DRIFT DETECTED", "NO DRIFT"])]
    cleaned = cleaned[cleaned["KS Statistic"].between(0, 1, inclusive="both")].copy()
    if cleaned.empty:
        raise ValueError("The drift report contains no valid drift rows.")
    return cleaned

def classify_severity(row):
    if row["Status"] == "NO DRIFT":
        return "No Drift"
    ks = float(row["KS Statistic"])
    if ks >= 0.50:
        return "High"
    if ks >= 0.20:
        return "Medium"
    return "Low"

models, model_load_errors = load_models()
for name, error in model_load_errors.items():
    st.warning(f"Could not load {name}: {error}")
if not models:
    st.error("No trained models could be loaded. Check the .pkl files in the models folder.")
    st.stop()

st.markdown("""
<style>
.stApp { background-color: #0E1117; }
[data-testid="stMetric"] {
    background-color: #1B2333; padding: 18px; border-radius: 12px;
    border: 1px solid #303B50;
}
.stButton > button {
    background-color: #2563EB; color: white; border-radius: 8px;
    min-height: 42px; font-weight: bold;
}
h1, h2, h3 { color: #60A5FA; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ DriftGuard AI")
st.subheader("Intelligent Fraud Detection & Data Drift Monitoring")
st.markdown("Machine Learning Powered Transaction Risk Analysis Platform")
st.divider()

st.sidebar.title("🛡️ DriftGuard AI")
page = st.sidebar.radio("Navigation", [
    "Dashboard", "Fraud Prediction", "Batch Prediction",
    "Model Performance", "Drift Monitoring"
])
st.sidebar.divider()
st.sidebar.success("Model loading completed")
st.sidebar.write(f"Available Models: {len(models)}")

# PAGE 1: DASHBOARD
if page == "Dashboard":
    st.header("📊 System Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ML Models", len(models))
    c2.metric("Input Features", len(FEATURES))
    c3.metric("Platform", "Active")
    c4.metric("Detection", "AI Powered")

    st.divider()
    st.subheader("Available Machine Learning Models")
    for name in models:
        st.write(f"✅ {name}")

    st.divider()
    st.subheader("Model Comparison")
    comparison = load_csv_report("model_comparison.csv")
    if comparison is not None:
        st.dataframe(comparison, width="stretch")
    else:
        st.info("Model comparison file not found.")

    st.divider()
    st.subheader("Project Visualizations")
    images = ["roc_comparison.png", "pr_comparison.png", "precision.png",
              "recall.png", "roc-auc.png", "pr-auc.png"]
    for start in range(0, len(images), 2):
        cols = st.columns(2)
        for offset, col in enumerate(cols):
            idx = start + offset
            if idx < len(images):
                filename = images[idx]
                image_path = os.path.join(VISUAL_DIR, filename)
                if os.path.isfile(image_path):
                    with col:
                        st.image(image_path, caption=filename, width="stretch")

# PAGE 2: FRAUD PREDICTION
elif page == "Fraud Prediction":
    st.header("🔍 Transaction Fraud Prediction")
    st.write("Enter transaction details to estimate fraud probability.")
    selected = st.selectbox("Select Machine Learning Model", list(models.keys()))
    c1, c2 = st.columns(2)
    with c1:
        amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0, step=1.0)
        hour = st.slider("Transaction Hour", 0, 23, 12)
        day = st.number_input(
            "Transaction Day (elapsed dataset day)", min_value=0, max_value=200,
            value=1, step=1,
            help="Use the elapsed-day definition from feature_engineering.py, not day of month."
        )
        card_frequency = st.number_input("Card Frequency", min_value=0, value=1, step=1)
    with c2:
        card_missing = st.selectbox("Card Information Missing", [0, 1])
        email_missing = st.selectbox("Email Information Missing", [0, 1])
    threshold = st.slider("Fraud Detection Threshold", 0.05, 0.95, 0.50, 0.05)

    if st.button("🔍 Predict Transaction"):
        try:
            model = models[selected]
            row = pd.DataFrame([[
                amount, np.log1p(amount), hour, day,
                card_frequency, card_missing, email_missing
            ]], columns=FEATURES)
            input_data = prepare_prediction_data(row, model)
            probability = float(np.clip(get_fraud_probabilities(model, input_data)[0], 0, 1))
            st.divider()
            st.subheader("Prediction Result")
            r1, r2 = st.columns(2)
            r1.metric("Fraud Probability", f"{probability * 100:.2f}%")
            r2.metric("Detection Threshold", f"{threshold * 100:.0f}%")
            if probability >= threshold:
                st.error("⚠️ HIGH RISK: Potential Fraud Transaction")
            else:
                st.success("✅ LOW RISK: Classified as Normal")
            st.progress(probability)
            st.caption("This is a model estimate based on entered values, not proof of fraud.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# PAGE 3: BATCH PREDICTION
elif page == "Batch Prediction":
    st.header("📂 Batch Transaction Prediction")
    st.write("Upload a CSV containing the model's processed input features.")
    selected = st.selectbox("Choose Model", list(models.keys()))
    uploaded = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.subheader("Uploaded Dataset Preview")
            st.dataframe(data.head(), width="stretch")
            batch_threshold = st.slider("Batch Fraud Detection Threshold", 0.05, 0.95, 0.50, 0.05)
            if st.button("Run Batch Prediction"):
                model = models[selected]
                input_data = prepare_prediction_data(data, model)
                probabilities = np.clip(get_fraud_probabilities(model, input_data), 0, 1)
                results = data.copy()
                results["Fraud Probability"] = probabilities
                results["Prediction"] = np.where(probabilities >= batch_threshold, "Fraud", "Normal")
                fraud_count = int((results["Prediction"] == "Fraud").sum())
                normal_count = len(results) - fraud_count
                st.subheader("Prediction Results")
                st.dataframe(results.head(100), width="stretch")
                a, b, c = st.columns(3)
                a.metric("Total Transactions", len(results))
                b.metric("Potential Fraud Transactions", fraud_count)
                c.metric("Normal Transactions", normal_count)
                st.caption(
                    "If the uploaded CSV has no ground-truth labels, these are predictions, "
                    "not verified fraud counts or accuracy metrics."
                )
                csv_data = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Prediction Results", csv_data,
                    "driftguard_predictions.csv", "text/csv"
                )
        except Exception as exc:
            st.error(f"Batch prediction error: {exc}")

# PAGE 4: MODEL PERFORMANCE
elif page == "Model Performance":
    st.header("📈 Model Performance Analysis")
    comparison = load_csv_report("model_comparison.csv")
    if comparison is not None:
        st.subheader("Model Comparison Table")
        st.dataframe(comparison, width="stretch")
    else:
        st.warning("Model comparison CSV is unavailable.")

    for heading, filename in [
        ("ROC Curve Comparison", "roc_comparison.png"),
        ("Precision-Recall Comparison", "pr_comparison.png")
    ]:
        st.divider()
        st.subheader(heading)
        image_path = os.path.join(VISUAL_DIR, filename)
        if os.path.isfile(image_path):
            st.image(image_path, width="stretch")
        else:
            st.info(f"{filename} not found.")

    st.divider()
    st.subheader("Individual Performance Charts")
    for filename in ["precision.png", "recall.png", "roc-auc.png", "pr-auc.png"]:
        image_path = os.path.join(VISUAL_DIR, filename)
        if os.path.isfile(image_path):
            st.image(image_path, caption=filename, width="stretch")

# PAGE 5: DRIFT MONITORING
elif page == "Drift Monitoring":
    st.header("📉 Data Drift Monitoring")
    st.write("Monitor changes between the training reference data and comparison dataset.")
    raw_drift = load_csv_report("drift_report.csv")

    if raw_drift is None or raw_drift.empty:
        st.warning("Drift report not found or empty. Run `python src/drift_detection.py` first.")
    else:
        try:
            drift = normalize_drift_report(raw_drift)
            severity_data = drift.copy()
            severity_data["Severity"] = severity_data.apply(classify_severity, axis=1)

            st.subheader("Drift Detection Report")
            st.dataframe(drift, width="stretch")

            # Drift summary: define every count before using it in alerts.
            total_features = int(len(drift))
            drift_detected = int((drift["Status"] == "DRIFT DETECTED").sum())
            no_drift = int((drift["Status"] == "NO DRIFT").sum())
            drift_percentage = drift_detected / total_features * 100 if total_features else 0.0

            st.divider()
            st.subheader("📊 Drift Summary Dashboard")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Features", total_features)
            c2.metric("Drift Detected", drift_detected)
            c3.metric("No Drift", no_drift)
            c4.metric("Drift Percentage", f"{drift_percentage:.2f}%")

            st.divider()
            st.subheader("📊 Drift Status Distribution")
            status_counts = drift["Status"].value_counts().reindex(
                ["DRIFT DETECTED", "NO DRIFT"], fill_value=0
            )
            st.bar_chart(status_counts)

            st.subheader("📈 Feature-wise KS Statistics")
            st.bar_chart(drift.set_index("Feature")[["KS Statistic"]])

            st.divider()
            st.subheader("🚨 Feature-Level Drift Severity")
            display_columns = [
                col for col in ["Feature", "Drift Type", "KS Statistic",
                                "P-Value", "Status", "Severity"]
                if col in severity_data.columns
            ]
            st.dataframe(severity_data[display_columns], width="stretch")

            st.subheader("Severity Distribution")
            severity_counts = severity_data["Severity"].value_counts().reindex(
                ["High", "Medium", "Low", "No Drift"], fill_value=0
            )
            st.bar_chart(severity_counts)

            # Automatic alerts: all counts are explicitly defined above this point.
            high_drift = int((severity_data["Severity"] == "High").sum())
            medium_drift = int((severity_data["Severity"] == "Medium").sum())
            low_drift = int((severity_data["Severity"] == "Low").sum())

            st.divider()
            st.subheader("🚨 Automatic Drift Alert System")
            if drift_detected:
                st.error(f"ALERT: {drift_detected} feature(s) have detected drift!")
            else:
                st.success("No data drift detected.")
            if high_drift:
                st.error(f"High Severity: {high_drift} feature(s)")
            if medium_drift:
                st.warning(f"Medium Severity: {medium_drift} feature(s)")
            if low_drift:
                st.info(f"Low Severity: {low_drift} feature(s)")

            st.divider()
            st.subheader("🏥 Model Health Monitoring")
            # This is a drift-based status, not a measured model-accuracy status.
            if high_drift > 0:
                health_status = "CRITICAL"
                st.error("Model Health: CRITICAL - High-severity data drift detected.")
            elif medium_drift > 0 or drift_percentage >= 20:
                health_status = "WARNING"
                st.warning("Model Health: WARNING - Data drift requires investigation.")
            else:
                health_status = "HEALTHY"
                st.success("Model Health: HEALTHY - No high-severity drift detected.")

            st.metric("Current Model Health", health_status)
            st.caption(
                "This indicator is based only on the drift report. It does not measure "
                "live model accuracy, precision, or recall. A drift alert should be "
                "investigated before deciding whether to retrain."
            )

            st.divider()
            st.subheader("📥 Download Drift Analysis Report")
            csv_report = severity_data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Drift Report (CSV)",
                data=csv_report,
                file_name="drift_analysis_report.csv",
                mime="text/csv"
            )
            st.success("Drift report loaded successfully.")
        except Exception as exc:
            st.error(f"Could not process the drift report: {exc}")

    st.divider()
    st.subheader("Transaction Dataset")
    test_path = os.path.join(PROCESSED_DIR, "test_features.csv")
    if os.path.isfile(test_path):
        try:
            test_data = pd.read_csv(test_path)
            st.metric("Available Test Transactions", len(test_data))
            st.dataframe(test_data.head(10), width="stretch")
        except Exception as exc:
            st.warning(f"Could not read test dataset: {exc}")
    else:
        st.info("Test dataset not found.")

# FOOTER
st.divider()
st.markdown(
    """
    <div style="text-align:center;color:gray;">
        <h4>🛡️ DriftGuard AI</h4>
        Intelligent Fraud Detection & Data Drift Monitoring
        <br>Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
