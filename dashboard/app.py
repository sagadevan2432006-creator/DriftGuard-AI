
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DriftGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
VISUAL_DIR = os.path.join(BASE_DIR, "experiments", "visualizations")
PROCESSED_DIR = os.path.join(BASE_DIR, "experiments", "processed")

FEATURES = [
    "TransactionAmt",
    "LogTransactionAmt",
    "TransactionHour",
    "TransactionDay",
    "CardFrequency",
    "CardMissing",
    "EmailMissing"
]

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost_model.pkl",
        "LightGBM": "lightgbm_model.pkl"
    }

    loaded = {}

    for name, filename in model_files.items():
        path = os.path.join(MODEL_DIR, filename)

        if os.path.exists(path):
            loaded[name] = joblib.load(path)

    return loaded


try:
    models = load_models()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

if not models:
    st.error("No trained models found.")
    st.stop()


# ==========================================
# LOAD CSV REPORTS
# ==========================================

@st.cache_data
def load_comparison():

    path = os.path.join(PROCESSED_DIR, "model_comparison.csv")

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


@st.cache_data
def load_drift():

    path = os.path.join(PROCESSED_DIR, "drift_report.csv")

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
[data-testid="stMetric"] {
    background-color: #1B2333;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #303B50;
}
.stButton>button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
h1, h2, h3 {
    color: #60A5FA;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.title("🛡️ DriftGuard AI")
st.subheader("Intelligent Fraud Detection & Data Drift Monitoring")
st.markdown("Machine Learning Powered Transaction Risk Analysis Platform")
st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛡️ DriftGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Prediction",
        "Batch Prediction",
        "Model Performance",
        "Drift Monitoring"
    ]
)

st.sidebar.divider()
st.sidebar.success("ML Models Loaded")
st.sidebar.write(f"Available Models: {len(models)}")


# ==========================================
# PAGE 1 - DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ML Models", len(models))
    col2.metric("Features", len(FEATURES))
    col3.metric("Platform", "Active")
    col4.metric("Detection", "AI Powered")

    st.divider()
    st.subheader("Available Machine Learning Models")

    for name in models:
        st.write("✅", name)

    st.divider()
    st.subheader("Model Comparison")

    comparison = load_comparison()

    if comparison is not None:
        st.dataframe(comparison, width="stretch")
    else:
        st.info("Model comparison file not found.")

    st.divider()
    st.subheader("Project Visualizations")

    images = [
        "roc_comparison.png",
        "pr_comparison.png",
        "precision.png",
        "recall.png",
        "roc-auc.png",
        "pr-auc.png"
    ]

    for i in range(0, len(images), 2):

        cols = st.columns(2)

        for j in range(2):

            if i + j < len(images):

                filename = images[i + j]
                path = os.path.join(VISUAL_DIR, filename)

                if os.path.exists(path):
                    with cols[j]:
                        st.image(
                            path,
                            caption=filename,
                            width="stretch"
                        )


# ==========================================
# PAGE 2 - FRAUD PREDICTION
# ==========================================

elif page == "Fraud Prediction":

    st.header("🔍 Transaction Fraud Prediction")

    st.write("Enter transaction details to predict fraud risk.")

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        list(models.keys())
    )

    col1, col2 = st.columns(2)

    with col1:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0
        )

        hour = st.slider("Transaction Hour", 0, 23, 12)

        # TransactionDay in this project is elapsed dataset day.
        day = st.number_input(
            "Transaction Day (elapsed day)",
            min_value=0,
            max_value=200,
            value=1
        )

        card_frequency = st.number_input(
            "Card Frequency",
            min_value=0,
            value=1
        )

    with col2:

        card_missing = st.selectbox(
            "Card Information Missing",
            [0, 1]
        )

        email_missing = st.selectbox(
            "Email Information Missing",
            [0, 1]
        )

    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    if st.button("🔍 Predict Transaction"):

        input_data = pd.DataFrame(
            [[
                amount,
                np.log1p(amount),
                hour,
                day,
                card_frequency,
                card_missing,
                email_missing
            ]],
            columns=FEATURES
        )

        try:

            model = models[selected_model]

            probability = model.predict_proba(input_data)[0][1]
            fraud = probability >= threshold

            st.divider()
            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Detection Threshold",
                f"{threshold * 100:.0f}%"
            )

            if fraud:
                st.error("⚠️ HIGH RISK: Potential Fraud Transaction")
            else:
                st.success("✅ LOW RISK: Classified as Normal")

            st.progress(float(probability))

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ==========================================
# PAGE 3 - BATCH PREDICTION
# ==========================================

elif page == "Batch Prediction":

    st.header("📂 Batch Transaction Prediction")

    st.write(
        "Upload a CSV containing the seven model features."
    )

    selected_model = st.selectbox(
        "Choose Model",
        list(models.keys())
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(
                data.head(),
                width="stretch"
            )

            batch_threshold = st.slider(
                "Batch Fraud Detection Threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05
            )

            if st.button("Run Batch Prediction"):

                model = models[selected_model]

                # Verify the model's expected feature names.
                if not hasattr(model, "feature_names_in_"):
                    st.error(
                        "This model does not expose feature_names_in_. "
                        "Check its training feature schema."
                    )
                    st.stop()

                model_features = list(model.feature_names_in_)
                # Reconstruct TransactionAmt if it is missing
                if "TransactionAmt" not in data.columns:
                    if "LogTransactionAmt" in data.columns:
                        data["TransactionAmt"] = np.expm1(
            data["LogTransactionAmt"]
        )

                missing = [
                    col for col in model_features
                    if col not in data.columns
                ]

                if missing:

                    st.error(
                        f"Missing required model features: {missing}"
                    )

                    st.info(
                        "Upload the processed feature CSV used by "
                        "the model, not the original raw transaction CSV."
                    )

                else:

                    prediction_data = data[model_features].copy()

                    probabilities = model.predict_proba(
                        prediction_data
                    )[:, 1]

                    results = data.copy()

                    results["Fraud Probability"] = probabilities

                    results["Prediction"] = np.where(
                        probabilities >= batch_threshold,
                        "Fraud",
                        "Normal"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results.head(100),
                        width="stretch"
                    )

                    fraud_count = (
                        results["Prediction"] == "Fraud"
                    ).sum()

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total Transactions",
                        len(results)
                    )

                    col2.metric(
                        "Potential Fraud Transactions",
                        int(fraud_count)
                    )

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Prediction Results",
                        csv_data,
                        "driftguard_predictions.csv",
                        "text/csv"
                    )

        except Exception as e:
            st.error(f"Batch prediction error: {e}")


# ==========================================
# PAGE 4 - MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("📈 Model Performance Analysis")

    comparison = load_comparison()

    if comparison is not None:

        st.subheader("Model Comparison Table")

        st.dataframe(
            comparison,
            width="stretch"
        )

    else:

        st.warning("Model comparison CSV is unavailable.")

    st.divider()
    st.subheader("ROC Curve Comparison")

    roc_path = os.path.join(
        VISUAL_DIR,
        "roc_comparison.png"
    )

    if os.path.exists(roc_path):
        st.image(roc_path, width="stretch")
    else:
        st.info("ROC comparison chart not found.")

    st.subheader("Precision-Recall Comparison")

    pr_path = os.path.join(
        VISUAL_DIR,
        "pr_comparison.png"
    )

    if os.path.exists(pr_path):
        st.image(pr_path, width="stretch")
    else:
        st.info("PR comparison chart not found.")

    st.divider()
    st.subheader("Individual Performance Charts")

    for filename in [
        "precision.png",
        "recall.png",
        "roc-auc.png",
        "pr-auc.png"
    ]:

        path = os.path.join(VISUAL_DIR, filename)

        if os.path.exists(path):

            st.image(
                path,
                caption=filename,
                width="stretch"
            )


# ==========================================
# PAGE 5 - DRIFT MONITORING
# ==========================================

elif page == "Drift Monitoring":

    st.header("📉 Data Drift Monitoring")

    st.write(
        "Monitor changes in transaction data using the generated drift report."
    )

    drift = load_drift()

    if drift is not None and not drift.empty:

        required_columns = [
            "Feature",
            "KS Statistic",
            "Status"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in drift.columns
        ]

        if missing_columns:

            st.error(
                f"Drift report is missing columns: {missing_columns}"
            )

        else:

            st.subheader("Drift Detection Report")

            st.dataframe(
                drift,
                width="stretch"
            )

            st.divider()
            st.subheader("📊 Drift Summary Dashboard")

            total_features = len(drift)

            drift_detected = (
                drift["Status"] == "DRIFT DETECTED"
            ).sum()

            no_drift = (
                drift["Status"] == "NO DRIFT"
            ).sum()

            drift_percentage = (
                drift_detected / total_features * 100
                if total_features > 0 else 0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Features", total_features)
            col2.metric("Drift Detected", int(drift_detected))
            col3.metric("No Drift", int(no_drift))
            col4.metric(
                "Drift Percentage",
                f"{drift_percentage:.2f}%"
            )

            st.divider()
            st.subheader("📊 Drift Status Distribution")

            status_counts = drift["Status"].value_counts().reindex(
                ["DRIFT DETECTED", "NO DRIFT"],
                fill_value=0
            )

            st.bar_chart(status_counts)

            st.subheader("📈 Feature-wise KS Statistics")

            ks_chart = drift.set_index("Feature")[["KS Statistic"]]

            st.bar_chart(ks_chart)

            st.divider()
            st.subheader("🚨 Feature-Level Drift Severity")

            severity_data = drift.copy()

            def classify_severity(row):

                if row["Status"] == "NO DRIFT":
                    return "No Drift"

                elif row["KS Statistic"] >= 0.5:
                    return "High"

                elif row["KS Statistic"] >= 0.2:
                    return "Medium"

                else:
                    return "Low"

            severity_data["Severity"] = severity_data.apply(
                classify_severity,
                axis=1
            )

            display_columns = [
                col for col in [
                    "Feature",
                    "Drift Type",
                    "KS Statistic",
                    "Status",
                    "Severity"
                ]
                if col in severity_data.columns
            ]

            st.dataframe(
                severity_data[display_columns],
                width="stretch"
            )

            st.subheader("Severity Distribution")

            severity_counts = (
                severity_data["Severity"].value_counts()
            )

            st.bar_chart(severity_counts)

            st.divider()
            st.subheader("📥 Download Drift Analysis Report")

            csv_report = severity_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Drift Report (CSV)",
                data=csv_report,
                file_name="drift_analysis_report.csv",
                mime="text/csv"
            )

            # AUTOMATIC DRIFT ALERT
            st.divider()
            st.subheader("🚨 Automatic Drift Alert System")

            high_drift = (
                severity_data["Severity"] == "High"
            ).sum()

            medium_drift = (
                severity_data["Severity"] == "Medium"
            ).sum()

            low_drift = (
                severity_data["Severity"] == "Low"
            ).sum()

            # Count only features actually marked as drift detected.
            if drift_detected > 0:

                st.error(
                    f"ALERT: {int(drift_detected)} features have detected drift!"
                )

            else:

                st.success("No data drift detected.")

            if high_drift > 0:
                st.error(f"High Severity: {int(high_drift)} features")

            if medium_drift > 0:
                st.warning(
                    f"Medium Severity: {int(medium_drift)} features"
                )

            if low_drift > 0:
                st.info(f"Low Severity: {int(low_drift)} features")

            # MODEL HEALTH INDICATOR
            st.divider()
            st.subheader("🏥 Model Health Monitoring")

            if drift_percentage >= 50:

                health_status = "CRITICAL"
                st.error("Model Health: CRITICAL")

            elif drift_percentage >= 20:

                health_status = "WARNING"
                st.warning("Model Health: WARNING")

            else:

                health_status = "HEALTHY"
                st.success(
                    "Model Health: HEALTHY - Based on drift percentage."
                )

            st.metric("Current Model Health", health_status)

            st.success("Drift report loaded successfully.")

    else:

        st.warning(
            "Drift report not found or empty. "
            "Run src/drift_detection.py first."
        )

    st.divider()
    st.subheader("Transaction Dataset")

    test_path = os.path.join(
        PROCESSED_DIR,
        "test_features.csv"
    )

    if os.path.exists(test_path):

        test_data = pd.read_csv(test_path)

        st.metric(
            "Available Test Transactions",
            len(test_data)
        )

        st.dataframe(
            test_data.head(10),
            width="stretch"
        )

    else:

        st.info("Test dataset not found.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:gray;">
        <h4>🛡️ DriftGuard AI</h4>
        Intelligent Fraud Detection & Data Drift Monitoring
        <br>
        Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
