
import os
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# ==========================================
# DRIFTGUARD AI - DATA DRIFT DETECTION
# ==========================================

print("=" * 60)
print("DRIFTGUARD AI - DATA DRIFT DETECTION")
print("=" * 60)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(
    BASE_DIR, "experiments", "processed"
)

TRAIN_PATH = os.path.join(
    PROCESSED_DIR, "train_features.csv"
)

TEST_PATH = os.path.join(
    PROCESSED_DIR, "test_features.csv"
)

REPORT_PATH = os.path.join(
    PROCESSED_DIR, "drift_report.csv"
)

# ==========================================
# LOAD DATASETS
# ==========================================

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Test file not found: {TEST_PATH}")

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("\nTraining dataset:", train.shape)
print("Test dataset:", test.shape)

# ==========================================
# CONFIGURATION
# ==========================================

SAMPLE_SIZE = 50000
RANDOM_STATE = 42
P_VALUE_LIMIT = 0.05
KS_DRIFT_LIMIT = 0.10

TEMPORAL_FEATURES = [
    "TransactionDT",
    "TransactionDay"
]

EXCLUDED_COLUMNS = [
    "TransactionID",
    "isFraud"
]

# ==========================================
# FIND COMMON NUMERICAL FEATURES
# ==========================================

common_features = [
    col for col in train.columns
    if (
        col in test.columns
        and col not in EXCLUDED_COLUMNS
        and pd.api.types.is_numeric_dtype(train[col])
        and pd.api.types.is_numeric_dtype(test[col])
    )
]

results = []

# ==========================================
# PERFORM DRIFT DETECTION
# ==========================================

for feature in common_features:

    train_values = (
        pd.to_numeric(train[feature], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    test_values = (
        pd.to_numeric(test[feature], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(train_values) == 0 or len(test_values) == 0:
        print(f"Skipping {feature}: no valid values.")
        continue

    train_sample = train_values.sample(
        n=min(SAMPLE_SIZE, len(train_values)),
        random_state=RANDOM_STATE
    )

    test_sample = test_values.sample(
        n=min(SAMPLE_SIZE, len(test_values)),
        random_state=RANDOM_STATE
    )

    statistic, p_value = ks_2samp(
        train_sample,
        test_sample
    )

    # Identify temporal and ordinary feature drift
    drift_type = (
        "Temporal Drift"
        if feature in TEMPORAL_FEATURES
        else "Feature Drift"
    )

    drift_detected = (
        p_value < P_VALUE_LIMIT
        and statistic >= KS_DRIFT_LIMIT
    )

    status = (
        "DRIFT DETECTED"
        if drift_detected
        else "NO DRIFT"
    )

    if not drift_detected:
        severity = "No Drift"
    elif statistic >= 0.5:
        severity = "High"
    elif statistic >= 0.2:
        severity = "Medium"
    else:
        severity = "Low"

    results.append({
        "Feature": feature,
        "Drift Type": drift_type,
        "KS Statistic": round(float(statistic), 6),
        "P-Value": float(p_value),
        "Status": status,
        "Severity": severity,
        "Train Samples": len(train_values),
        "Test Samples": len(test_values)
    })

# ==========================================
# GENERATE REPORT
# ==========================================

report = pd.DataFrame(results)

if report.empty:
    raise ValueError("No valid numerical features were available for comparison.")

print("\nDATA DRIFT REPORT")
print("=" * 60)

print(report.to_string(index=False))

drift_count = (
    report["Status"] == "DRIFT DETECTED"
).sum()

temporal_count = (
    (report["Drift Type"] == "Temporal Drift")
    & (report["Status"] == "DRIFT DETECTED")
).sum()

feature_count = (
    (report["Drift Type"] == "Feature Drift")
    & (report["Status"] == "DRIFT DETECTED")
).sum()

print("\nSUMMARY")
print("-" * 40)
print("Total features checked:", len(report))
print("Total drift detected:", int(drift_count))
print("Temporal drift detected:", int(temporal_count))
print("Feature drift detected:", int(feature_count))

# ==========================================
# SAVE REPORT
# ==========================================

report.to_csv(
    REPORT_PATH,
    index=False
)

print("\nReport saved successfully:")
print(REPORT_PATH)

print("\nDRIFT DETECTION COMPLETED!")
print("=" * 60)
