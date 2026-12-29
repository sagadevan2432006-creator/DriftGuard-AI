import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("data/train_transaction.csv")

# Create output folder
os.makedirs("experiments/eda", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Fraud distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="isFraud")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Type (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("experiments/eda/fraud_distribution.png")
plt.show()

# 2. Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="TransactionAmt",
             bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.savefig("experiments/eda/transaction_amount.png")
plt.show()

# 3. Fraud percentage
fraud_percentage = df["isFraud"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 5))
plt.pie(
    fraud_percentage,
    labels=["Legitimate", "Fraud"],
    autopct="%1.2f%%"
)
plt.title("Transaction Fraud Percentage")
plt.savefig("experiments/eda/fraud_percentage.png")
plt.show()

# 4. Missing values
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
missing.plot(kind="bar")
plt.title("Top 15 Columns with Missing Values")
plt.ylabel("Missing Values")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("experiments/eda/missing_values.png")
plt.show()

# 5. Fraud trends over transaction time
df["time_hour"] = df["TransactionDT"] / 3600

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="time_hour",
    hue="isFraud",
    bins=50,
    element="step"
)
plt.title("Transaction Time Distribution by Fraud Status")
plt.savefig("experiments/eda/fraud_time_trends.png")
plt.show()

print("EDA COMPLETED SUCCESSFULLY!")