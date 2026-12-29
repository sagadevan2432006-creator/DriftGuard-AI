import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("experiments/visualizations", exist_ok=True)

# Load model comparison results
df = pd.read_csv(
    "experiments/processed/model_comparison.csv"
)

sns.set_theme(style="whitegrid")

# 1. Model Performance Comparison
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "PR-AUC"
]

df_plot = df.set_index("Model")[metrics]

df_plot.plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("DriftGuard AI - Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "experiments/visualizations/model_comparison.png"
)
plt.show()

print("Model comparison chart saved!")

# 2. Individual Metric Comparison
for metric in metrics:

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=df,
        x="Model",
        y=metric
    )

    plt.title(f"Model Comparison - {metric}")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_")

    plt.savefig(
        f"experiments/visualizations/{filename}.png"
    )

    plt.close()

print("Individual metric charts saved!")

print("VISUALIZATION COMPLETED!")