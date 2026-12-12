
# ==================================================
# Elevate Labs - AI & ML Internship
# Task 2: Exploratory Data Analysis
# Author: Nivedith S
# Dataset: Titanic
# ==================================================

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project configuration
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

# Load dataset
df = pd.read_csv(DATA_DIR / "titanic.csv")

print("=" * 60)
print("TITANIC EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ==================================================
# 1. DATASET EXPLORATION
# ==================================================

print("\n--- Dataset Overview ---")
print("Dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ==================================================
# 2. DESCRIPTIVE STATISTICS
# ==================================================

numeric_columns = ["Age", "Fare", "SibSp", "Parch"]

statistics = df[numeric_columns].describe().T

statistics["median"] = df[numeric_columns].median()
statistics["variance"] = df[numeric_columns].var()
statistics["skewness"] = df[numeric_columns].skew()
statistics["missing"] = df[numeric_columns].isnull().sum()

print("\n--- Descriptive Statistics ---")
print(statistics.round(3).to_string())

statistics.to_csv(
    OUTPUT_DIR / "summary_statistics.csv"
)

# ==================================================
# 3. MISSING VALUES VISUALIZATION
# ==================================================

plt.figure(figsize=(10, 5))

sns.heatmap(
    df.isnull(),
    cmap="viridis",
    cbar=False,
    yticklabels=False
)

plt.title("Missing Values in Titanic Dataset")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "01_missing_values.png",
    dpi=300
)
plt.close()

# ==================================================
# 4. NUMERICAL FEATURE DISTRIBUTIONS
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, column in zip(axes.flat, numeric_columns):
    sns.histplot(
        data=df,
        x=column,
        kde=True,
        ax=ax
    )
    ax.set_title(f"Distribution of {column}")

fig.suptitle("Numerical Feature Distributions", fontsize=16)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_histograms.png",
    dpi=300
)
plt.close()

# ==================================================
# 5. BOXPLOTS AND OUTLIERS
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, column in zip(axes.flat, numeric_columns):
    sns.boxplot(data=df, y=column, ax=ax)
    ax.set_title(f"Boxplot of {column}")

fig.suptitle("Outlier Detection Using Boxplots", fontsize=16)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_boxplots.png",
    dpi=300
)
plt.close()

# ==================================================
# 6. CORRELATION MATRIX
# ==================================================

correlation_columns = [
    "Survived", "Pclass", "Age",
    "SibSp", "Parch", "Fare"
]

correlation = df[correlation_columns].corr()

print("\n--- Correlation Matrix ---")
print(correlation.round(3))

correlation.to_csv(
    OUTPUT_DIR / "correlation_matrix.csv"
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Titanic Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_correlation_matrix.png",
    dpi=300
)
plt.close()

# ==================================================
# 7. PAIRPLOT
# ==================================================

pair_data = df[
    ["Age", "Fare", "Pclass", "Survived"]
].dropna()

pairplot = sns.pairplot(
    pair_data,
    hue="Survived",
    diag_kind="hist",
    corner=True,
    plot_kws={"alpha": 0.6}
)

pairplot.figure.suptitle(
    "Feature Relationships by Survival",
    y=1.02
)

pairplot.savefig(
    OUTPUT_DIR / "05_pairplot.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close("all")

# ==================================================
# 8. SURVIVAL DISTRIBUTION
# ==================================================

survival_counts = df["Survived"].value_counts().sort_index()

plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=["Did Not Survive", "Survived"],
    y=survival_counts.values
)

ax.bar_label(ax.containers[0])

plt.title("Passenger Survival Distribution")
plt.ylabel("Number of Passengers")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_survival_distribution.png",
    dpi=300
)
plt.close()

# ==================================================
# 9. SURVIVAL BY GENDER
# ==================================================

gender_survival = (
    df.groupby("Sex")["Survived"].mean() * 100
)

plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=gender_survival.index,
    y=gender_survival.values
)

ax.bar_label(ax.containers[0], fmt="%.1f%%")

plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_survival_by_gender.png",
    dpi=300
)
plt.close()

# ==================================================
# 10. SURVIVAL BY PASSENGER CLASS
# ==================================================

class_survival = (
    df.groupby("Pclass")["Survived"].mean() * 100
)

plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=class_survival.index,
    y=class_survival.values
)

ax.bar_label(ax.containers[0], fmt="%.1f%%")

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "08_survival_by_class.png",
    dpi=300
)
plt.close()

# ==================================================
# 11. AGE AND SURVIVAL
# ==================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Age",
    hue="Survived",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Age Distribution by Survival Status")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "09_age_and_survival.png",
    dpi=300
)
plt.close()

# ==================================================
# 12. FARE AND SURVIVAL
# ==================================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="Survived",
    y="Fare"
)

plt.title("Fare Distribution by Survival Status")
plt.xlabel("Survival Status (0 = No, 1 = Yes)")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "10_fare_and_survival.png",
    dpi=300
)
plt.close()

# ==================================================
# 13. SURVIVAL BY EMBARKATION PORT
# ==================================================

port_survival = (
    df.groupby("Embarked")["Survived"].mean() * 100
)

plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=port_survival.index,
    y=port_survival.values
)

ax.bar_label(ax.containers[0], fmt="%.1f%%")

plt.title("Survival Rate by Embarkation Port")
plt.xlabel("Embarkation Port")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "11_survival_by_port.png",
    dpi=300
)
plt.close()

# ==================================================
# 14. FAMILY SIZE ANALYSIS
# ==================================================

df_analysis = df.copy()

df_analysis["FamilySize"] = (
    df_analysis["SibSp"] +
    df_analysis["Parch"] + 1
)

family_survival = (
    df_analysis.groupby("FamilySize")["Survived"].mean()
    * 100
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=family_survival.index,
    y=family_survival.values
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "12_family_size_survival.png",
    dpi=300
)
plt.close()

# ==================================================
# 15. KEY FINDINGS
# ==================================================

overall_survival = df["Survived"].mean() * 100

findings = f"""
TITANIC EDA - KEY FINDINGS
=========================

Dataset Overview
----------------
Total passengers: {len(df)}
Total original features: {df.shape[1]}
Overall survival rate: {overall_survival:.2f}%
Duplicate records: {df.duplicated().sum()}

Missing Data
------------
Age: {df['Age'].isnull().sum()}
Cabin: {df['Cabin'].isnull().sum()}
Embarked: {df['Embarked'].isnull().sum()}

Survival by Gender
------------------
{gender_survival.round(2).to_string()}

Survival by Passenger Class
---------------------------
{class_survival.round(2).to_string()}

Survival by Embarkation Port
----------------------------
{port_survival.round(2).to_string()}

Numerical Feature Skewness
--------------------------
{df[numeric_columns].skew().round(3).to_string()}

Key Observations
----------------
1. Female passengers had a higher observed survival rate.
2. First-class passengers had the highest survival rate
   among passenger classes.
3. Fare distribution is positively skewed.
4. Boxplots reveal extreme values in several features.
5. Cabin contains substantial missing information.
6. Passenger class and fare show associations with survival.
7. Family size may provide useful predictive information.

Limitations
-----------
Correlation does not imply causation.
Missing data may affect the observed relationships.
Small subgroup sizes can produce unstable survival rates.
Outliers are retained to preserve original data patterns.
"""

print(findings)

(OUTPUT_DIR / "key_findings.txt").write_text(
    findings,
    encoding="utf-8"
)

# Export grouped statistics
gender_survival.to_csv(
    OUTPUT_DIR / "survival_by_gender.csv",
    header=["SurvivalRatePercent"]
)

class_survival.to_csv(
    OUTPUT_DIR / "survival_by_class.csv",
    header=["SurvivalRatePercent"]
)

port_survival.to_csv(
    OUTPUT_DIR / "survival_by_port.csv",
    header=["SurvivalRatePercent"]
)

family_survival.to_csv(
    OUTPUT_DIR / "survival_by_family_size.csv",
    header=["SurvivalRatePercent"]
)

# ==================================================
# 16. FINAL VALIDATION
# ==================================================

assert df.shape == (891, 12)
assert len(list(OUTPUT_DIR.glob("*.png"))) >= 12
assert (OUTPUT_DIR / "summary_statistics.csv").exists()
assert (OUTPUT_DIR / "key_findings.txt").exists()

print("\n" + "=" * 60)
print("SUCCESS: All EDA operations completed.")
print("Visualizations generated:",
      len(list(OUTPUT_DIR.glob("*.png"))))
print("TASK 2 COMPLETED SUCCESSFULLY.")
print("=" * 60)
