import os
import pandas as pd
import matplotlib.pyplot as plt

# Create visualization folder if it doesn't exist
os.makedirs("visualizations", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/Dataset_titanic.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# Fill missing Age values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("visualizations/age_distribution.png")
plt.close()

# Survival Count
plt.figure(figsize=(5,4))
df["Survived"].value_counts().plot(kind="bar")
plt.title("Survival Count")
plt.savefig("visualizations/survival_count.png")
plt.close()

# Gender Distribution
plt.figure(figsize=(5,4))
df["Sex"].value_counts().plot(kind="bar")
plt.title("Gender Distribution")
plt.savefig("visualizations/gender_distribution.png")
plt.close()

# Passenger Class Distribution
plt.figure(figsize=(5,4))
df["Pclass"].value_counts().plot(kind="bar")
plt.title("Passenger Class Distribution")
plt.savefig("visualizations/passenger_class.png")
plt.close()

# Fare Distribution
plt.figure(figsize=(6,4))
plt.boxplot(df["Fare"])
plt.title("Fare Distribution")
plt.savefig("visualizations/fare_boxplot.png")
plt.close()

print("\nEDA Completed Successfully!")