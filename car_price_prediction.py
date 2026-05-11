# ==========================================
# CAR PRICE PREDICTION PROJECT
# ==========================================

# -------------------------------
# STEP 1 — Import Libraries
# -------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------------
# STEP 2 — Load Dataset
# -------------------------------

df = pd.read_csv("data/car_data.csv")

# -------------------------------
# STEP 3 — Show Dataset
# -------------------------------

print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATASET INFO")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

# -------------------------------
# STEP 4 — Data Cleaning
# -------------------------------

df = df.dropna()

# -------------------------------
# STEP 5 — Feature Engineering
# -------------------------------

# Car Age
df["Car_Age"] = 2025 - df["Year"]

# Remove unnecessary columns
df = df.drop(["Car_Name", "Year"], axis=1)

# -------------------------------
# STEP 6 — Convert Categorical Data
# -------------------------------

df = pd.get_dummies(df, drop_first=True)

# -------------------------------
# STEP 7 — Features and Target
# -------------------------------

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# -------------------------------
# STEP 8 — Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# STEP 9 — Train Model
# -------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------------
# STEP 10 — Predictions
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# STEP 11 — Model Evaluation
# -------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# -------------------------------
# STEP 12 — Actual vs Predicted
# -------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted Car Prices")

plt.show()

# -------------------------------
# STEP 13 — Correlation Heatmap
# -------------------------------

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.show()

# -------------------------------
# STEP 14 — Custom Prediction
# -------------------------------

print("\nPROJECT COMPLETED")