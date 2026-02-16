import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_squared_error, r2_score

print("Loading dataset...")

# Load data
df = pd.read_csv("bookings.csv")

print("Initial Shape:", df.shape)

# Basic cleaning
df = df.drop_duplicates()
df = df.fillna(0)

print("After Cleaning Shape:", df.shape)

# Convert datetime if exists
if "booking_time" in df.columns:
    df["booking_time"] = pd.to_datetime(df["booking_time"], errors="coerce")
    df["hour"] = df["booking_time"].dt.hour.fillna(0)

# ---------------------------------
# Select only numeric columns
# ---------------------------------
df_numeric = df.select_dtypes(include=[np.number])

print("Numeric Columns Used:", df_numeric.columns.tolist())

# ---------------------------------
# Cancellation Classification Model
# ---------------------------------
if "booking_status" in df.columns:

    print("\nTraining Cancellation Model...")

    y = df["booking_status"]
    X = df_numeric.copy()

    # Remove target leakage if numeric version exists
    if "fare_amount" in X.columns:
        X = X.drop("fare_amount", axis=1)

    if len(X) > 0:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        clf = RandomForestClassifier(n_estimators=50)
        clf.fit(X_train, y_train)

        pred = clf.predict(X_test)

        print("\nClassification Report:")
        print(classification_report(y_test, pred))

    else:
        print("Not enough numeric data for classification.")

# ---------------------------------
# Fare Regression Model
# ---------------------------------
if "fare_amount" in df.columns:

    print("\nTraining Fare Prediction Model...")

    y = df["fare_amount"]
    X = df_numeric.drop("fare_amount", axis=1, errors="ignore")

    if len(X) > 0:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        reg = RandomForestRegressor(n_estimators=50)
        reg.fit(X_train, y_train)

        pred = reg.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        print("\nRegression Results:")
        print("RMSE:", rmse)
        print("R2 Score:", r2)

    else:
        print("Not enough numeric data for regression.")

print("\nProject Execution Completed.")
