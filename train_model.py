"""
train_model.py
Trains a RandomForest model to predict student final score
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_generation import generate_data

FEATURES = [
    "study_hours", "attendance", "previous_score",
    "sleep_hours", "extracurricular", "parent_education", "internet_access"
]
TARGET = "final_score"


def train():
    # Load or generate data
    try:
        df = pd.read_csv("student_data.csv")
        print(f"📂 Loaded student_data.csv ({len(df)} rows)")
    except FileNotFoundError:
        print("⚠️  No CSV found, generating data...")
        df = generate_data(1500)
        df.to_csv("student_data.csv", index=False)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluation
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n📊 Model Performance:")
    print(f"   MAE  : {mae:.2f}")
    print(f"   RMSE : {rmse:.2f}")
    print(f"   R²   : {r2:.3f}")

    # Feature importance
    print("\n🔍 Feature Importance:")
    for feat, imp in sorted(
        zip(FEATURES, model.feature_importances_),
        key=lambda x: -x[1]
    ):
        print(f"   {feat:20s} {imp:.3f}")

    # Save model
    joblib.dump(model, "student_model.pkl")
    print("\n✅ Model saved → student_model.pkl")


if __name__ == "__main__":
    train()