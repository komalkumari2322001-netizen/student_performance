"""
data_generation.py
Generates synthetic student performance dataset
"""
import numpy as np
import pandas as pd

def generate_data(n_samples=1000, random_state=42):
    np.random.seed(random_state)

    # Features
    study_hours = np.random.uniform(0, 10, n_samples)          # hours/day
    attendance = np.random.uniform(40, 100, n_samples)          # percentage
    previous_score = np.random.uniform(30, 100, n_samples)      # previous exam
    sleep_hours = np.random.uniform(4, 10, n_samples)           # hours/day
    extracurricular = np.random.randint(0, 3, n_samples)        # 0,1,2 activities
    parent_education = np.random.randint(0, 4, n_samples)       # 0=None,1=HS,2=UG,3=PG
    internet_access = np.random.randint(0, 2, n_samples)        # 0=No,1=Yes

    # Target: Final Score (0-100) with realistic relationships + noise
    final_score = (
        0.30 * previous_score +
        3.5 * study_hours +
        0.25 * attendance +
        1.2 * sleep_hours +
        2.0 * extracurricular +
        2.5 * parent_education +
        3.0 * internet_access +
        np.random.normal(0, 5, n_samples)  # noise
    )
    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame({
        "study_hours": np.round(study_hours, 2),
        "attendance": np.round(attendance, 1),
        "previous_score": np.round(previous_score, 1),
        "sleep_hours": np.round(sleep_hours, 2),
        "extracurricular": extracurricular,
        "parent_education": parent_education,
        "internet_access": internet_access,
        "final_score": np.round(final_score, 1),
    })

    return df


if __name__ == "__main__":
    df = generate_data(1500)
    df.to_csv("student_data.csv", index=False)
    print(f"✅ Generated {len(df)} records → student_data.csv")
    print(df.head())
    print("\nSummary stats:")
    print(df.describe().round(2))