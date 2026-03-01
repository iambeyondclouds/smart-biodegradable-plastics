# train_model.py (Manual-data ONLY version)
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, confusion_matrix

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

CSV_PATH = "manual_biodegradable_data.csv"

FEATURE_COLS = [
    "pct_PLA","pct_PHA","pct_starch","pct_additives",
    "filler_pct","plasticizer_pct","UV",
    "temperature_C","humidity_pct","microbial_index"
]

TARGET_COLS = ["degradation_days", "tensile_strength_MPa"]


def load_manual_dataset():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"{CSV_PATH} not found in project folder.")

    df = pd.read_csv(CSV_PATH)

    # Convert all needed columns to numeric
    for col in FEATURE_COLS + TARGET_COLS + ["env_safe"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing required values
    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS)

    if len(df) < 10:
        raise ValueError("Not enough rows in manual dataset. Add more manual entries.")

    return df


def train_and_save(df):
    os.makedirs("models", exist_ok=True)

    X = df[FEATURE_COLS]
    y_deg = df["degradation_days"]
    y_str = df["tensile_strength_MPa"]
    has_env_safe = "env_safe" in df.columns and df["env_safe"].notna().any()

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_deg_train, y_deg_test = train_test_split(
        X_scaled, y_deg, test_size=0.2, random_state=RANDOM_SEED
    )

    _, _, y_str_train, y_str_test = train_test_split(
        X_scaled, y_str, test_size=0.2, random_state=RANDOM_SEED
    )

    # Train regressors
    deg_model = RandomForestRegressor(n_estimators=150, random_state=RANDOM_SEED)
    deg_model.fit(X_train, y_deg_train)
    print("Degradation MAE:", mean_absolute_error(y_deg_test, deg_model.predict(X_test)))
    print("Degradation R2:", r2_score(y_deg_test, deg_model.predict(X_test)))

    str_model = RandomForestRegressor(n_estimators=150, random_state=RANDOM_SEED + 1)
    str_model.fit(X_train, y_str_train)
    print("Strength MAE:", mean_absolute_error(y_str_test, str_model.predict(X_test)))
    print("Strength R2:", r2_score(y_str_test, str_model.predict(X_test)))

    # Optional classifier
    if has_env_safe:
        clf = RandomForestClassifier(n_estimators=150, random_state=RANDOM_SEED + 2)
        clf.fit(X_scaled, df["env_safe"])
        joblib.dump(clf, "models/envclf_model.joblib")
        print("Classifier trained and saved.")
    else:
        print("env_safe not found. Classifier skipped.")

    # Save models
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(deg_model, "models/deg_model.joblib")
    joblib.dump(str_model, "models/str_model.joblib")

    print("Models saved successfully in models/ folder.")


def main():
    print("Loading MANUAL dataset only...")
    df = load_manual_dataset()
    print("Rows loaded:", len(df))
    train_and_save(df)


if __name__ == "__main__":
    main()
