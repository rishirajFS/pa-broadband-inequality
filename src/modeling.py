"""
XGBoost model for predicting broadband speeds from demographic features.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import partial_dependence
import xgboost as xgb

PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "data" / "models"


FEATURE_COLS = [
    "median_household_income",
    "total_population",
    "median_age",
    "pop_density",
    "pct_white",
    "pct_black",
    "pct_asian",
    "pct_minority",
    "pct_bachelors_plus",
    "pct_broadband",
    "pct_no_internet",
    "pct_below_poverty",
    "total_housing_units",
    "provider_count",
]

TARGET_COL = "median_download_mbps"

FEATURE_CATEGORIES = {
    "median_household_income": "Income",
    "total_population": "Geography",
    "median_age": "Demographics",
    "pop_density": "Geography",
    "pct_white": "Race",
    "pct_black": "Race",
    "pct_asian": "Race",
    "pct_minority": "Race",
    "pct_bachelors_plus": "Education",
    "pct_broadband": "Internet Access",
    "pct_no_internet": "Internet Access",
    "pct_below_poverty": "Income",
    "total_housing_units": "Geography",
    "provider_count": "Infrastructure",
}


def train_model():
    """Train XGBoost model and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "pa_broadband_demographics.csv")

    # Drop rows with missing target or features
    model_df = df[FEATURE_COLS + [TARGET_COL, "county_name"]].dropna().copy()
    print(f"Training samples after dropping NaN: {len(model_df)}")

    X = model_df[FEATURE_COLS]
    y = model_df[TARGET_COL]

    # Encode urban/rural as feature
    X = X.copy()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Hyperparameter search
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }

    base_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        base_model, param_grid, cv=5, scoring="r2", n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"Best params: {grid_search.best_params_}")

    # Evaluate
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)

    metrics = {
        "train_r2": round(r2_score(y_train, y_pred_train), 4),
        "test_r2": round(r2_score(y_test, y_pred_test), 4),
        "test_rmse": round(np.sqrt(mean_squared_error(y_test, y_pred_test)), 2),
        "test_mae": round(mean_absolute_error(y_test, y_pred_test), 2),
        "best_params": grid_search.best_params_,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_cols": FEATURE_COLS,
    }

    print(f"Train R2: {metrics['train_r2']}")
    print(f"Test R2:  {metrics['test_r2']}")
    print(f"Test RMSE: {metrics['test_rmse']} Mbps")
    print(f"Test MAE:  {metrics['test_mae']} Mbps")

    # Feature importances
    importances = best_model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": importances,
        "category": [FEATURE_CATEGORIES[f] for f in FEATURE_COLS],
    }).sort_values("importance", ascending=False)

    print("\nTop features:")
    for _, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f} ({row['category']})")

    # Partial dependence for top 3 features
    top_features = importance_df.head(3)["feature"].tolist()
    pdp_data = {}
    for feat in top_features:
        feat_idx = FEATURE_COLS.index(feat)
        result = partial_dependence(best_model, X_train, [feat_idx], kind="average")
        pdp_data[feat] = {
            "values": result["grid_values"][0].tolist(),
            "avg_predictions": result["average"][0].tolist(),
        }

    # Predictions for scatter plot
    predictions_df = pd.DataFrame({
        "actual": y_test.values,
        "predicted": y_pred_test,
        "residual": y_test.values - y_pred_test,
    })

    # Save everything
    with open(MODELS_DIR / "xgb_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    importance_df.to_csv(MODELS_DIR / "feature_importances.csv", index=False)

    with open(MODELS_DIR / "pdp_data.json", "w") as f:
        json.dump(pdp_data, f)

    predictions_df.to_csv(MODELS_DIR / "predictions.csv", index=False)

    print("\nModel artifacts saved to data/models/")
    return best_model, metrics


if __name__ == "__main__":
    train_model()
