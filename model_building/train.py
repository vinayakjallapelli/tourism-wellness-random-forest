from pathlib import Path
import json
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             classification_report, brier_score_loss)
from model_building.prepare import FEATURES, CATEGORICAL

def train_model():
    training = pd.read_csv("splits/Xtrain.csv")
    testing = pd.read_csv("splits/Xtest.csv")
    y_train = pd.read_csv("splits/ytrain.csv")["ProdTaken"]
    y_test = pd.read_csv("splits/ytest.csv")["ProdTaken"]
    numeric = [name for name in FEATURES if name not in CATEGORICAL]
    transform = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("category", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])
    pipeline = Pipeline([
        ("preprocess", transform),
        ("forest", RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=1))
    ])
    grid = {"forest__max_depth": [8, None], "forest__min_samples_leaf": [1, 5],
            "forest__class_weight": [None, "balanced"]}
    search = GridSearchCV(pipeline, grid, scoring="average_precision",
                          cv=StratifiedKFold(4, shuffle=True, random_state=42),
                          n_jobs=1, return_train_score=True, error_score="raise")
    search.fit(training, y_train)
    results = pd.DataFrame(search.cv_results_)
    trials = results[["params", "mean_test_score", "std_test_score", "mean_train_score",
                      "rank_test_score"]].copy()
    trials["params"] = trials["params"].map(json.dumps)
    trials = trials.sort_values("rank_test_score")
    Path("experiments").mkdir(exist_ok=True)
    trials.to_csv("experiments/trials.csv", index=False)
    winner = search.best_estimator_
    probabilities = winner.predict_proba(testing)[:, 1]
    decisions = winner.predict(testing)
    metrics = {
        "average_precision": average_precision_score(y_test, probabilities),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "accuracy": accuracy_score(y_test, decisions),
        "precision": precision_score(y_test, decisions, zero_division=0),
        "recall": recall_score(y_test, decisions, zero_division=0),
        "f1": f1_score(y_test, decisions, zero_division=0),
        "brier": brier_score_loss(y_test, probabilities),
        "cv_average_precision": search.best_score_
    }
    Path("deployment").mkdir(exist_ok=True)
    joblib.dump(winner, "deployment/model.joblib", compress=3)
    metadata = {"model": "Random forest", "features": FEATURES, "parameters": search.best_params_,
                "metrics": metrics, "threshold": 0.5}
    Path("deployment/model_metadata.json").write_text(json.dumps(metadata, indent=2))
    pd.DataFrame({"actual": y_test, "probability": probabilities, "prediction": decisions}).to_csv(
        "experiments/holdout.csv", index=False)
    # The CSV is an experiment ledger; the same results are logged to MLflow in CI.
    if os.getenv("ENABLE_MLFLOW") == "1":
        import mlflow
        mlflow.set_tracking_uri("sqlite:///experiments/tracking.db")
        mlflow.set_experiment("random-forest-wellness")
        with mlflow.start_run(run_name="selected-forest"):
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)
            for trial in results.to_dict("records"):
                with mlflow.start_run(nested=True):
                    mlflow.log_params(trial["params"])
                    mlflow.log_metrics({"cv_ap": trial["mean_test_score"],
                                        "cv_sd": trial["std_test_score"]})
            mlflow.log_artifact("experiments/trials.csv")
    print("Selected parameters:", search.best_params_)
    print("Validation average precision:", round(search.best_score_, 4))
    print(classification_report(y_test, decisions, digits=3, zero_division=0))
    print(pd.Series(metrics).round(4).to_string())

if __name__ == "__main__":
    train_model()
