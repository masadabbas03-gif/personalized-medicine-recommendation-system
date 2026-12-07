"""
Personalized Medicine Recommendation System - Core ML training script.

Trains and compares 4 classic ML models that predict how EFFECTIVE a drug
will be for a given condition, using the UCI Drug Review Dataset
(drugs.com reviews).

Target (effectiveness class, from the patient's 1-10 rating):
    Low    = rating 1-3
    Medium = rating 4-6
    High   = rating 7-10

Features:
    condition, drugName   (categorical, one-hot encoded)
    usefulCount           (how many readers found the review useful, log-scaled)
    review_length         (number of characters in the review text)

Run:  python src/train_models.py
Outputs:
    models/best_model.joblib      - best pipeline (preprocessing + model)
    models/drug_stats.csv         - per (condition, drug) real rating stats
    models/conditions.json        - conditions the demo app can offer
    reports/model_comparison.md   - accuracy / F1-macro comparison table
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent.parent
RAW_TRAIN = BASE / "data" / "raw" / "drugsComTrain_raw.tsv"
MODELS_DIR = BASE / "models"
REPORTS_DIR = BASE / "reports"

TOP_N_CONDITIONS = 25          # keep the 25 most-reviewed conditions
MIN_DRUG_REVIEWS = 100         # only drugs with at least 100 reviews overall
MIN_CONDITION_REVIEWS = 500    # drop tiny / junk condition labels
SAMPLE_SIZE = 50000            # stratified sample so KNN/RF train in minutes
RANDOM_STATE = 42


def effectiveness_class(rating: float) -> str:
    if rating <= 3:
        return "Low"
    if rating <= 6:
        return "Medium"
    return "High"


def load_and_prepare():
    """Returns (training_df, stats_df).

    The MODEL trains only on well-supported drugs (>= MIN_DRUG_REVIEWS reviews),
    but the RECOMMENDER stats are built before that filter: common medicines
    like plain Acetaminophen (30 reviews) and Ibuprofen (85 reviews) have too
    few reviews to train on, yet they must exist as candidates so the
    personalization layer can exclude them (the Panadol example) or rank them.
    For a drug the model never saw, its one-hot columns are all zero and the
    prediction falls back to the condition + numeric features.
    """
    df = pd.read_csv(RAW_TRAIN, sep="\t", index_col=0)
    df = df.dropna(subset=["drugName", "condition", "review", "rating"])
    df["review_length"] = df["review"].astype(str).str.len()

    cond_counts = df["condition"].value_counts()
    keep_conditions = cond_counts[cond_counts >= MIN_CONDITION_REVIEWS].head(
        TOP_N_CONDITIONS
    ).index
    df = df[df["condition"].isin(keep_conditions)].copy()

    stats = build_stats(df)

    drug_counts = df["drugName"].value_counts()
    keep_drugs = drug_counts[drug_counts >= MIN_DRUG_REVIEWS].index
    df = df[df["drugName"].isin(keep_drugs)].copy()

    df["usefulCount_log"] = np.log1p(df["usefulCount"])
    df["effectiveness"] = df["rating"].apply(effectiveness_class)
    return df, stats


def build_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Real per-(condition, drug) statistics used by the recommender."""
    stats = (
        df.groupby(["condition", "drugName"])
        .agg(
            mean_rating=("rating", "mean"),
            review_count=("rating", "size"),
            median_useful=("usefulCount", "median"),
            median_review_len=("review_length", "median"),
        )
        .reset_index()
    )
    return stats[stats["review_count"] >= 5].reset_index(drop=True)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df, stats = load_and_prepare()
    print(f"Rows after filtering: {len(df)}")
    print(f"Conditions kept: {df['condition'].nunique()}, drugs kept: {df['drugName'].nunique()}")
    print("Class balance:\n", df["effectiveness"].value_counts(normalize=True).round(3))

    # Save the real drug statistics for the recommender / app
    stats.to_csv(MODELS_DIR / "drug_stats.csv", index=False)
    with open(MODELS_DIR / "conditions.json", "w", encoding="utf-8") as f:
        json.dump(sorted(df["condition"].unique().tolist()), f, indent=2)

    # Stratified sample for training (honest note: full filtered set is larger)
    if len(df) > SAMPLE_SIZE:
        parts = []
        for _, group in df.groupby("effectiveness"):
            n = int(SAMPLE_SIZE * len(group) / len(df))
            parts.append(group.sample(n=n, random_state=RANDOM_STATE))
        sample = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE)
    else:
        sample = df
    print(f"Training sample size: {len(sample)}")

    features = ["condition", "drugName", "usefulCount_log", "review_length"]
    X = sample[features]
    y = sample["effectiveness"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["condition", "drugName"]),
            ("num", StandardScaler(), ["usefulCount_log", "review_length"]),
        ]
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }

    results = []
    best_name, best_f1, best_pipe = None, -1.0, None
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        results.append({"Model": name, "Accuracy": round(acc, 4), "F1-macro": round(f1, 4)})
        print(f"{name:22s} accuracy={acc:.4f}  F1-macro={f1:.4f}")
        if f1 > best_f1:
            best_name, best_f1, best_pipe = name, f1, pipe

    results_df = pd.DataFrame(results).sort_values("F1-macro", ascending=False)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_pred = best_pipe.predict(X_test)
    report_txt = classification_report(y_test, best_pred)

    md = [
        "# Model Comparison - Personalized Medicine Recommendation System",
        "",
        f"Dataset: UCI Drug Review Dataset (drugs.com), train file rows after filtering: "
        f"{len(df)}; training sample used: {len(sample)} rows "
        f"(stratified, seed {RANDOM_STATE}); test split: 20%.",
        "",
        "Target: effectiveness class from patient rating (Low 1-3, Medium 4-6, High 7-10).",
        "",
        "| Model | Accuracy | F1-macro |",
        "|---|---|---|",
    ]
    for _, row in results_df.iterrows():
        md.append(f"| {row['Model']} | {row['Accuracy']} | {row['F1-macro']} |")
    md += [
        "",
        f"**Best model (by F1-macro): {best_name}**",
        "",
        "## Classification report - best model",
        "",
        "```",
        report_txt,
        "```",
        "",
        "Note: effectiveness also depends on individual patient factors that are NOT in",
        "this dataset (age, weight, genetics, other medicines). That is why the project",
        "adds a rule-based safety/personalization layer in src/recommender.py.",
        "This system is for EDUCATIONAL purposes only - it is not medical advice.",
    ]
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(md), encoding="utf-8")

    joblib.dump(
        {"pipeline": best_pipe, "best_model_name": best_name, "classes": ["Low", "Medium", "High"]},
        MODELS_DIR / "best_model.joblib",
    )
    print(f"\nBest model: {best_name} (F1-macro {best_f1:.4f}) -> saved to models/best_model.joblib")
    print("Comparison table -> reports/model_comparison.md")


if __name__ == "__main__":
    main()
