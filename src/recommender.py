"""
Personalized Medicine Recommendation System - recommendation logic.

How a recommendation is made for one patient:
  1. Candidate drugs = drugs that real patients used for this condition
     (from models/drug_stats.csv, built from the UCI Drug Review Dataset).
  2. Score = 0.6 * P(High effectiveness) from the trained ML model
           + 0.4 * (real mean rating of that drug for this condition / 10)
  3. PERSONALIZATION layer (rules, applied before ranking):
       - a drug the patient says previously did NOT work for them is excluded
         (the Panadol example: Acetaminophen did not help the friend -> excluded)
       - a drug matching the patient's allergy text is excluded
  4. SAFETY layer (rules, applied before ranking / as warnings):
       - age < 16            -> Aspirin-containing drugs excluded (Reye's syndrome risk)
       - ulcer/asthma/kidney -> Ibuprofen excluded
       - liver issue         -> CAUTION flag on Acetaminophen-containing drugs
       - pregnancy           -> general CAUTION flag on every recommendation
       - known prescription opioids -> EXCLUDED from automatic recommendations
         (they score very high in the raw review data because they are strong
         controlled medicines - only a doctor may decide those, never an app)

Run a demo:  python src/recommender.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"

DISCLAIMER = (
    "EDUCATIONAL ONLY: This is a university Core ML demo trained on public patient "
    "review data. It is NOT medical advice. Never start, stop or switch a medicine "
    "without consulting a qualified doctor or pharmacist."
)

# Well-known prescription opioid brand/generic names in the dataset.
# Flagged so a high data score is never shown without its prescription warning.
PRESCRIPTION_OPIOIDS = {
    "oxycodone", "oxycontin", "percocet", "fentanyl", "duragesic", "morphine",
    "ms contin", "methadone", "dilaudid", "hydromorphone", "demerol",
    "meperidine", "lortab", "vicoprofen", "hydrocodone", "codeine",
    "tramadol", "ultram", "norco", "oxymorphone", "buprenorphine",
    "butrans", "nucynta", "tapentadol", "roxicodone", "opana", "suboxone",
    "kadian", "exalgo", "avinza", "zohydro", "embeda", "belbuca",
    "ultracet", "conzip", "rybix", "ryzolt", "butorphanol", "stadol",
    "dihydrocodeine", "nubain", "nalbuphine", "roxicet", "propoxyphene",
    "vicodin", "endocet", "pentazocine", "hysingla", "subutex", "xtampza",
}


def _is_opioid(drug_name: str) -> bool:
    import re

    name = drug_name.lower()
    return any(re.search(rf"\b{re.escape(op)}\b", name) for op in PRESCRIPTION_OPIOIDS)

_cache = {}


def _load():
    if "model" not in _cache:
        bundle = joblib.load(MODELS_DIR / "best_model.joblib")
        _cache["model"] = bundle["pipeline"]
        _cache["stats"] = pd.read_csv(MODELS_DIR / "drug_stats.csv")
        with open(MODELS_DIR / "conditions.json", encoding="utf-8") as f:
            _cache["conditions"] = json.load(f)
    return _cache["model"], _cache["stats"], _cache["conditions"]


def get_conditions() -> list:
    _, _, conditions = _load()
    return conditions


def _contains(drug_name: str, keyword: str) -> bool:
    return keyword.lower() in drug_name.lower()


def recommend(
    condition: str,
    age: int = 25,
    previous_drug: str = "",
    previous_worked: bool = True,
    allergies: str = "",
    issues: list = None,
    top_n: int = 3,
    min_reviews: int = 10,
) -> dict:
    """Return Top-N personalized recommendations for one patient profile."""
    issues = [i.lower() for i in (issues or [])]
    model, stats, _ = _load()

    candidates = stats[
        (stats["condition"] == condition) & (stats["review_count"] >= min_reviews)
    ].copy()

    excluded = []   # (drug, reason) removed by personalization / safety rules
    kept = []
    for _, row in candidates.iterrows():
        drug = row["drugName"]
        reason = None
        if _is_opioid(drug):
            reason = (
                "excluded from automatic recommendation: controlled prescription-only "
                "medicine - only a doctor can decide this"
            )
        elif previous_drug and not previous_worked and drug.lower() == previous_drug.lower():
            reason = f"excluded: {drug} previously did NOT work for this patient"
        elif allergies and (
            allergies.lower() in drug.lower() or drug.lower() in allergies.lower()
        ):
            reason = f"excluded: possible allergy match ({allergies})"
        elif age < 16 and _contains(drug, "aspirin"):
            reason = "excluded: Aspirin is not recommended under age 16 (Reye's syndrome risk)"
        elif any(i in issues for i in ("ulcer", "asthma", "kidney")) and _contains(drug, "ibuprofen"):
            reason = "excluded: Ibuprofen is risky with ulcer / asthma / kidney issues"
        if reason:
            excluded.append((drug, reason))
        else:
            kept.append(row)

    recommendations = []
    for row in kept:
        drug = row["drugName"]
        features = pd.DataFrame(
            [{
                "condition": condition,
                "drugName": drug,
                "usefulCount_log": float(row["median_useful"]),
                "review_length": float(row["median_review_len"]),
            }]
        )
        # usefulCount in stats is the raw median; the model was trained on log1p
        import numpy as np

        features["usefulCount_log"] = np.log1p(features["usefulCount_log"])
        proba = model.predict_proba(features)[0]
        classes = list(model.classes_)
        p_high = float(proba[classes.index("High")]) if "High" in classes else 0.0
        score = 0.6 * p_high + 0.4 * (float(row["mean_rating"]) / 10.0)

        warnings = []
        if "liver" in issues and _contains(drug, "acetaminophen"):
            warnings.append(
                "CAUTION: liver issue reported - Acetaminophen needs extra care; "
                "doctor/pharmacist guidance required."
            )
        if "pregnancy" in issues:
            warnings.append(
                "CAUTION: pregnancy reported - any medicine in pregnancy needs a doctor's approval."
            )
        recommendations.append(
            {
                "drug": drug,
                "predicted_high_effectiveness": round(p_high, 3),
                "mean_rating_real_reviews": round(float(row["mean_rating"]), 2),
                "review_count": int(row["review_count"]),
                "score": round(score, 3),
                "warnings": warnings,
            }
        )

    recommendations.sort(key=lambda r: r["score"], reverse=True)
    return {
        "condition": condition,
        "recommendations": recommendations[:top_n],
        "excluded": excluded,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    # ---- The Panadol example from the project proposal ----
    # Assad: Acetaminophen (Panadol) works. His friend: same Pain, took
    # Acetaminophen, it did NOT work -> system must recommend something else.
    result = recommend(
        condition="Pain",
        age=24,
        previous_drug="Acetaminophen",
        previous_worked=False,
        issues=[],
    )
    print("Patient: 24 years old, condition = Pain")
    print("Previous medicine: Acetaminophen (Panadol) - did NOT work\n")
    for i, rec in enumerate(result["recommendations"], 1):
        print(
            f"{i}. {rec['drug']}  | score {rec['score']} | "
            f"P(High effectiveness) {rec['predicted_high_effectiveness']} | "
            f"real mean rating {rec['mean_rating_real_reviews']}/10 "
            f"({rec['review_count']} reviews)"
        )
        for w in rec["warnings"]:
            print(f"     WARNING: {w}")
    opioid_excluded = [d for d, r in result["excluded"] if "prescription-only" in r]
    for drug, reason in result["excluded"]:
        if "prescription-only" not in reason:
            print(f"Excluded: {drug} - {reason}")
    if opioid_excluded:
        print(
            f"Also excluded: {len(opioid_excluded)} controlled prescription-only "
            f"medicines (e.g. {', '.join(opioid_excluded[:3])}) - only a doctor can decide those."
        )
    print("\n" + result["disclaimer"])
