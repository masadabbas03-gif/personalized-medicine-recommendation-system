"""
Personalized Medicine Recommendation System - Streamlit demo.

Run:  streamlit run app.py
(First run `python src/train_models.py` once if models/ files are missing -
the project zip already includes a trained model, so the demo works directly.)

EDUCATIONAL ONLY - not medical advice.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from recommender import DISCLAIMER, get_conditions, recommend  # noqa: E402

st.set_page_config(page_title="Personalized Medicine Recommendation System", page_icon="💊")

st.title("💊 Personalized Medicine Recommendation System")
st.caption("University Core ML Project - Muhammad Assad Abbas, BS Artificial Intelligence")
st.warning(DISCLAIMER)

conditions = get_conditions()

with st.form("patient_form"):
    st.subheader("Patient profile")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=100, value=24)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        weight = st.number_input("Weight (kg, optional)", min_value=0, max_value=250, value=0)
    with col2:
        condition = st.selectbox("Condition", conditions, index=conditions.index("Pain") if "Pain" in conditions else 0)
        previous_drug = st.text_input(
            "Previous medicine tried (e.g. Acetaminophen for Panadol)", value="Acetaminophen"
        )
        previous_worked_label = st.selectbox(
            "Did that medicine work?", ["Yes, it worked", "No, it did not work", "Not tried any"]
        )
        allergies = st.text_input("Allergies (medicine name, if any)", value="")

    st.subheader("Existing health issues (safety filter)")
    issue_cols = st.columns(5)
    issues = []
    for col, label in zip(
        issue_cols, ["Liver", "Kidney", "Asthma", "Ulcer", "Pregnancy"]
    ):
        if col.checkbox(label):
            issues.append(label.lower())

    submitted = st.form_submit_button("Get personalized recommendations")

if submitted:
    previous_worked = previous_worked_label == "Yes, it worked"
    if previous_worked_label == "Not tried any":
        previous_drug = ""
    result = recommend(
        condition=condition,
        age=int(age),
        previous_drug=previous_drug.strip(),
        previous_worked=previous_worked,
        allergies=allergies.strip(),
        issues=issues,
    )

    st.subheader(f"Top recommendations for: {condition}")
    if not result["recommendations"]:
        st.error("No safe recommendation found for this profile - please consult a doctor.")
    for i, rec in enumerate(result["recommendations"], 1):
        with st.container(border=True):
            st.markdown(f"### {i}. {rec['drug']}")
            st.write(
                f"**Predicted probability of HIGH effectiveness:** "
                f"{rec['predicted_high_effectiveness']:.0%}  |  "
                f"**Real patient mean rating:** {rec['mean_rating_real_reviews']}/10 "
                f"from {rec['review_count']} reviews  |  **Combined score:** {rec['score']}"
            )
            for warning in rec["warnings"]:
                st.warning(warning)

    personal_excluded = [
        (d, r) for d, r in result["excluded"] if "prescription-only" not in r
    ]
    opioid_excluded = [d for d, r in result["excluded"] if "prescription-only" in r]
    if personal_excluded:
        st.subheader("Excluded for THIS patient (personalization + safety)")
        for drug, reason in personal_excluded:
            st.write(f"- **{drug}** - {reason}")
    if opioid_excluded:
        st.info(
            f"{len(opioid_excluded)} controlled prescription-only medicines were excluded "
            "from automatic recommendation - only a doctor can decide those."
        )

    st.caption(DISCLAIMER)
