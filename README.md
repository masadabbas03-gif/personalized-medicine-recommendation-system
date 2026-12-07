# Personalized Medicine Recommendation System using Machine Learning

**University Core ML Project** — Muhammad Assad Abbas, BS Artificial Intelligence, The Islamia University of Bahawalpur

## The problem

One medicine does not work the same for everyone. **Panadol (Acetaminophen) relieves one person's pain, but the same tablet does almost nothing for his friend.** Age, weight, liver health, other diseases, allergies and the body's own response all change how a drug works.

This system learns from **161,297 real patient reviews** which drug is likely to be effective for a given condition — and then personalizes the answer for the individual patient:

- A drug that **previously did not work** for this patient is excluded (the Panadol example).
- A drug matching the patient's **allergy** is excluded.
- A rule-based **safety layer** applies medical common-sense filters (details below).

## How it works

```
Patient profile (condition, age, previous medicine, allergies, health issues)
        |
        v
Candidate drugs for the condition (real review statistics)
        |
        v
ML model -> P(High effectiveness)  +  real mean rating  ->  combined score
        |
        v
Personalization layer (previous failure, allergy)
Safety layer (age < 16, ulcer/asthma/kidney, liver, pregnancy, controlled opioids)
        |
        v
Top-3 personalized recommendations with warnings
```

**ML task:** predict the *effectiveness class* of a drug for a condition —
Low (rating 1–3), Medium (4–6), High (7–10) — from condition, drug name,
`usefulCount` and review length, using a scikit-learn `Pipeline`
(one-hot encoding + scaling, no leakage).

**Safety layer rules (`src/recommender.py`):**

| Patient factor | Rule |
|---|---|
| Age < 16 | Aspirin-containing drugs excluded (Reye's syndrome risk) |
| Ulcer / Asthma / Kidney issue | Ibuprofen excluded |
| Liver issue | Caution flag on Acetaminophen-containing drugs |
| Pregnancy | General caution flag on every recommendation |
| Controlled prescription opioids | **Excluded from automatic recommendations** — they score highest in raw review data because they are strong controlled medicines; only a doctor may decide those |

## Dataset

**UCI Drug Review Dataset (drugs.com reviews)**
- Source: https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com (also mirrored on Kaggle as "Drug Review Dataset")
- Train file: 161,297 reviews · columns: `drugName, condition, review, rating, date, usefulCount`
- Download it and place the TSV files in `data/raw/` (they are **not** included in this repo/zip because of size). The trained model **is** included in `models/`, so the Streamlit demo runs immediately without the dataset.

## Model comparison (real results from `src/train_models.py`)

Training set after filtering: 86,120 rows (top 25 conditions, drugs with ≥100 reviews);
a stratified sample of 49,999 rows was trained on, 20% held out as test. Full report: `reports/model_comparison.md`.

| Model | Accuracy | F1-macro |
|---|---|---|
| Logistic Regression | 0.6566 | 0.3744 |
| Decision Tree | 0.5827 | **0.4382** |
| Random Forest | 0.6082 | 0.4214 |
| KNN (k=5) | 0.6373 | 0.4124 |

**Best model by F1-macro: Decision Tree.** Honest notes for the viva:

- Accuracy alone misleads here — most ratings are "High" (class imbalance), so F1-macro is the fair metric. The **Medium class is the hardest** (patients rarely give middle ratings).
- A Decision Tree outputs near 0/1 probabilities, so the final ranking score also uses each drug's **real mean rating** (score = 0.6 × P(High) + 0.4 × mean rating / 10).
- The dataset contains **no age, weight or genetics** — real personalized medicine needs those. This project demonstrates the concept and adds the patient factors as a rule layer in the demo form.

## Demo — the Panadol example

Patient: 24 years old, **Pain**, took **Acetaminophen (Panadol)** — it did **not** work.

```
1. Ibuprofen            | score 0.948 | real mean rating 8.7/10 (23 reviews)
2. Trolamine salicylate | score 0.940 | real mean rating 8.5/10 (12 reviews)
3. Aleve                | score 0.931 | real mean rating 8.27/10 (11 reviews)
Excluded: Acetaminophen — previously did NOT work for this patient
Also excluded: 52 controlled prescription-only medicines — only a doctor can decide those
```

## How to run (VS Code, Windows)

1. Open this folder in VS Code. Install the recommended extensions when prompted (Python, Jupyter).
2. Open the integrated terminal (Ctrl + `) and create the environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. (Optional, only to retrain) download the dataset into `data/raw/`, then:
   ```
   python src/train_models.py
   ```
4. Run the demo app:
   ```
   streamlit run app.py
   ```
5. Or open `notebooks/01_personalized_medicine.ipynb` for the step-by-step EDA + modelling notebook (needs the dataset in `data/raw/`).

Quick test of the recommendation logic without the app:
```
python src/recommender.py
```

## Project structure

```
personalized-medicine/
├── app.py                          # Streamlit demo
├── requirements.txt
├── data/raw/                       # dataset goes here (not in zip)
├── models/                         # trained model + drug_stats.csv + conditions.json
├── notebooks/01_personalized_medicine.ipynb
├── reports/model_comparison.md     # real model comparison results
└── src/
    ├── train_models.py             # Core ML: compare 4 models, save the best
    └── recommender.py              # personalization + safety layer, Top-3 ranking
```

## Disclaimer

**EDUCATIONAL ONLY.** This is a university Core ML project trained on public patient review data. It is **not medical advice**. Never start, stop or switch a medicine without consulting a qualified doctor or pharmacist.
