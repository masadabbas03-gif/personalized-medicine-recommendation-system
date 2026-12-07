# Model Comparison - Personalized Medicine Recommendation System

Dataset: UCI Drug Review Dataset (drugs.com), train file rows after filtering: 86120; training sample used: 49999 rows (stratified, seed 42); test split: 20%.

Target: effectiveness class from patient rating (Low 1-3, Medium 4-6, High 7-10).

| Model | Accuracy | F1-macro |
|---|---|---|
| Decision Tree | 0.5827 | 0.4382 |
| Random Forest | 0.6082 | 0.4214 |
| KNN (k=5) | 0.6373 | 0.4124 |
| Logistic Regression | 0.6566 | 0.3744 |

**Best model (by F1-macro): Decision Tree**

## Classification report - best model

```
              precision    recall  f1-score   support

        High       0.72      0.73      0.73      6432
         Low       0.37      0.38      0.37      2262
      Medium       0.22      0.20      0.21      1306

    accuracy                           0.58     10000
   macro avg       0.44      0.44      0.44     10000
weighted avg       0.58      0.58      0.58     10000

```

Note: effectiveness also depends on individual patient factors that are NOT in
this dataset (age, weight, genetics, other medicines). That is why the project
adds a rule-based safety/personalization layer in src/recommender.py.
This system is for EDUCATIONAL purposes only - it is not medical advice.