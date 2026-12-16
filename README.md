# Financial Health Prediction (Zindi)

Classifying the financial health (Low, Medium, High) of small businesses in
Eswatini, Lesotho, Malawi and Zimbabwe from survey data.
9,618 training rows, 2,405 test rows.

**Final rank: 131 of 766 (top 17%).**

## The challenge in the data
- Imbalanced classes: Low 6,280, Medium 2,868, High 470
- Countries differ a lot. Lesotho has only 6 High cases and many missing answers.

## What I tried

| Version | Idea | Leaderboard score |
|---|---|---|
| v7 | Tuned CatBoost | 0.8904 |
| v11 fast | Engineered features, single seed | 0.8930 |
| v11 full | Same, 5 seeds | 0.8902 |
| v13 | Within-country percentile ranks, stress and informality features | 0.8941 |
| v14 | More ranks and interactions | 0.8915 |
| v15 | Pruned to 93 features | 0.8898 |
| v16 | One model per country | 0.8928 |
| v17 | Country models, global model for Lesotho | 0.8898 |
| Pseudo-labelling | Added test rows predicted with at least 0.90 confidence | 0.8949 |
| Two-stage + pseudo-labels | Low vs not Low, then Medium vs High | My best; see below |

I also tried stacking CatBoost, LightGBM and XGBoost, threshold changes, and
ordinal approaches (regression, cumulative probabilities, class weights).

## What I learned
- **More features did not mean a better score.** v14 added features and dropped.
- **Country context mattered.** Ranking a business against others in its own
  country put insurance rank among the most important features.
- **Per-country models could not fix Lesotho.** Neither a local nor a global
  model identified any of its 6 High cases in cross-validation.
- **Cross-validation and the leaderboard often disagreed.** Many differences were
  only a few predictions, so some were probably noise.
- **Splitting the problem in two** follows the order Low < Medium < High. It
  showed a cross-validation accuracy of 0.9011 against 0.8837 for one three-class
  model. I no longer have that code, so I cannot verify the gain.

## Files
- `experiments/`: my working notebooks, including dead ends
- `two_stage.py`: a reconstruction of the two-stage approach, not the original code
- `solution.ipynb`: a single CatBoost model with pseudo-labelling

## Limitations
- Some feature weights in the code came from the training labels, including rows
  later used for validation, so cross-validation scores may be optimistic.
- The single-model notebook also used validation folds for early stopping.

## Run
Download `Train.csv` and `Test.csv` from the competition page on Zindi into a
`data/` folder. The data is not included here.

    pip install -r requirements.txt
    python two_stage.py
