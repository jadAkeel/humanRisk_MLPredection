# Ten-year coronary heart disease classification

This project trains a decision tree to classify the `TenYearCHD` outcome in a Framingham dataset. It examines how preprocessing, class weights and pruning affect the balance between missed cases and false positives.

[Training script](framinghamV2.py) · [Feature engineering](Tools/feature_enginner.py) · [Preprocessing tests](tests/test_feature_engineering.py)

## Results on the held-out split

The tree correctly classified 1,542 of 2,228 rows. Accuracy and balanced accuracy were both **69.21%** because the test split contained equal numbers of positive and negative examples.

| Actual label | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 798 | 316 |
| Positive | 370 | 744 |

The model identified 744 of 1,114 positive examples (66.8%) and 798 of 1,114 negative examples (71.6%). These figures describe a balanced research dataset. They cannot establish the probability of disease for an individual or performance in a general population. This is an educational project and has no clinical validation.

## Training and evaluation

1. [Merge two balanced input files](Tools/merge.py) to create the included `data/framinghamMerged.csv`. The file has 7,426 rows, with 3,713 per class. The training script reads this file directly.
2. Split the rows into 70% training and 30% testing, stratified by outcome with a random seed of 42.
3. Learn clipping bounds and glucose normalization statistics from the training partition. Apply the same transformation to the test partition. Derived features include pulse pressure, its ratio to systolic pressure and a BMI indicator.
4. Fit a class-weighted decision tree. Use five-fold grid search to select tree depth and minimum split and leaf sizes. Compare pruning strengths by five-fold stratified cross-validation using balanced accuracy.
5. Refit on the training partition and evaluate on the held-out rows.

The preprocessing statistics are fixed before cross-validation. Validation folds therefore share those statistics within the training partition. The final test rows are excluded from that fitting step.

## Reproduce the result

Run these commands from the repository root in a fresh Python 3.12 virtual environment. The training command overwrites `data/framingham_feature_enginnered.csv` and `Model_predection/model.pkl`. Use a separate checkout to preserve those files.

```bash
python -m pip install pandas==2.3.3 numpy==2.0.1 scikit-learn==1.7.2 joblib==1.5.2 pytest
python -m pytest -q tests/test_feature_engineering.py
python framinghamV2.py
```

The script prints both accuracy metrics, a classification report, the confusion matrix and feature importances. The saved model contains the fitted tree. Scoring new rows also requires the original training transformations.

The [synthetic data experiment](Tools/generateficitvepatient.py) is separate from this evaluation. The results above come from the held-out rows of the merged file.
