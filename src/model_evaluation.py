from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate


def evaluate_cv(model, X, y, cv=5):

    scoring = {
        "f1": "f1",
        "average_precision": "average_precision"
    }

    scores = cross_validate(
        model,
        X,
        y,
        cv=StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=42
        ),
        scoring=scoring,
        n_jobs=-1
    )

    return {
        "f1_mean": scores["test_f1"].mean(),
        "f1_std": scores["test_f1"].std(),
        "aucpr_mean": scores["test_average_precision"].mean(),
        "aucpr_std": scores["test_average_precision"].std()
    }