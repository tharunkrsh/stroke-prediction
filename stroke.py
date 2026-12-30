"""Predict stroke from patient records, comparing three models.

    python stroke.py data/<file you downloaded>.csv
"""
import argparse
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL = ["gender", "hypertension", "heart_disease", "ever_married",
               "work_type", "Residence_type", "smoking_status"]


def make_models():
    """Every step sits inside a pipeline, so scaling and oversampling only ever see training data."""
    def prep():
        return ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
        ])
    return {
        "Logistic regression": Pipeline([
            ("prep", prep()),
            ("oversample", RandomOverSampler(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
        "Random forest": Pipeline([
            ("prep", prep()),
            ("model", RandomForestClassifier(class_weight="balanced", random_state=SEED))]),
        "Decision tree": Pipeline([
            ("prep", prep()),
            ("model", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))]),
    }


def wilson(hits, n, z=1.96):
    """95% confidence interval for a proportion."""
    p, d = hits / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def smoking_check(df):
    """'Unknown' smokers look low-risk only because many of them are children."""
    unknown = df[df["smoking_status"] == "Unknown"]
    child = unknown["work_type"] == "children"
    print("\nStroke rate where smoking status is 'Unknown'")
    print(f"  all {unknown['stroke'].mean():.1%} | children {unknown[child]['stroke'].mean():.1%}"
          f" | adults {unknown[~child]['stroke'].mean():.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    df = pd.read_csv(ap.parse_args().csv)
    X, y = df[NUMERIC + CATEGORICAL], df["stroke"]
    print(f"{len(df):,} patients, {y.sum()} strokes ({y.mean():.1%})")
    smoking_check(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\nHeld-out test: {len(y_test)} patients, {y_test.sum()} strokes")
    print(f"  Always saying 'no stroke': accuracy {1 - y_test.mean():.1%}, catches 0 strokes")
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in make_models().items():
        cv = cross_validate(model, X_train, y_train, cv=folds, scoring=["recall", "roc_auc"])
        model.fit(X_train, y_train)
        pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        (tn, fp), (fn, tp) = confusion_matrix(y_test, pred)
        low, high = wilson(tp, tp + fn)
        results[name] = recall_score(y_test, pred)
        print(f"\n{name}\n  caught {tp} of {tp + fn} strokes, recall {results[name]:.1%} (95% CI {low:.0%} to {high:.0%})"
              f"\n  flagged {tp + fp}, precision {precision_score(y_test, pred):.1%}, accuracy {(tp + tn) / len(y_test):.1%}"
              f"\n  ROC AUC {roc_auc_score(y_test, prob):.3f}"
              f"\n  5-fold on training data: recall {cv['test_recall'].mean():.1%} ± {cv['test_recall'].std():.1%},"
              f" ROC AUC {cv['test_roc_auc'].mean():.3f} ± {cv['test_roc_auc'].std():.3f}")

    names = list(results)[::-1]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bars = ax.barh(names, [results[n] * 100 for n in names],
                   color=["#1f5fbf" if n == "Logistic regression" else "#b8bfc9" for n in names])
    ax.bar_label(bars, fmt="%.0f%%", padding=4)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title("Share of strokes caught in the test set", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig("images/recall.png", dpi=160)


if __name__ == "__main__":
    main()
