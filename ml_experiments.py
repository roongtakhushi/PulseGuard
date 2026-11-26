"""
Leakage-Free Heart Disease ML Experiments:
- Experiment A: Original Dataset (heart.csv, 303 real records)
- Experiment B: In-Fold SMOTENC Synthetic Augmentation (applied strictly inside each training fold)

Evaluation:
- Outer Stratified 5-Fold Cross-Validation (same folds & random_state=42 for both experiments)
- Inner Stratified 3-Fold RandomizedSearchCV inside each outer training fold (zero validation leakage)
- Target Mapping: 0 = No heart disease, 1 = Heart disease
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

SEED = 42
CAT_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_original_data(path: str = "heart.csv"):
    """Load heart.csv and apply consistent target mapping: 0 = No disease, 1 = Heart disease."""
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    # In this UCI/Kaggle heart.csv, raw target 0 = Heart Disease, raw target 1 = Healthy
    y = (df["target"] == 0).astype(int)
    return df, X, y


def get_model_specs():
    """Return the 5 candidate models, whether they need scaling, and their tuning search spaces."""
    return {
        "Logistic Regression": {
            "short": "LR",
            "scale": True,
            "estimator": LogisticRegression(max_iter=2000, random_state=SEED),
            "params": {
                "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "clf__solver": ["lbfgs", "liblinear"],
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 14,
        },
        "Random Forest": {
            "short": "RF",
            "scale": False,
            "estimator": RandomForestClassifier(random_state=SEED),
            "params": {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [3, 4, 5, 6, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2", 0.5],
            },
            "n_iter": 16,
        },
        "Gaussian Naive Bayes": {
            "short": "NB",
            "scale": False,
            "estimator": GaussianNB(),
            "params": {
                "clf__var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
            },
            "n_iter": 6,
        },
        "K-Nearest Neighbors": {
            "short": "KNN",
            "scale": True,
            "estimator": KNeighborsClassifier(),
            "params": {
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                "clf__metric": ["euclidean", "manhattan", "minkowski"],
                "clf__weights": ["uniform", "distance"],
            },
            "n_iter": 14,
        },
        "Decision Tree": {
            "short": "DT",
            "scale": False,
            "estimator": DecisionTreeClassifier(random_state=SEED),
            "params": {
                "clf__max_depth": [2, 3, 4, 5, 6, None],
                "clf__min_samples_leaf": [1, 2, 4, 6, 8],
                "clf__criterion": ["gini", "entropy"],
            },
            "n_iter": 14,
        },
    }


def build_pipeline(spec, use_smote: bool, cat_indices: list):
    steps = []
    if use_smote:
        # Expand each training fold to a balanced ~2x size (260 per class) strictly inside the fold
        steps.append((
            "smote",
            SMOTENC(
                categorical_features=cat_indices,
                sampling_strategy={0: 260, 1: 260},
                random_state=SEED,
            ),
        ))
    if spec["scale"]:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", spec["estimator"]))
    return ImbPipeline(steps) if use_smote else SkPipeline(steps)


def run_experiment(X: pd.DataFrame, y: pd.Series, use_smote: bool, outer_cv, inner_cv):
    specs = get_model_specs()
    cat_indices = [X.columns.get_loc(c) for c in CAT_FEATURES]
    results = {}

    for name, spec in specs.items():
        fold_acc, fold_prec, fold_rec, fold_f1, fold_auc = [], [], [], [], []
        oof_preds = np.zeros(len(y), dtype=int)
        oof_probs = np.zeros(len(y), dtype=float)

        for train_idx, val_idx in outer_cv.split(X, y):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

            pipe = build_pipeline(spec, use_smote=use_smote, cat_indices=cat_indices)
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=spec["params"],
                n_iter=spec["n_iter"],
                scoring="roc_auc",
                cv=inner_cv,
                random_state=SEED,
                n_jobs=-1,
            )
            search.fit(X_tr, y_tr)
            best_fold_model = search.best_estimator_

            preds = best_fold_model.predict(X_va)
            probs = best_fold_model.predict_proba(X_va)[:, 1]
            oof_preds[val_idx] = preds
            oof_probs[val_idx] = probs

            fold_acc.append(accuracy_score(y_va, preds))
            fold_prec.append(precision_score(y_va, preds, zero_division=0))
            fold_rec.append(recall_score(y_va, preds, zero_division=0))
            fold_f1.append(f1_score(y_va, preds, zero_division=0))
            fold_auc.append(roc_auc_score(y_va, probs))

        cm = confusion_matrix(y, oof_preds)
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # Also tune once on full (X, y) to record representative best_params and fit final deployable model
        full_pipe = build_pipeline(spec, use_smote=use_smote, cat_indices=cat_indices)
        full_search = RandomizedSearchCV(
            estimator=full_pipe,
            param_distributions=spec["params"],
            n_iter=spec["n_iter"],
            scoring="roc_auc",
            cv=outer_cv,
            random_state=SEED,
            n_jobs=-1,
        )
        full_search.fit(X, y)

        results[name] = {
            "short": spec["short"],
            "accuracy_mean": float(np.mean(fold_acc)),
            "accuracy_std": float(np.std(fold_acc)),
            "precision_mean": float(np.mean(fold_prec)),
            "precision_std": float(np.std(fold_prec)),
            "recall_mean": float(np.mean(fold_rec)),
            "recall_std": float(np.std(fold_rec)),
            "f1_mean": float(np.mean(fold_f1)),
            "f1_std": float(np.std(fold_f1)),
            "roc_auc_mean": float(np.mean(fold_auc)),
            "roc_auc_std": float(np.std(fold_auc)),
            "oof_specificity": float(specificity),
            "oof_cm": cm.tolist(),
            "best_params": {k.replace("clf__", ""): v for k, v in full_search.best_params_.items()},
            "fitted_model": full_search.best_estimator_,
        }
        print(
            f"  [{ 'AUG' if use_smote else 'ORIG' }] {name:28s} | "
            f"Acc: {results[name]['accuracy_mean']*100:.2f}% ± {results[name]['accuracy_std']*100:.2f}% | "
            f"Rec: {results[name]['recall_mean']*100:.2f}% | "
            f"F1: {results[name]['f1_mean']*100:.2f}% | "
            f"AUC: {results[name]['roc_auc_mean']:.4f}"
        )

    return results


def selection_key(m):
    """
    Select primarily by highest mean CV accuracy (bucketed to 0.1% / 3 decimals to avoid
    over-fitting noise), then break near-ties using ROC-AUC, Recall, and lower CV std.
    """
    return (
        round(m["accuracy_mean"], 3),
        m["roc_auc_mean"],
        m["recall_mean"],
        -m["accuracy_std"],
    )


def main():
    t0 = time.time()
    df, X, y = load_original_data("heart.csv")
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    print("=== EXPERIMENT A: ORIGINAL DATASET (303 REAL RECORDS) ===")
    exp_a = run_experiment(X, y, use_smote=False, outer_cv=outer_cv, inner_cv=inner_cv)

    print("\n=== EXPERIMENT B: IN-FOLD SMOTENC AUGMENTATION ===")
    exp_b = run_experiment(X, y, use_smote=True, outer_cv=outer_cv, inner_cv=inner_cv)

    best_a = max(exp_a, key=lambda k: selection_key(exp_a[k]))
    best_b = max(exp_b, key=lambda k: selection_key(exp_b[k]))

    # Compare Experiment A and Experiment B symmetrically with no hardcoded preference
    all_candidates = [
        ("Experiment A (Original Dataset)", False, m_name, m_metrics)
        for m_name, m_metrics in exp_a.items()
    ] + [
        ("Experiment B (In-Fold SMOTENC)", True, m_name, m_metrics)
        for m_name, m_metrics in exp_b.items()
    ]
    winning_exp, use_aug_winner, winning_model_name, _ = max(
        all_candidates, key=lambda item: selection_key(item[3])
    )
    winning_model = (exp_b if use_aug_winner else exp_a)[winning_model_name]["fitted_model"]

    # Save fitted models for all Experiment A & B candidates so dashboard can predict with any selected model
    joblib.dump(
        {
            "winning_experiment": winning_exp,
            "winning_model_name": winning_model_name,
            "winning_model": winning_model,
            "original_models": {k: v["fitted_model"] for k, v in exp_a.items()},
            "augmented_models": {k: v["fitted_model"] for k, v in exp_b.items()},
            "feature_names": X.columns.tolist(),
        },
        "best_model.joblib",
    )

    # Strip non-serializable fitted_model before saving JSON/CSV
    def clean_dict(d):
        return {k: {kk: vv for kk, vv in v.items() if kk != "fitted_model"} for k, v in d.items()}

    payload = {
        "dataset": "heart.csv",
        "records": int(len(df)),
        "target_mapping": {"0": "No heart disease", "1": "Heart disease"},
        "class_distribution": {"no_disease": int((y == 0).sum()), "heart_disease": int((y == 1).sum())},
        "cv_strategy": "Nested Stratified 5-Fold Outer CV + 3-Fold Inner RandomizedSearchCV (random_state=42)",
        "best_original_model": best_a,
        "best_augmented_model": best_b,
        "winning_approach": winning_exp,
        "winning_model": winning_model_name,
        "augmentation_helped": bool(use_aug_winner),
        "experiment_a_original": clean_dict(exp_a),
        "experiment_b_augmented": clean_dict(exp_b),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with open("experiment_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    rows = []
    for exp_label, exp_dict in [("Original", exp_a), ("SMOTENC Augmented", exp_b)]:
        for m_name, m in exp_dict.items():
            rows.append({
                "Experiment": exp_label,
                "Model": m_name,
                "Accuracy": round(m["accuracy_mean"], 4),
                "Accuracy_Std": round(m["accuracy_std"], 4),
                "Precision": round(m["precision_mean"], 4),
                "Recall": round(m["recall_mean"], 4),
                "F1_Score": round(m["f1_mean"], 4),
                "ROC_AUC": round(m["roc_auc_mean"], 4),
                "OOF_Specificity": round(m["oof_specificity"], 4),
            })
    pd.DataFrame(rows).to_csv("experiment_results.csv", index=False)

    print(f"\nBest Original:  {best_a} (Acc={exp_a[best_a]['accuracy_mean']*100:.2f}%, AUC={exp_a[best_a]['roc_auc_mean']:.4f})")
    print(f"Best Augmented: {best_b} (Acc={exp_b[best_b]['accuracy_mean']*100:.2f}%, AUC={exp_b[best_b]['roc_auc_mean']:.4f})")
    print(f"Winner: {winning_exp} -> {winning_model_name} (saved to best_model.joblib & experiment_results.json)")


if __name__ == "__main__":
    main()
