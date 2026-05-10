import os
import matplotlib
matplotlib.use("Agg")  # add this before "import matplotlib.pyplot as plt"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def load_data():
    matrix = pd.read_csv(os.path.join(RESULTS_DIR, "gene_sample_matrix.csv"), index_col=0)
    X = matrix.T
    labels = pd.read_csv(os.path.join(RESULTS_DIR, "metabolic_labels.csv"), index_col="sample_id")
    common = X.index.intersection(labels.index)
    X = X.loc[common]
    y = labels.loc[common, "label"]
    print(f"Samples: {len(common)}  |  Features: {X.shape[1]}")
    print(f"Label distribution:\n{y.value_counts()}\n")
    return X, y


def preprocess(X_train, X_test):
    X_train_log = np.log1p(X_train.values)
    X_test_log = np.log1p(X_test.values)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_log)
    X_test_scaled = scaler.transform(X_test_log)
    return X_train_scaled, X_test_scaled


def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"After SMOTE — Train samples: {len(y_res)}")
    print(pd.Series(y_res).value_counts(), "\n")
    return X_res, y_res


def tune_random_forest(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 5]
    }
    gs = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        param_grid, cv=5, scoring="f1_weighted", n_jobs=-1, verbose=1
    )
    gs.fit(X_train, y_train)
    print(f"Best RF params: {gs.best_params_}\n")
    return gs.best_estimator_


def build_ensemble(best_rf):
    clf2 = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42)
    clf3 = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
    ensemble = VotingClassifier(
        estimators=[("rf", best_rf), ("gb", clf2), ("svm", clf3)],
        voting="soft"
    )
    return ensemble


def evaluate(clf, X_test, y_test, label="Model"):
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    print(f"--- {label} ---")
    print(f"Accuracy:        {acc:.3f}")
    print(f"F1 (weighted):   {f1:.3f}")
    print(classification_report(y_test, y_pred))

    metrics_path = os.path.join(RESULTS_DIR, f"model_metrics_{label.replace(' ', '_')}.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Accuracy:        {acc:.3f}\n")
        f.write(f"F1 (weighted):   {f1:.3f}\n\n")
        f.write(classification_report(y_test, y_pred))
    print(f"Saved: {metrics_path}\n")
    return y_pred


def plot_confusion_matrix(y_test, y_pred, label="Model"):
    class_labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels)
    ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {label}")
    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, f"confusion_matrix_{label.replace(' ', '_')}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_scaled, X_test_scaled = preprocess(X_train, X_test)

    # --- Baseline (original model) ---
    baseline_rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    baseline_rf.fit(X_train_scaled, y_train)
    y_pred_baseline = evaluate(baseline_rf, X_test_scaled, y_test, label="Baseline RF")
    plot_confusion_matrix(y_test, y_pred_baseline, label="Baseline RF")

    # --- New pipeline ---
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train)

    best_rf = tune_random_forest(X_train_res, y_train_res)
    y_pred_rf = evaluate(best_rf, X_test_scaled, y_test, label="Tuned RF")
    plot_confusion_matrix(y_test, y_pred_rf, label="Tuned RF")

    ensemble = build_ensemble(best_rf)
    ensemble.fit(X_train_res, y_train_res)
    y_pred_ens = evaluate(ensemble, X_test_scaled, y_test, label="Ensemble")
    plot_confusion_matrix(y_test, y_pred_ens, label="Ensemble")


if __name__ == "__main__":
    main()
