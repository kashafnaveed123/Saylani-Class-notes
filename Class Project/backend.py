# ============================================================
# backend.py  —  THE BRAIN OF OUR PROJECT 🧠
# ============================================================
#
# Think of this file like your Google Colab notebook!
# Remember how in Colab you had cells like:
#   Cell 1: Import libraries
#   Cell 2: Load dataset
#   Cell 3: Split data
#   Cell 4: Train model
#   Cell 5: Evaluate model
#
# This file does the SAME THING — but organized into FUNCTIONS.
# The frontend (app.py) just CALLS these functions.
#
# YOU NEVER RUN THIS FILE DIRECTLY.
# It is imported by app.py like this:  import backend
# ============================================================


# ============================================================
# SECTION 1 — Import Libraries
# (Same libraries you used in Colab!)
# ============================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # Needed for Streamlit (non-interactive backend)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.tree import plot_tree

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# SECTION 2 — Load Dataset
# ============================================================
# In Colab you might have written:
#   from sklearn.datasets import load_iris
#   data = load_iris()
#   df = pd.DataFrame(data.data, columns=data.feature_names)
#
# Here we wrap that same logic inside a FUNCTION so
# app.py can call it with one line: backend.load_dataset("Iris")
# ============================================================

def load_dataset(name: str):
    """
    Load one of three built-in datasets.

    Parameters:
        name (str): One of "Iris", "Wine", or "Breast Cancer"

    Returns:
        df            — pandas DataFrame with all columns
        feature_names — list of input column names
        target_names  — list of class labels (e.g. ["setosa", "versicolor"])
        description   — a short human-readable description
    """

    # --- Pick the dataset based on the name ---
    if "Iris" in name:
        raw = load_iris()
        description = (
            "🌸 **Iris Dataset** — Predict the flower species "
            "(Setosa, Versicolor, Virginica) from petal & sepal measurements. "
            "150 samples · 4 features · 3 classes."
        )

    elif "Wine" in name:
        raw = load_wine()
        description = (
            "🍷 **Wine Dataset** — Classify wines into 3 types "
            "using 13 chemical properties like alcohol and acidity. "
            "178 samples · 13 features · 3 classes."
        )

    else:
        raw = load_breast_cancer()
        description = (
            "🏥 **Breast Cancer Dataset** — Predict if a tumor is "
            "malignant or benign from 30 cell-measurement features. "
            "569 samples · 30 features · 2 classes."
        )

    # --- Build a tidy DataFrame (same as Colab!) ---
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["Target"]      = raw.target
    df["Target_Name"] = [raw.target_names[i] for i in raw.target]

    return df, list(raw.feature_names), list(raw.target_names), description


# ============================================================
# SECTION 3 — Split Data into Train & Test
# ============================================================
# In Colab you wrote:
#   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
#
# Same thing here — just inside a function.
# ============================================================

def split_data(df, feature_names, test_size_pct: int, random_state: int):
    """
    Split the DataFrame into training and test sets.

    Parameters:
        df            — the full DataFrame (from load_dataset)
        feature_names — list of input column names
        test_size_pct — integer like 20  (means 20%)
        random_state  — integer seed for reproducibility

    Returns:
        X_train, X_test, y_train, y_test  (same as Colab output!)
    """

    X = df[feature_names]       # Input columns  (features)
    y = df["Target"]            # Output column  (what we predict)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size   = test_size_pct / 100,   # Convert 20 → 0.20
        random_state= random_state,
        stratify    = y,     # Keep same class % in both splits
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# SECTION 4 — Train the Random Forest Model
# ============================================================
# In Colab you wrote:
#   model = RandomForestClassifier(n_estimators=100, max_depth=5)
#   model.fit(X_train, y_train)
#
# Exact same thing here — parameters come from the sliders in app.py
# ============================================================

def train_model(X_train, y_train,
                n_estimators: int,
                max_depth: int,
                min_samples_split: int,
                random_state: int):
    """
    Create and train a Random Forest Classifier.

    Parameters:
        X_train, y_train    — training data
        n_estimators        — number of trees to build
        max_depth           — how deep each tree can grow
        min_samples_split   — min samples needed to split a node
        random_state        — seed for reproducibility

    Returns:
        model  — a trained RandomForestClassifier
    """

    model = RandomForestClassifier(
        n_estimators      = n_estimators,
        max_depth         = max_depth,
        min_samples_split = min_samples_split,
        random_state      = random_state,
    )

    model.fit(X_train, y_train)   # ← This is where LEARNING happens!

    return model


# ============================================================
# SECTION 5 — Evaluate the Model
# ============================================================
# In Colab you wrote:
#   y_pred = model.predict(X_test)
#   print(accuracy_score(y_test, y_pred))
#   print(classification_report(y_test, y_pred))
#
# Same thing — returned as a dictionary so app.py can display it.
# ============================================================

def evaluate_model(model, X_train, X_test, y_train, y_test, target_names):
    """
    Evaluate a trained model and return all metrics.

    Parameters:
        model              — trained RandomForestClassifier
        X_train, X_test    — feature splits
        y_train, y_test    — label splits
        target_names       — list of class label strings

    Returns:
        results (dict) with keys:
            "y_pred"          — array of predicted labels
            "test_accuracy"   — float (e.g. 97.3)
            "train_accuracy"  — float
            "overfit_gap"     — difference between train & test accuracy
            "conf_matrix"     — confusion matrix array
            "report_df"       — classification report as DataFrame
            "sample_df"       — first 15 predictions vs actuals
    """

    # --- Make predictions ---
    y_pred       = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    # --- Accuracy scores (same as Colab accuracy_score call) ---
    test_acc  = accuracy_score(y_test,  y_pred)       * 100
    train_acc = accuracy_score(y_train, y_pred_train) * 100
    gap       = train_acc - test_acc

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)

    # --- Classification Report as a DataFrame ---
    report_dict = classification_report(
        y_test, y_pred,
        target_names = target_names,
        output_dict  = True,
    )
    report_df = pd.DataFrame(report_dict).transpose().round(3)

    # --- Sample predictions table (first 15 rows) ---
    sample_df = pd.DataFrame({
        "Actual"    : [target_names[i] for i in list(y_test)[:15]],
        "Predicted" : [target_names[i] for i in list(y_pred)[:15]],
        "Correct?"  : [
            "✅ Yes" if a == p else "❌ No"
            for a, p in zip(list(y_test)[:15], list(y_pred)[:15])
        ],
    })

    return {
        "y_pred"         : y_pred,
        "test_accuracy"  : round(test_acc,  2),
        "train_accuracy" : round(train_acc, 2),
        "overfit_gap"    : round(gap,       2),
        "conf_matrix"    : cm,
        "report_df"      : report_df,
        "sample_df"      : sample_df,
    }


# ============================================================
# SECTION 6 — Chart: Class Distribution
# ============================================================

def plot_class_distribution(df, target_names):
    """
    Bar chart showing how many samples belong to each class.
    Returns a matplotlib Figure object (app.py displays it).
    """
    counts = df["Target_Name"].value_counts()
    colors = ["#2ecc71", "#27ae60", "#1a5c2a", "#a8e6cf"][:len(target_names)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors,
                  edgecolor="white", linewidth=1.5)

    ax.set_title("Samples per Class", fontsize=14, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_facecolor("#f8fff8")
    fig.patch.set_facecolor("#f0f7f0")

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            str(int(bar.get_height())),
            ha="center", va="bottom", fontweight="bold"
        )

    plt.tight_layout()
    return fig


# ============================================================
# SECTION 7 — Chart: Confusion Matrix
# ============================================================

def plot_confusion_matrix(cm, target_names):
    """
    Heatmap of the confusion matrix.
    Returns a matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot        = True,
        fmt          = "d",
        cmap         = "Greens",
        xticklabels  = target_names,
        yticklabels  = target_names,
        ax           = ax,
        linewidths   = 1,
        linecolor    = "white",
    )
    ax.set_title("Confusion Matrix\n(Rows = Actual, Columns = Predicted)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.patch.set_facecolor("#f0f7f0")
    plt.tight_layout()
    return fig


# ============================================================
# SECTION 8 — Chart: Feature Importance
# ============================================================

def plot_feature_importance(model, feature_names):
    """
    Horizontal bar chart of feature importances.
    Returns a matplotlib Figure object AND the top feature name.
    """
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]          # Sorted high → low
    feat_sorted = [feature_names[i] for i in indices]
    imp_sorted  = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        feat_sorted[::-1],
        imp_sorted[::-1],
        color     = "#2ecc71",
        edgecolor = "white",
        linewidth = 0.8,
    )
    ax.set_title("Feature Importance — Which inputs matter most?",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_facecolor("#f8fff8")
    fig.patch.set_facecolor("#f0f7f0")

    for i, (val, name) in enumerate(zip(imp_sorted[::-1], feat_sorted[::-1])):
        ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    return fig, feat_sorted[0], round(float(imp_sorted[0]), 4)


# ============================================================
# SECTION 9 — Chart: One Decision Tree
# ============================================================

def plot_single_tree(model, feature_names, target_names):
    """
    Visualise the first tree inside the forest (depth capped at 3).
    Returns a matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        model.estimators_[0],           # Tree number 1
        feature_names = feature_names,
        class_names   = target_names,
        filled        = True,
        rounded       = True,
        max_depth     = 3,              # Cap so it stays readable
        ax            = ax,
        fontsize      = 9,
    )
    ax.set_title("Decision Tree #1  (depth capped at 3 for readability)",
                 fontsize=13, fontweight="bold")
    fig.patch.set_facecolor("#f0f7f0")
    plt.tight_layout()
    return fig


# ============================================================
# SECTION 10 — Quick self-test (runs ONLY when you do:
#              python backend.py   — useful for debugging!)
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  backend.py — Quick Self-Test")
    print("=" * 50)

    # --- Replicate a typical Colab workflow ---
    print("\n[1] Loading Iris dataset...")
    df, features, classes, desc = load_dataset("Iris")
    print(f"    Shape: {df.shape}  |  Classes: {classes}")

    print("\n[2] Splitting data (80% train / 20% test)...")
    X_tr, X_te, y_tr, y_te = split_data(df, features, 20, 42)
    print(f"    Train: {len(X_tr)} rows  |  Test: {len(X_te)} rows")

    print("\n[3] Training Random Forest (100 trees, depth=5)...")
    model = train_model(X_tr, y_tr, 100, 5, 2, 42)
    print(f"    Trees built: {len(model.estimators_)}")

    print("\n[4] Evaluating...")
    results = evaluate_model(model, X_tr, X_te, y_tr, y_te, classes)
    print(f"    Test  Accuracy : {results['test_accuracy']}%")
    print(f"    Train Accuracy : {results['train_accuracy']}%")
    print(f"    Overfit Gap    : {results['overfit_gap']}%")

    print("\n✅ All backend functions work correctly!\n")
