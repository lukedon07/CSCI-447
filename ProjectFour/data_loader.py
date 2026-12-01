"""
data_loader.py
CSCI 447 - Machine Learning, Project 4

Handles downloading, loading, preprocessing, and 5x2 cross-validation splitting
for the six UCI Machine Learning Repository datasets:
  Classification:
    1. Breast Cancer Wisconsin (Original)
    2. Car Evaluation
    3. Congressional Voting Records
  Regression:
    4. Abalone
    5. Computer Hardware
    6. Forest Fires
"""

import os
import urllib.request
import numpy as np
import pandas as pd

DATA_DIR = "\\CSCI-447\\datasets"

DATASET_URLS = {
    "breast_cancer": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data",
    "car": "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data",
    "vote": "https://archive.ics.uci.edu/ml/machine-learning-databases/voting-records/house-votes-84.data",
    "abalone": "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
    "hardware": "https://archive.ics.uci.edu/ml/machine-learning-databases/cpu-performance/machine.data",
    "forest_fires": "https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv",
}


def ensure_dataset(name: str) -> str:
    """Download dataset if not already present locally."""
    os.makedirs(DATA_DIR, exist_ok=True)
    ext = ".csv" if name == "forest_fires" else ".data"
    filepath = os.path.join(DATA_DIR, f"{name}{ext}")
    if not os.path.exists(filepath):
        print(f"Downloading {name} dataset...")
        urllib.request.urlretrieve(DATASET_URLS[name], filepath)
    return filepath


def standardize_features(X_train: np.ndarray, X_test: np.ndarray):
    """Z-score standardization fitted strictly on training data."""
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def one_hot_encode(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class labels to one-hot matrix."""
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def load_dataset(name: str):
    """
    Load and preprocess a dataset so there are no missing attribute values.

    Returns:
        X (np.ndarray): Feature matrix of shape (n_samples, n_features)
        y (np.ndarray): Target vector (int class indices for classification,
                        float values for regression)
        task (str): 'classification' or 'regression'
        n_outputs (int): Number of output nodes (num_classes or 1)
    """
    path = ensure_dataset(name)

    if name == "breast_cancer":
        cols = [
            "id", "clump_thickness", "cell_size", "cell_shape", "adhesion",
            "epithelial_size", "bare_nuclei", "bland_chromatin",
            "normal_nucleoli", "mitoses", "class"
        ]
        df = pd.read_csv(path, names=cols, na_values="?")
        df = df.drop(columns=["id"]).dropna()
        X = df.drop(columns=["class"]).astype(float).values
        # Map 2 -> 0 (benign), 4 -> 1 (malignant)
        y = (df["class"].values == 4).astype(int)
        return X, y, "classification", 2

    elif name == "car":
        cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
        df = pd.read_csv(path, names=cols).dropna()
        X_df = pd.get_dummies(df.drop(columns=["class"]), drop_first=False)
        X = X_df.astype(float).values
        class_map = {"unacc": 0, "acc": 1, "good": 2, "vgood": 3}
        y = df["class"].map(class_map).values.astype(int)
        return X, y, "classification", 4

    elif name == "vote":
        cols = ["party"] + [f"v{i}" for i in range(1, 17)]
        df = pd.read_csv(path, names=cols, na_values="?")
        # Impute missing votes with mode or drop; here we drop incomplete rows
        # per project requirement ("ensure you are working with complete examples")
        df = df.dropna()
        X = df.drop(columns=["party"]).replace({"y": 1.0, "n": 0.0}).astype(float).values
        y = (df["party"].values == "democrat").astype(int)
        return X, y, "classification", 2

    elif name == "abalone":
        cols = [
            "sex", "length", "diameter", "height", "whole_weight",
            "shucked_weight", "viscera_weight", "shell_weight", "rings"
        ]
        df = pd.read_csv(path, names=cols).dropna()
        X_df = pd.get_dummies(df.drop(columns=["rings"]), columns=["sex"])
        X = X_df.astype(float).values
        y = df["rings"].astype(float).values.reshape(-1, 1)
        return X, y, "regression", 1

    elif name == "hardware":
        cols = [
            "vendor", "model", "myct", "mmin", "mmax",
            "cach", "chmin", "chmax", "prp", "erp"
        ]
        df = pd.read_csv(path, names=cols).dropna()
        # Predict Published Relative Performance (prp) using numeric hardware specs
        feature_cols = ["myct", "mmin", "mmax", "cach", "chmin", "chmax"]
        X = df[feature_cols].astype(float).values
        y = df["prp"].astype(float).values.reshape(-1, 1)
        return X, y, "regression", 1

    elif name == "forest_fires":
        df = pd.read_csv(path).dropna()
        X_df = pd.get_dummies(df.drop(columns=["area"]), columns=["month", "day"])
        X = X_df.astype(float).values
        # Log-transform burned area as standard for Forest Fires: ln(area + 1)
        y = np.log1p(df["area"].astype(float).values).reshape(-1, 1)
        return X, y, "regression", 1

    else:
        raise ValueError(f"Unknown dataset: {name}")


def generate_5x2_cv_splits(X: np.ndarray, y: np.ndarray, task: str, seed: int = 42):
    """
    Generate 5 replications of 2-fold cross-validation splits.
    Uses stratified splitting for classification and random splitting for regression.

    Yields:
        (rep, fold, train_idx, test_idx)
    """
    rng = np.random.default_rng(seed)
    n_samples = len(X)

    for rep in range(5):
        if task == "classification":
            fold_a, fold_b = [], []
            for cls in np.unique(y):
                cls_idx = np.where(y == cls)[0]
                rng.shuffle(cls_idx)
                mid = len(cls_idx) // 2
                fold_a.extend(cls_idx[:mid])
                fold_b.extend(cls_idx[mid:])
            fold_a = np.array(fold_a)
            fold_b = np.array(fold_b)
        else:
            indices = np.arange(n_samples)
            rng.shuffle(indices)
            mid = n_samples // 2
            fold_a = indices[:mid]
            fold_b = indices[mid:]

        yield rep, 0, fold_a, fold_b
        yield rep, 1, fold_b, fold_a