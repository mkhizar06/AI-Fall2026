"""Water Potability: binary classification with batch gradient descent."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
LR = 0.001
EPOCHS = 1000
FEATURE_COUNTS = (3, 5, 7)
TARGET = "Potability"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]
FIRST_FEATURES = ["Chloramines", "Organic_carbon", "Turbidity"]


def load_data(path):
    df = pd.read_csv(path)
    df.columns = ["ph" if c.lower() == "ph" else c for c in df.columns]
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def choose_features(df):
    missing = df[FEATURES].isna().sum()
    remaining = [f for f in FEATURES if f not in FIRST_FEATURES]
    complete = [f for f in remaining if missing[f] == 0]
    incomplete = sorted(
        [f for f in remaining if missing[f] > 0],
        key=lambda f: (missing[f], FEATURES.index(f))
    )
    return FIRST_FEATURES + complete + incomplete


def split_data(y):
    rng = np.random.default_rng(SEED)
    test = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        test[idx[:round(len(idx) * 0.2)]] = True
    return np.where(~test)[0], np.where(test)[0]


def prepare_data(X, train_idx, test_idx):
    train, test = X[train_idx].copy(), X[test_idx].copy()
    medians = np.nanmedian(train, axis=0)
    for j in range(train.shape[1]):
        train[np.isnan(train[:, j]), j] = medians[j]
        test[np.isnan(test[:, j]), j] = medians[j]

    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1
    return (train - mean) / std, (test - mean) / std


def initial_weights(k):
    w = np.round(np.random.default_rng(SEED).normal(0, 0.5, k), 2)
    b = float(np.round(np.random.default_rng(SEED + 1).normal(0, 0.5), 2))
    return w, b


def loss_values(z, y, method):
    signed_y = 2 * y - 1
    margin = signed_y * z
    if method == "zero_one":
        return ((z >= 0).astype(int) != y).astype(float).mean()
    if method == "hinge":
        return np.maximum(0, 1 - margin).mean()
    return np.logaddexp(0, -margin).mean()


def gradient(z, y, method):
    signed_y = 2 * y - 1
    margin = signed_y * z
    if method == "hinge":
        return -signed_y * (margin < 1)
    if method == "logistic":
        return -signed_y * np.exp(-np.logaddexp(0, margin))
    # Zero-one loss has no useful ordinary gradient; use perceptron-loss surrogate.
    return -signed_y * (margin <= 0)


def train(X, y, method, w, b):
    history = []
    for epoch in range(EPOCHS + 1):
        z = X @ w + b
        history.append(loss_values(z, y, method))
        if epoch == EPOCHS:
            break
        grad = gradient(z, y, method)
        w -= LR * (X.T @ grad) / len(y)
        b -= LR * grad.mean()
    return w, b, np.array(history)


def evaluate(X, y, w, b):
    pred = (X @ w + b >= 0).astype(int)
    accuracy = np.mean(pred == y)
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return accuracy, precision, recall, f1


def main():
    parser = argparse.ArgumentParser(description="Train water-potability classifiers.")
    parser.add_argument("--csv", default="water_potability.csv", help="Path to the dataset CSV")
    parser.add_argument("--out", default="results", help="Folder for tables and plots")
    args = parser.parse_args()

    df = load_data(args.csv)
    feature_order = choose_features(df)
    X = df[feature_order].to_numpy(float)
    y = df[TARGET].to_numpy(int)
    train_idx, test_idx = split_data(y)
    X_train, X_test = prepare_data(X, train_idx, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    methods = {
        "zero_one": "0-1 loss (perceptron surrogate)",
        "hinge": "Hinge loss",
        "logistic": "Logistic loss"
    }

    for k in FEATURE_COUNTS:
        start_w, start_b = initial_weights(k)
        for method, label in methods.items():
            w, b, history = train(
                X_train[:, :k], y_train, method, start_w.copy(), start_b
            )
            accuracy, precision, recall, f1 = evaluate(
                X_test[:, :k], y_test, w, b
            )
            results.append({
                "Features": k,
                "Loss": label,
                "Initial loss": history[0],
                "Final loss": history[-1],
                "Test accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1
            })

            plt.plot(history, label=f"{k} features")
            plt.xlabel("Epoch")
            plt.ylabel("Training loss")
            plt.title(f"{label} (learning rate = {LR})")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(out / f"loss_{method}_{k}_features.png", dpi=150)
            plt.close()

    pd.DataFrame(results).to_csv(out / "results.csv", index=False)
    print(f"Dataset: {len(df)} rows")
    print(f"Features used: {feature_order[:7]}")
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print(f"\nResults and plots saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
