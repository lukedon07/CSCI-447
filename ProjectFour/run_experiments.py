"""
run_experiments.py
CSCI 447 - Machine Learning, Project 4

Runs hyperparameter tuning on a held-out validation split and executes
the full 5x2 cross-validation comparison across all 6 UCI datasets and
4 training algorithms (Backpropagation, GA, DE, PSO) using the exact
best feedforward (ff2) architectures and activations from Project 3.
"""

import json
import time
import numpy as np

from data_loader import load_dataset, standardize_features, generate_5x2_cv_splits
from neural_network import FeedforwardNN
from optimizers import (
    GeneticAlgorithmTrainer,
    DifferentialEvolutionTrainer,
    ParticleSwarmTrainer,
)

# Exact best feedforward (ff2) architectures & activations from Project 3 best_hyperparams.json
PROJECT3_ARCHITECTURES = {
    "breast_cancer": {"hidden": [5, 8], "activation": "sigmoid"},
    "car": {"hidden": [5, 16], "activation": "tanh"},
    "vote": {"hidden": [36, 4], "activation": "tanh"},
    "abalone": {"hidden": [8, 8], "activation": "tanh"},
    "hardware": {"hidden": [3, 8], "activation": "sigmoid"},
    "forest_fires": {"hidden": [15, 8], "activation": "sigmoid"},
}

# Hyperparameter tuning grids (expanded backprop LR grid to include Project 3 winners: 0.003, 0.03)
TUNING_GRIDS = {
    "backprop": [
        {"learning_rate": lr, "momentum": m, "batch_size": bs}
        for lr in [0.003, 0.005, 0.01, 0.03, 0.05]
        for m in [0.5, 0.9]
        for bs in [16, 32]
    ],
    "ga": [
        {"pop_size": ps, "crossover_rate": cr, "mutation_rate": mr}
        for ps in [30, 50]
        for cr in [0.7, 0.9]
        for mr in [0.05, 0.15]
    ],
    "de": [
        {"pop_size": ps, "scaling_factor": f, "crossover_prob": cr}
        for ps in [30, 50]
        for f in [0.5, 0.8]
        for cr in [0.7, 0.9]
    ],
    "pso": [
        {"pop_size": ps, "inertia": w, "cognitive": c1, "social": c2}
        for ps in [30, 50]
        for w in [0.5, 0.7]
        for c1, c2 in [(1.5, 1.5), (2.0, 1.0)]
    ],
}


def dietterich_5x2cv_ttest(scores_a: list, scores_b: list) -> dict:
    """Compute Dietterich's (1998) 5x2 cross-validation paired t-statistic (df=5)."""
    diffs = np.array(scores_a, dtype=float) - np.array(scores_b, dtype=float)
    variances = []
    for rep in range(5):
        p1, p2 = diffs[2 * rep], diffs[2 * rep + 1]
        p_bar = 0.5 * (p1 + p2)
        variances.append((p1 - p_bar) ** 2 + (p2 - p_bar) ** 2)
    denom = float(np.sqrt(0.2 * np.sum(variances)))
    t_stat = 0.0 if denom < 1e-12 else float(diffs[0] / denom)

    p_value = None
    try:
        from scipy import stats
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=5))
    except ImportError:
        pass

    return {"t_stat": t_stat, "p_value": p_value}


def train_and_evaluate(
    algo_name, params, layer_sizes, task, activation, X_tr, y_tr, X_te, y_te, seed=42
):
    """Instantiate a fresh FFNN, train with the selected algorithm, and evaluate."""
    nn = FeedforwardNN(
        layer_sizes=layer_sizes, task=task, activation=activation, seed=seed
    )
    start_time = time.perf_counter()

    if algo_name == "backprop":
        history = nn.train_backprop(X_tr, y_tr, epochs=200, **params)
    elif algo_name == "ga":
        trainer = GeneticAlgorithmTrainer(generations=150, seed=seed, **params)
        history = trainer.train(nn, X_tr, y_tr)
    elif algo_name == "de":
        trainer = DifferentialEvolutionTrainer(generations=150, seed=seed, **params)
        history = trainer.train(nn, X_tr, y_tr)
    elif algo_name == "pso":
        trainer = ParticleSwarmTrainer(iterations=150, seed=seed, **params)
        history = trainer.train(nn, X_tr, y_tr)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    elapsed = time.perf_counter() - start_time
    score = nn.evaluate(X_te, y_te)
    return score, elapsed, history


def tune_hyperparameters(dataset_name, algo_name, X, y, task, layer_sizes, activation):
    """Select best hyperparameters using an 80/20 tuning split."""
    rng = np.random.default_rng(100)
    idx = rng.permutation(len(X))
    split = int(0.8 * len(X))
    X_tr, X_val = standardize_features(X[idx[:split]], X[idx[split:]])
    y_tr, y_val = y[idx[:split]], y[idx[split:]]

    best_params = None
    best_score = -np.inf if task == "classification" else np.inf

    for params in TUNING_GRIDS[algo_name]:
        score, _, _ = train_and_evaluate(
            algo_name, params, layer_sizes, task, activation, X_tr, y_tr, X_val, y_val, seed=100
        )
        is_better = (score > best_score) if task == "classification" else (score < best_score)
        if is_better:
            best_score = score
            best_params = params

    print(f"  [{dataset_name} | {algo_name}] Best params: {best_params} (val={best_score:.4f})")
    return best_params


def run_all_experiments(output_path: str = "experiment_results.json"):
    """Run tuning and 5x2 cross-validation for all datasets and algorithms."""
    datasets = ["breast_cancer", "car", "vote", "abalone", "hardware", "forest_fires"]
    algorithms = ["backprop", "ga", "de", "pso"]
    all_results = {}

    for ds in datasets:
        cfg = PROJECT3_ARCHITECTURES[ds]
        X, y, task, n_out = load_dataset(ds)
        layer_sizes = [X.shape[1]] + cfg["hidden"] + [n_out]
        activation = cfg["activation"]
        n_params = FeedforwardNN(layer_sizes=layer_sizes, task=task, activation=activation).num_params

        print(f"\n=== Dataset: {ds} | arch={layer_sizes} | act={activation} | D={n_params} ===")
        all_results[ds] = {
            "task": task,
            "architecture": layer_sizes,
            "activation": activation,
            "num_params": n_params,
            "algorithms": {},
            "stat_tests": {},
        }

        for algo in algorithms:
            best_params = tune_hyperparameters(ds, algo, X, y, task, layer_sizes, activation)
            fold_scores = []
            fold_times = []
            fold_histories = []

            for rep, fold, train_idx, test_idx in generate_5x2_cv_splits(X, y, task, seed=42):
                X_tr, X_te = standardize_features(X[train_idx], X[test_idx])
                y_tr, y_te = y[train_idx], y[test_idx]
                score, elapsed, history = train_and_evaluate(
                    algo,
                    best_params,
                    layer_sizes,
                    task,
                    activation,
                    X_tr,
                    y_tr,
                    X_te,
                    y_te,
                    seed=rep * 10 + fold,
                )
                fold_scores.append(score)
                fold_times.append(elapsed)
                fold_histories.append(history)

            mean_curve = np.mean(np.array(fold_histories), axis=0)
            all_results[ds]["algorithms"][algo] = {
                "best_params": best_params,
                "mean_score": float(np.mean(fold_scores)),
                "std_score": float(np.std(fold_scores)),
                "mean_time_sec": float(np.mean(fold_times)),
                "initial_train_loss": float(mean_curve[0]),
                "final_train_loss": float(mean_curve[-1]),
                "mean_train_curve": [float(v) for v in mean_curve],
                "fold_scores": fold_scores,
            }
            print(
                f"  -> {algo:8s}: mean={np.mean(fold_scores):.4f} "
                f"(std={np.std(fold_scores):.4f}), avg_time={np.mean(fold_times):.2f}s"
            )

        # Pairwise Dietterich 5x2cv paired t-tests vs. Backpropagation
        bp_scores = all_results[ds]["algorithms"]["backprop"]["fold_scores"]
        for algo in ["ga", "de", "pso"]:
            all_results[ds]["stat_tests"][f"backprop_vs_{algo}"] = dietterich_5x2cv_ttest(
                bp_scores, all_results[ds]["algorithms"][algo]["fold_scores"]
            )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved complete 5x2 CV results to {output_path}")


if __name__ == "__main__":
    run_all_experiments()