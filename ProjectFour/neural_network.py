"""
neural_network.py
CSCI 447 - Machine Learning, Project 4

Implements a configurable Feedforward Neural Network (FFNN) supporting both
sigmoid and tanh hidden activations (matching Project 3 best_hyperparams.json):
  - Weight vectorization (get_weights / set_weights) for population-based optimizers
  - Backpropagation training with momentum and mini-batch gradient descent
  - Cross-entropy loss (classification) and Mean Squared Error (regression)
"""

import numpy as np
from data_loader import one_hot_encode


class FeedforwardNN:
    def __init__(
        self,
        layer_sizes: list,
        task: str = "classification",
        activation: str = "sigmoid",
        seed: int = 42,
    ):
        """
        Args:
            layer_sizes: List of integers, e.g. [n_in, h1, h2, n_out]
            task: 'classification' or 'regression'
            activation: Hidden-layer activation ('sigmoid' or 'tanh')
            seed: Random seed for weight initialization
        """
        if activation not in ("sigmoid", "tanh"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.layer_sizes = layer_sizes
        self.task = task
        self.activation = activation
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        self._init_parameters()

    def _init_parameters(self):
        """Xavier/Glorot uniform initialization for hidden and output layers."""
        self.weights = []
        self.biases = []
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            W = self.rng.uniform(-limit, limit, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out), dtype=np.float64)
            self.weights.append(W)
            self.biases.append(b)

    @property
    def num_params(self) -> int:
        """Total number of trainable weights and biases."""
        return sum(W.size + b.size for W, b in zip(self.weights, self.biases))

    def get_weights(self) -> np.ndarray:
        """Flatten all weights and biases into a single 1D vector."""
        parts = []
        for W, b in zip(self.weights, self.biases):
            parts.append(W.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts)

    def set_weights(self, flat_vector: np.ndarray):
        """Unpack a 1D weight vector back into layer weight matrices and biases."""
        idx = 0
        for i in range(len(self.weights)):
            w_shape = self.weights[i].shape
            w_size = self.weights[i].size
            self.weights[i] = flat_vector[idx : idx + w_size].reshape(w_shape).copy()
            idx += w_size

            b_shape = self.biases[i].shape
            b_size = self.biases[i].size
            self.biases[i] = flat_vector[idx : idx + b_size].reshape(b_shape).copy()
            idx += b_size

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _tanh(z):
        return np.tanh(z)

    @staticmethod
    def _softmax(z):
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _activate_hidden(self, z):
        if self.activation == "tanh":
            return self._tanh(z)
        return self._sigmoid(z)

    def _hidden_derivative(self, a):
        if self.activation == "tanh":
            return 1.0 - a ** 2
        return a * (1.0 - a)

    def forward(self, X: np.ndarray):
        """Perform forward pass, returning activations and pre-activations."""
        activations = [X]
        zs = []
        A = X
        num_layers = len(self.weights)

        for i in range(num_layers):
            Z = A @ self.weights[i] + self.biases[i]
            zs.append(Z)
            if i < num_layers - 1:
                A = self._activate_hidden(Z)
            else:
                if self.task == "classification":
                    A = self._softmax(Z)
                else:
                    A = Z  # Linear output for regression
            activations.append(A)

        return activations, zs

    def compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute cross-entropy (classification) or MSE (regression)."""
        activations, _ = self.forward(X)
        y_pred = activations[-1]

        if self.task == "classification":
            n_classes = self.layer_sizes[-1]
            y_oh = one_hot_encode(y, n_classes)
            eps = 1e-12
            y_pred = np.clip(y_pred, eps, 1.0 - eps)
            return float(-np.mean(np.sum(y_oh * np.log(y_pred), axis=1)))
        else:
            return float(np.mean((y_pred - y) ** 2))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels or regression values."""
        activations, _ = self.forward(X)
        out = activations[-1]
        if self.task == "classification":
            return np.argmax(out, axis=1)
        return out

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy (classification) or MSE (regression)."""
        preds = self.predict(X)
        if self.task == "classification":
            return float(np.mean(preds == y))
        return float(np.mean((preds - y) ** 2))

    def train_backprop(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        batch_size: int = 32,
        epochs: int = 200,
    ) -> list:
        """
        Train network using mini-batch backpropagation with momentum.

        Returns:
            loss_history (list): Training loss recorded at each epoch.
        """
        n_samples = len(X_train)
        v_w = [np.zeros_like(W) for W in self.weights]
        v_b = [np.zeros_like(b) for b in self.biases]
        loss_history = []

        if self.task == "classification":
            y_target = one_hot_encode(y_train, self.layer_sizes[-1])
        else:
            y_target = y_train

        for _ in range(epochs):
            perm = self.rng.permutation(n_samples)
            X_shuf = X_train[perm]
            y_shuf = y_target[perm]

            for start in range(0, n_samples, batch_size):
                X_b = X_shuf[start : start + batch_size]
                y_b = y_shuf[start : start + batch_size]
                m = len(X_b)

                activations, _ = self.forward(X_b)

                # Output layer error signal
                delta = (activations[-1] - y_b) / m
                if self.task == "regression":
                    delta = 2.0 * delta

                grad_w = [None] * len(self.weights)
                grad_b = [None] * len(self.biases)

                for i in reversed(range(len(self.weights))):
                    grad_w[i] = activations[i].T @ delta
                    grad_b[i] = np.sum(delta, axis=0, keepdims=True)

                    if i > 0:
                        delta = (delta @ self.weights[i].T) * self._hidden_derivative(activations[i])

                # Update weights with momentum
                for i in range(len(self.weights)):
                    v_w[i] = momentum * v_w[i] - learning_rate * grad_w[i]
                    v_b[i] = momentum * v_b[i] - learning_rate * grad_b[i]
                    self.weights[i] += v_w[i]
                    self.biases[i] += v_b[i]

            loss_history.append(self.compute_loss(X_train, y_train))

        return loss_history