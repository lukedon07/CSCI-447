"""
optimizers.py
CSCI 447 - Machine Learning, Project 4

Implements three population-based optimization algorithms for training
the weights of a fixed-architecture FeedforwardNN:
  1. Genetic Algorithm (GA) with real-valued chromosomes
  2. Differential Evolution (DE/rand/1/bin)
  3. Particle Swarm Optimization (PSO)
"""

import numpy as np
from neural_network import FeedforwardNN


def _evaluate_vector(nn: FeedforwardNN, weight_vec: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Set network weights and return training loss (lower is better)."""
    nn.set_weights(weight_vec)
    return nn.compute_loss(X, y)


class GeneticAlgorithmTrainer:
    """Real-valued Genetic Algorithm with tournament selection, blend/uniform crossover, and Gaussian mutation."""

    def __init__(
        self,
        pop_size: int = 50,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        mutation_std: float = 0.2,
        tournament_size: int = 3,
        elitism: int = 2,
        generations: int = 200,
        seed: int = 42,
    ):
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_std = mutation_std
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.generations = generations
        self.rng = np.random.default_rng(seed)

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.choice(len(pop), size=self.tournament_size, replace=False)
        best = idx[np.argmin(fitness[idx])]
        return pop[best].copy()

    def train(self, nn: FeedforwardNN, X_train: np.ndarray, y_train: np.ndarray) -> list:
        dim = nn.num_params
        pop = self.rng.uniform(-1.0, 1.0, size=(self.pop_size, dim))
        fitness = np.array([_evaluate_vector(nn, ind, X_train, y_train) for ind in pop])
        loss_history = [float(np.min(fitness))]

        for _ in range(self.generations):
            # Elitism: preserve best individuals
            elite_idx = np.argsort(fitness)[: self.elitism]
            new_pop = [pop[i].copy() for i in elite_idx]

            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)

                # Uniform real-valued crossover
                if self.rng.random() < self.crossover_rate:
                    mask = self.rng.random(dim) < 0.5
                    c1 = np.where(mask, p1, p2)
                    c2 = np.where(mask, p2, p1)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                # Gaussian mutation
                for child in (c1, c2):
                    mut_mask = self.rng.random(dim) < self.mutation_rate
                    child[mut_mask] += self.rng.normal(0.0, self.mutation_std, size=np.sum(mut_mask))
                    if len(new_pop) < self.pop_size:
                        new_pop.append(child)

            pop = np.array(new_pop)
            fitness = np.array([_evaluate_vector(nn, ind, X_train, y_train) for ind in pop])
            loss_history.append(float(np.min(fitness)))

        best_idx = int(np.argmin(fitness))
        nn.set_weights(pop[best_idx])
        return loss_history


class DifferentialEvolutionTrainer:
    """Differential Evolution (DE/rand/1/bin) for neural network weight optimization."""

    def __init__(
        self,
        pop_size: int = 50,
        scaling_factor: float = 0.7,
        crossover_prob: float = 0.8,
        generations: int = 200,
        seed: int = 42,
    ):
        self.pop_size = pop_size
        self.F = scaling_factor
        self.CR = crossover_prob
        self.generations = generations
        self.rng = np.random.default_rng(seed)

    def train(self, nn: FeedforwardNN, X_train: np.ndarray, y_train: np.ndarray) -> list:
        dim = nn.num_params
        pop = self.rng.uniform(-1.0, 1.0, size=(self.pop_size, dim))
        fitness = np.array([_evaluate_vector(nn, ind, X_train, y_train) for ind in pop])
        loss_history = [float(np.min(fitness))]

        for _ in range(self.generations):
            for i in range(self.pop_size):
                # Select three distinct individuals different from i
                candidates = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2, r3 = self.rng.choice(candidates, size=3, replace=False)

                # Mutation: DE/rand/1
                mutant = pop[r1] + self.F * (pop[r2] - pop[r3])

                # Binomial crossover
                j_rand = self.rng.integers(0, dim)
                cross_mask = self.rng.random(dim) < self.CR
                cross_mask[j_rand] = True
                trial = np.where(cross_mask, mutant, pop[i])

                # Greedy selection
                trial_fit = _evaluate_vector(nn, trial, X_train, y_train)
                if trial_fit <= fitness[i]:
                    pop[i] = trial
                    fitness[i] = trial_fit

            loss_history.append(float(np.min(fitness)))

        best_idx = int(np.argmin(fitness))
        nn.set_weights(pop[best_idx])
        return loss_history


class ParticleSwarmTrainer:
    """Particle Swarm Optimization (PSO) with inertia weight and velocity clamping."""

    def __init__(
        self,
        pop_size: int = 50,
        inertia: float = 0.7,
        cognitive: float = 1.5,
        social: float = 1.5,
        v_max: float = 1.0,
        iterations: int = 200,
        seed: int = 42,
    ):
        self.pop_size = pop_size
        self.w = inertia
        self.c1 = cognitive
        self.c2 = social
        self.v_max = v_max
        self.iterations = iterations
        self.rng = np.random.default_rng(seed)

    def train(self, nn: FeedforwardNN, X_train: np.ndarray, y_train: np.ndarray) -> list:
        dim = nn.num_params
        pos = self.rng.uniform(-1.0, 1.0, size=(self.pop_size, dim))
        vel = self.rng.uniform(-0.2, 0.2, size=(self.pop_size, dim))

        pbest_pos = pos.copy()
        pbest_fit = np.array([_evaluate_vector(nn, p, X_train, y_train) for p in pos])

        gbest_idx = int(np.argmin(pbest_fit))
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = float(pbest_fit[gbest_idx])
        loss_history = [gbest_fit]

        for _ in range(self.iterations):
            r1 = self.rng.random((self.pop_size, dim))
            r2 = self.rng.random((self.pop_size, dim))

            vel = (
                self.w * vel
                + self.c1 * r1 * (pbest_pos - pos)
                + self.c2 * r2 * (gbest_pos - pos)
            )
            vel = np.clip(vel, -self.v_max, self.v_max)
            pos = pos + vel

            for i in range(self.pop_size):
                fit = _evaluate_vector(nn, pos[i], X_train, y_train)
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = pos[i].copy()
                    if fit < gbest_fit:
                        gbest_fit = fit
                        gbest_pos = pos[i].copy()

            loss_history.append(gbest_fit)

        nn.set_weights(gbest_pos)
        return loss_history