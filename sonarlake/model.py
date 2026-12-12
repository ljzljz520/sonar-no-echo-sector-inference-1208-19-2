"""Deterministic softmax prototype classifier.

Each image is scored by the exact same :func:`score_features` function whether
it is inferred alone or as one surviving cell of a batch, so batch and
single-image results are bit-identical.  Parameters are fitted once from a
fixed-seed training set and shipped as JSON.
"""

from __future__ import annotations

import json
import math

from .features import extract

CLASSES = ("flat", "shoal", "loss")


def _softmax(distances, temperature):
    exps = [math.exp(-d / temperature) for d in distances]
    s = sum(exps)
    return [e / s for e in exps]


class SonarModel:
    def __init__(self, mu, sigma, prototypes, temperature):
        self.mu = mu
        self.sigma = sigma
        self.prototypes = prototypes
        self.temperature = temperature

    # ------------------------------------------------------------------ #
    @classmethod
    def train(cls, rows, epochs=40, lr=0.4):
        """rows: iterable of (label, feature_vector). Fits prototypes by
        repeated softmax assignments on standardized features."""
        rows = list(rows)
        dim = len(rows[0][1])
        mu = [0.0] * dim
        for _, f in rows:
            for j, v in enumerate(f):
                mu[j] += v
        mu = [v / len(rows) for v in mu]
        var = [0.0] * dim
        for _, f in rows:
            for j, v in enumerate(f):
                d = v - mu[j]
                var[j] += d * d
        sigma = [math.sqrt(v / len(rows)) or 1.0 for v in var]

        std_rows = []
        for label, f in rows:
            std_rows.append((label, [(v - mu[j]) / sigma[j] for j, v in enumerate(f)]))
        # initialize prototypes at class centroids
        protos = {}
        for label in CLASSES:
            acc = [0.0] * dim
            k = 0
            for lab, f in std_rows:
                if lab == label:
                    k += 1
                    for j, v in enumerate(f):
                        acc[j] += v
            protos[label] = [v / k for j, v in enumerate(acc)]
        temperature = 1.0
        # light gradient refinement so prototypes separate cleanly
        for _ in range(epochs):
            grad = {c: [0.0] * dim for c in CLASSES}
            for lab, f in std_rows:
                dists = [
                    sum((f[j] - protos[c][j]) ** 2 for j in range(dim))
                    for c in CLASSES
                ]
                p = _softmax(dists, temperature)
                target = [1.0 if c == lab else 0.0 for c in CLASSES]
                for i, c in enumerate(CLASSES):
                    factor = 2.0 * (p[i] - target[i]) / temperature
                    for j in range(dim):
                        grad[c][j] += factor * (protos[c][j] - f[j])
            for c in CLASSES:
                for j in range(dim):
                    protos[c][j] -= lr * grad[c][j] / len(std_rows)
        return cls(mu, sigma, protos, temperature)

    # ------------------------------------------------------------------ #
    def score_features(self, f):
        """Softmax probabilities in CLASSES order.  Single source of truth."""
        z = [(v - self.mu[j]) / self.sigma[j] for j, v in enumerate(f)]
        dists = [
            sum((z[j] - self.prototypes[c][j]) ** 2 for j in range(len(z)))
            for c in CLASSES
        ]
        return _softmax(dists, self.temperature)

    def score_pixels(self, pixels):
        return self.score_features(extract(pixels))

    def classify(self, pixels):
        probs = self.score_pixels(pixels)
        i = max(range(len(CLASSES)), key=lambda k: probs[k])
        return CLASSES[i], probs

    # ------------------------------------------------------------------ #
    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "mu": self.mu,
                    "sigma": self.sigma,
                    "prototypes": self.prototypes,
                    "temperature": self.temperature,
                    "classes": list(CLASSES),
                },
                fh,
                indent=1,
            )

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if tuple(data["classes"]) != CLASSES:
            raise ValueError("model class order mismatch")
        return cls(data["mu"], data["sigma"], data["prototypes"], data["temperature"])
