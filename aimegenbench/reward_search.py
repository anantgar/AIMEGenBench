"""Fit a linear reward ranking by sampling weights from a box."""

from itertools import groupby
from math import isfinite
from random import Random


def average_precision(scores, labels):
    """Compute noninterpolated average precision, grouping tied scores."""
    positives = sum(labels)
    if not positives:
        raise ValueError("Average precision requires at least one positive label")

    seen = hits = 0
    precision = 0.0
    ranked = sorted(zip(scores, labels, strict=True), reverse=True)
    for _, group in groupby(ranked, key=lambda row: row[0]):
        labels_at_score = [label for _, label in group]
        new_hits = sum(labels_at_score)
        seen += len(labels_at_score)
        hits += new_hits
        precision += (new_hits / positives) * (hits / seen)
    return precision


def random_box_search(features, labels, bounds, *, trials=1000, seed=0):
    """Return (weights, training average precision) for the best sampled rule."""
    rows = [tuple(row) for row in features]
    labels = tuple(labels)
    bounds = tuple(bounds)
    if not rows or not bounds or any(len(row) != len(bounds) for row in rows):
        raise ValueError("Each feature row needs one value per weight bound")
    if len(labels) != len(rows) or any(label not in (0, 1) for label in labels):
        raise ValueError("Supply one binary label per feature row")
    if not any(labels):
        raise ValueError("Supply at least one positive label")
    if trials < 1 or any(
        not isfinite(low) or not isfinite(high) or low > high for low, high in bounds
    ):
        raise ValueError("Supply positive trials and finite ordered weight bounds")
    if any(not isfinite(value) for row in rows for value in row):
        raise ValueError("Feature values must be finite")

    rng = Random(seed)
    best_weights, best_ap = (), -1.0
    for _ in range(trials):
        weights = tuple(rng.uniform(low, high) for low, high in bounds)
        scores = [
            sum(weight * value for weight, value in zip(weights, row)) for row in rows
        ]
        score = average_precision(scores, labels)
        if score > best_ap:
            best_weights, best_ap = weights, score
    return best_weights, best_ap
