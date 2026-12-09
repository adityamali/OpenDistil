"""Deterministic float32 CPU training for dense image classifiers."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from opendistil.contracts.dense_classifier import ClassifierWeights

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class TrainingResult:
    weights: ClassifierWeights
    initial_weights: ClassifierWeights
    losses: tuple[float, ...]
    steps: int


def _forward(features: FloatArray, weights: ClassifierWeights) -> tuple[FloatArray, FloatArray]:
    hidden = np.maximum(features @ weights.w_in + weights.b_in, np.float32(0))
    return hidden, hidden @ weights.w_out + weights.b_out


def predict_logits(features: FloatArray, weights: ClassifierWeights) -> FloatArray:
    """Return unnormalized class scores in the checkpoint's class order."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != weights.w_in.shape[0]:
        raise ValueError("Features must have one column per classifier input")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite")
    with np.errstate(over="raise", invalid="raise"):
        _, logits = _forward(features, weights)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite classifier logits")
    return logits


def _distribution(logits: FloatArray, temperature: np.float32) -> tuple[FloatArray, FloatArray]:
    shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
    mass = np.exp(shifted)
    normalizer = mass.sum(axis=1, keepdims=True)
    return mass / normalizer, shifted - np.log(normalizer)


def _loss_gradient(
    logits: FloatArray,
    labels: IntArray,
    teacher_distribution: tuple[FloatArray, FloatArray] | None,
    temperature: np.float32,
    soft_weight: np.float32,
) -> tuple[float, FloatArray]:
    rows = np.arange(len(labels))
    gradient, log_hard = _distribution(logits, np.float32(1))
    hard_weight = np.float32(1) - soft_weight
    loss = float(-hard_weight * log_hard[rows, labels].mean())
    gradient[rows, labels] -= np.float32(1)
    gradient *= hard_weight

    if teacher_distribution is not None:
        teacher_prob, teacher_log_prob = teacher_distribution
        student_prob, student_log_prob = _distribution(logits, temperature)
        kl = np.sum(teacher_prob * (teacher_log_prob - student_log_prob), axis=1)
        loss += float(soft_weight * temperature**2 * kl.mean())
        gradient += soft_weight * temperature * (student_prob - teacher_prob)

    gradient /= np.float32(len(labels))
    return loss, gradient


def train_classifier(
    features: FloatArray,
    labels: IntArray,
    *,
    hidden_width: int,
    class_count: int,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    teacher_logits: FloatArray | None = None,
    temperature: float = 1.0,
    soft_weight: float = 0.0,
) -> TrainingResult:
    """Fit a ReLU MLP on training rows and optional row-aligned teacher logits."""
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if features.ndim != 2 or not all(features.shape) or not np.isfinite(features).all():
        raise ValueError("Features must be a nonempty, finite matrix")
    if labels.shape != (len(features),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be one integer per image")
    if class_count < 2 or np.any(labels < 0) or np.any(labels >= class_count):
        raise ValueError("Labels must be in the classifier's class range")
    if min(hidden_width, epochs, batch_size) < 1:
        raise ValueError("Hidden width, epochs and batch size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= soft_weight <= 1:
        raise ValueError("Temperature must be positive and soft weight must be in [0, 1]")
    if soft_weight and teacher_logits is None:
        raise ValueError("Teacher logits are required when soft weight is nonzero")

    config_scalars = np.array([temperature, soft_weight, learning_rate], dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        temperature32, soft_weight32, learning_rate32 = config_scalars.astype(np.float32)
    if temperature32 == 0 or learning_rate32 == 0 or (soft_weight > 0 and soft_weight32 == 0):
        raise ValueError("Training scalars must be representable in float32")

    targets = None
    if teacher_logits is not None:
        teacher_logits = np.asarray(teacher_logits, dtype=np.float32)
        if teacher_logits.shape != (len(features), class_count) or not np.isfinite(teacher_logits).all():
            raise ValueError("Teacher logits must be finite and aligned with training rows and classes")
        if soft_weight32:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                targets = _distribution(teacher_logits, temperature32)

    input_width = features.shape[1]
    rng = np.random.default_rng(seed)
    initial_params = (
        rng.standard_normal((input_width, hidden_width), dtype=np.float32)
        * np.float32(math.sqrt(2 / input_width)),
        np.zeros(hidden_width, dtype=np.float32),
        rng.standard_normal((hidden_width, class_count), dtype=np.float32)
        * np.float32(math.sqrt(2 / hidden_width)),
        np.zeros(class_count, dtype=np.float32),
    )
    params = tuple(parameter.copy() for parameter in initial_params)
    weights = ClassifierWeights(*params)
    first_moments = tuple(np.zeros_like(parameter) for parameter in params)
    second_moments = tuple(np.zeros_like(parameter) for parameter in params)
    losses = []
    steps = 0

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for _ in range(epochs):
            order = rng.permutation(len(features))
            total_loss = 0.0
            for start in range(0, len(features), batch_size):
                batch = order[start : start + batch_size]
                inputs = features[batch]
                hidden, logits = _forward(inputs, weights)
                batch_targets = (targets[0][batch], targets[1][batch]) if targets is not None else None
                loss, grad_out = _loss_gradient(logits, labels[batch], batch_targets, temperature32, soft_weight32)
                grad_hidden = (grad_out @ weights.w_out.T) * (hidden > 0)
                gradients = (
                    inputs.T @ grad_hidden,
                    grad_hidden.sum(axis=0),
                    hidden.T @ grad_out,
                    grad_out.sum(axis=0),
                )
                if not math.isfinite(loss) or not all(np.isfinite(gradient).all() for gradient in gradients):
                    raise FloatingPointError("Non-finite classifier loss or gradient")

                steps += 1
                step_size = learning_rate32 / np.float32(1 - 0.9**steps)
                variance_bias = np.float32(1 - 0.999**steps)
                for parameter, first, second, gradient in zip(params, first_moments, second_moments, gradients):
                    first *= np.float32(0.9)
                    first += np.float32(0.1) * gradient
                    second *= np.float32(0.999)
                    second += np.float32(0.001) * np.square(gradient)
                    parameter -= step_size * first / (np.sqrt(second / variance_bias) + np.float32(1e-8))
                total_loss += loss * len(batch)
            losses.append(total_loss / len(features))

    if not all(np.isfinite(parameter).all() for parameter in params):
        raise FloatingPointError("Non-finite trained classifier parameter")
    return TrainingResult(weights, ClassifierWeights(*initial_params), tuple(losses), steps)
