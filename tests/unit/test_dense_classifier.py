import unittest

import numpy as np

from opendistil.distill_engine.dense_classifier import (
    _distribution,
    _loss_gradient,
    predict_logits,
    train_classifier,
)


class DenseClassifierTest(unittest.TestCase):
    def test_distillation_gradient_matches_finite_differences(self):
        teacher = np.array([[3, 2, 0], [-1, 1, 2]], dtype=np.float32)
        student = np.array([[1, 0, 0], [1, 0, -1]], dtype=np.float32)
        labels = np.array([0, 2])
        temperature = np.float32(2)
        soft_weight = np.float32(0.5)
        targets = _distribution(teacher, temperature)
        _, gradient = _loss_gradient(student, labels, targets, temperature, soft_weight)

        def objective(logits):
            def softmax(values):
                exp = np.exp(values.astype(np.float64))
                return exp / exp.sum(axis=1, keepdims=True)

            teacher_prob = softmax(teacher / temperature)
            student_soft = softmax(logits / temperature)
            hard_ce = -np.log(softmax(logits)[np.arange(len(labels)), labels]).mean()
            forward_kl = np.sum(teacher_prob * np.log(teacher_prob / student_soft), axis=1).mean()
            return (1 - soft_weight) * hard_ce + soft_weight * temperature**2 * forward_kl

        epsilon = 1e-3
        numerical_gradient = np.empty_like(student)
        for row, col in np.ndindex(student.shape):
            offset = np.zeros(student.shape, dtype=np.float64)
            offset[row, col] = epsilon
            numerical_gradient[row, col] = (objective(student + offset) - objective(student - offset)) / (
                2 * epsilon
            )
        np.testing.assert_allclose(gradient, numerical_gradient, rtol=1e-4, atol=1e-6)

    def test_shared_student_seed_and_schedule(self):
        rng = np.random.default_rng(311)
        images = rng.random((7, 4), dtype=np.float32)
        labels = np.array([0, 1, 0, 1, 1, 0, 1])
        logits = rng.standard_normal((7, 2), dtype=np.float32)
        args = dict(hidden_width=3, class_count=2, seed=123, epochs=4, batch_size=3, learning_rate=0.01)

        hard = train_classifier(images, labels, **args)
        kd = train_classifier(images, labels, **args, teacher_logits=logits, temperature=2, soft_weight=0.5)
        replicate = train_classifier(images, labels, **args, teacher_logits=logits, temperature=2, soft_weight=0.5)

        for name in ("w_in", "b_in", "w_out", "b_out"):
            np.testing.assert_array_equal(getattr(hard.initial_weights, name), getattr(kd.initial_weights, name))
            np.testing.assert_array_equal(getattr(kd.weights, name), getattr(replicate.weights, name))
        self.assertEqual(hard.steps, 12)
        self.assertEqual(kd.steps, hard.steps)
        self.assertEqual(kd.losses, replicate.losses)
        self.assertFalse(np.array_equal(kd.weights.w_out, kd.initial_weights.w_out))
        self.assertFalse(np.array_equal(kd.weights.w_out, hard.weights.w_out))
        self.assertEqual(predict_logits(images, kd.weights).dtype, np.float32)

    def test_incompatible_teacher_scores_fail_before_training(self):
        images = np.zeros((4, 2), dtype=np.float32)
        labels = np.array([0, 0, 1, 1])
        args = dict(
            hidden_width=3, class_count=2, seed=123, epochs=1, batch_size=2, learning_rate=0.01, soft_weight=0.5
        )
        with self.assertRaisesRegex(ValueError, "aligned"):
            train_classifier(images, labels, **args, teacher_logits=np.ones((3, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "aligned"):
            train_classifier(images, labels, **args, teacher_logits=np.full((4, 2), np.nan, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
