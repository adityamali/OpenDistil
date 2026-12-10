import unittest

from opendistil.distill_engine.cabin_mlx import _training_example


def _row():
    return {
        "id": "cabin-example",
        "prompt_ids": [1, 2, 3],
        "response_ids": [4, 5, 9],
        "input_ids": [1, 2, 3, 4, 5, 9, 0, 0],
        "attention_mask": [1, 1, 1, 1, 1, 1, 0, 0],
        "labels": [-100, -100, -100, 4, 5, 9, -100, -100],
        "next_token_labels": [-100, -100, 4, 5, 9, -100, -100, -100],
    }


class CabinMlxMaskTest(unittest.TestCase):
    def test_first_response_and_eos_targets_use_the_previous_logit(self):
        result = _training_example(_row(), eos_id=9, pad_id=0, vocab_size=10)
        self.assertEqual(result.causal_inputs, (1, 2, 3, 4, 5))
        self.assertEqual(result.target_positions, (2, 3, 4))
        self.assertEqual(result.targets, (4, 5, 9))
        self.assertEqual(result.right_padding, 2)

    def test_rejects_suppressed_eos_or_first_response_target(self):
        for position in (2, 4):
            with self.subTest(position=position):
                row = _row()
                row["next_token_labels"][position] = -100
                with self.assertRaisesRegex(ValueError, "exactly the response"):
                    _training_example(row, eos_id=9, pad_id=0, vocab_size=10)

    def test_rejects_pad_visibility_and_pad_supervision(self):
        row = _row()
        row["attention_mask"][-1] = 1
        with self.assertRaisesRegex(ValueError, "exactly the right padding"):
            _training_example(row, eos_id=9, pad_id=0, vocab_size=10)
        row = _row()
        row["labels"][-1] = 0
        with self.assertRaisesRegex(ValueError, "exactly the response"):
            _training_example(row, eos_id=9, pad_id=0, vocab_size=10)
