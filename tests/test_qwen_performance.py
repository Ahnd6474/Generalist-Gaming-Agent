import unittest

import torch

from training.qwen_performance import compact_supervised_logits


class SparseLogitsTest(unittest.TestCase):
    def test_causal_loss_and_hidden_weight_gradients_match_with_gaps(self):
        torch.manual_seed(9)
        hidden0 = torch.randn(3, 12, 5)
        weight0 = torch.randn(17, 5)
        labels = torch.tensor(
            [
                [-100, -100, 2, 3, -100, -100, 4, -100, -100, -100, -100, -100],
                [-100, -100, -100, -100, -100, -100, -100, 8, 9, 10, -100, -100],
                [-100, 1, -100, 2, -100, 3, -100, 4, -100, 5, 6, -100],
            ]
        )
        results = []
        for sparse in [False, True]:
            hidden = hidden0.clone().requires_grad_()
            weight = weight0.clone().requires_grad_()
            inputs = {"labels": labels.clone(), "loss_scale": (labels != -100).float()}
            if sparse:
                self.assertTrue(compact_supervised_logits(inputs))
            logits = torch.nn.functional.linear(
                hidden[:, inputs["logits_to_keep"]] if sparse else hidden, weight
            )
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 17),
                inputs["labels"][:, 1:].reshape(-1),
                ignore_index=-100,
            )
            gradients = torch.autograd.grad(loss, [hidden, weight])
            self.assertEqual(
                int((inputs["labels"] != -100).sum()), int((labels != -100).sum())
            )
            self.assertEqual(
                int(inputs["loss_scale"].sum()), int((labels != -100).sum())
            )
            results.append((loss, gradients))
        torch.testing.assert_close(results[0][0], results[1][0])
        for a, b in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(a, b)

    def test_all_ignored_falls_back_unchanged(self):
        labels = torch.full((2, 5), -100)
        row = {"labels": labels}
        self.assertFalse(compact_supervised_logits(row))
        self.assertIs(row["labels"], labels)


if __name__ == "__main__":
    unittest.main()
