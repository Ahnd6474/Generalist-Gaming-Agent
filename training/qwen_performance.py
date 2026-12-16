"""Opt-in process-local training optimizations for the pinned Qwen runtime."""

from __future__ import annotations


def compact_supervised_logits(inputs):
    """Select a union of supervised prediction positions across a padded batch.

    Keep ignored gaps per row. Add one trailing prediction/leading ignored label
    so the existing causal-loss shift retains exactly the original targets.
    No sequence/attention tokens are removed.
    """
    import torch

    labels = inputs["labels"]
    mask = (labels != -100).any(dim=0)
    mask[0] = False  # No preceding hidden state predicts sequence position zero.
    if not bool(mask.any()):
        return False
    inputs["labels"] = torch.nn.functional.pad(labels[:, mask], (1, 0), value=-100)
    if inputs.get("loss_scale") is not None:
        inputs["loss_scale"] = torch.nn.functional.pad(
            inputs["loss_scale"][:, mask], (1, 0), value=0
        )
    inputs["logits_to_keep"] = torch.nn.functional.pad(mask[1:], (0, 1), value=True)
    return True


def install_sparse_logits_compat():
    from importlib.metadata import version

    if version("ms-swift") != "4.6.2":
        raise RuntimeError(
            "Review sparse-logits compatibility for this ms-swift version"
        )
    from swift.trainers import Seq2SeqTrainer
    from swift.utils import is_mp

    if getattr(Seq2SeqTrainer.prepare_logits_to_keep, "_gga_sparse_logits", False):
        return
    original = Seq2SeqTrainer.prepare_logits_to_keep

    def prepare(self, inputs):
        if (
            inputs["labels"].shape[0] > 1
            and self.template.sequence_parallel_size == 1
            and not is_mp()
            and self.args.tuner_backend != "unsloth"
            and compact_supervised_logits(inputs)
        ):
            return
        return original(self, inputs)

    prepare._gga_sparse_logits = True
    Seq2SeqTrainer.prepare_logits_to_keep = prepare
