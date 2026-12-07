"""Learning command definitions; usable without importing optional PyTorch."""

from pathlib import Path


def add_commands(commands):
    offline = commands.add_parser(
        "train-offline", help="train IQL and a latent model from saved episodes"
    )
    offline.add_argument("--data", type=Path, required=True)
    offline.add_argument("--updates", type=int, default=1000)
    offline.add_argument("--max-actions", type=int, default=1024)
    online = commands.add_parser(
        "train-online", help="collect browser experience and update from replay"
    )
    online.add_argument("--games", default="train")
    online.add_argument("--steps", type=int, default=10000)
    online.add_argument("--seconds", type=float, default=30)
    online.add_argument("--step-frames", type=int, default=4)
    online.add_argument("--warmup", type=int, default=256)
    online.add_argument("--updates-per-step", type=int, default=1)
    online.add_argument("--epsilon", type=float, default=0.1)
    online.add_argument("--prefill-data", type=Path)
    for parser, mode in ((offline, "offline"), (online, "online")):
        parser.add_argument("--output", type=Path, default=Path("runs") / mode)
        parser.add_argument("--split", choices=["train", "sample"], default="train")
        parser.add_argument("--action-catalog", type=Path)
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--replay-capacity", type=int, default=10000)
        parser.add_argument("--latent-size", type=int, default=128)
        parser.add_argument("--learning-rate", type=float)
        parser.add_argument("--reward-scale", type=float, default=1)
        parser.add_argument("--world-weight", type=float, default=1)
        parser.add_argument("--device", default="auto")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--min-action-coverage", type=float, default=0.95)
        parser.add_argument("--checkpoint-every", type=int, default=100)
        parser.add_argument("--log-every", type=int, default=10)
    evaluation = commands.add_parser(
        "evaluate", help="play games with a frozen trained checkpoint"
    )
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--games", default="validation")
    evaluation.add_argument("--episodes", type=int, default=1)
    evaluation.add_argument("--seconds", type=float, default=30)
    evaluation.add_argument("--step-frames", type=int, default=4)
    evaluation.add_argument("--device", default="auto")
    evaluation.add_argument("--seed", type=int, default=10000)
    evaluation.add_argument("--output", type=Path, default=Path("runs/evaluation"))
