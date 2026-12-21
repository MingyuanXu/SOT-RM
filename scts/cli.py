"""Shared command line options for training, sampling and prediction."""
import argparse
from pathlib import Path


def parse_bool(value):
    value = value.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def training_args(parser, *, data_dir, extension, epochs, checkpoint=None):
    parser.add_argument("--data_dir", type=Path, default=data_dir,
                        help="directory containing the train and val files")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--save_dir", default="./models")
    if checkpoint is not None:
        parser.add_argument("--ckpt_path", default=checkpoint,
                            help="pretrained weights for fine-tuning")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    paths = [args.data_dir / f"{split}.{extension}" for split in ("train", "val")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("missing training files: " + ", ".join(missing)
                     + ". Set --data_dir to the training split directory.")
    if checkpoint is not None and not Path(args.ckpt_path).is_file():
        parser.error(f"missing checkpoint {args.ckpt_path}. Set --ckpt_path.")
    return args


def gpu_count():
    import torch
    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("No CUDA device is visible. Check CUDA_VISIBLE_DEVICES.")
    return count
