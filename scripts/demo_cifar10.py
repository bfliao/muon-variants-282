"""Run a small CIFAR-10 MLP demo through the study training loop."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from muonarch import runner, studies, train  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "cifar10-demo")
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    sv = studies.load_study("mlp128")
    cfg = studies.run_config(
        sv, "adamw", "demo", studies.cd_defaults(sv, "adamw"),
        batch=128, budget_base_steps=351,
        eval=dict(sv["eval"], every_steps=100),
        data={"dataset": "cifar10", "version": "cifar10-official-train-first45k-v1"},
    )
    device = torch.device(args.device)
    data = None
    if not runner.result_valid(args.root, cfg):
        training = CIFAR10(args.root, train=True, download=True)
        testing = CIFAR10(args.root, train=False, download=True)
        labels = np.asarray(training.targets, dtype=np.int64)
        data = SimpleNamespace(
            device=device,
            x_train=torch.from_numpy(training.data[:45000]).to(device),
            y_train=torch.from_numpy(labels[:45000]).to(device),
            x_val=torch.from_numpy(training.data[45000:]).to(device),
            y_val=torch.from_numpy(labels[45000:]).to(device),
            x_test=torch.from_numpy(testing.data).to(device),
            y_test=torch.as_tensor(testing.targets, dtype=torch.int64, device=device),
        )
    result = train.run(cfg, args.root, device=device, data=data)
    print(f"{result['status']}: {runner.result_path(args.root, cfg)}")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
