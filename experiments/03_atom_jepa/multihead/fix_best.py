"""Need metrics for classifications best run in the multitask learning run."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from finetune import metrics, predict
from models import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-folder",
        type=Path,
        default=Path(
            "runs/reg-and-classification/atom_jepa/2026-11-30_11-02-29-atom_jepa-reg-and-classification-seed42"
        ),
    )
    args = p.parse_args()
    cfg_file = args.run_folder / "config.json"

    config_dict = json.loads(cfg_file.read_text())
    conf = OmegaConf.create(config_dict)

    model = MODELS[conf.model.type](
        conf.model, conf.readout, len(conf.targets), Path(conf.data), conf.device
    )

    saved_class = torch.load(
        args.run_folder / "best_class.pt", map_location=conf.device, weights_only=True
    )
    model.load_state_dict(saved_class["model"])
    print(f"Best epoch saved: {saved_class['epoch']}")

    val_all = pd.read_csv("data/reg-and-classification/val.csv")
    val = val_all[val_all[conf.targets].notna().any(axis=1)].copy()

    pred = predict(
        model,
        model.loader(val, conf.targets, conf.train.batch_size),
        conf.task,
        saved_class["mean"],
        saved_class["std"],
    )

    metrics_class = metrics(val, pred, conf.targets, conf.task)
    print(metrics_class["macro_MCC"])


if __name__ == "__main__":
    main()
