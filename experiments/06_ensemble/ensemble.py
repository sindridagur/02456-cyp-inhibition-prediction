import argparse
from pathlib import Path

import pandas as pd

from finetune import metrics
from prepare_data import CLS, REG


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline-model-reg",
        type=Path,
        default=Path(
            "experiments/02_baseline/2026-11-23_22-46-17-morgan_rdkit_mlp-regression-seed42"
        ),
    )
    p.add_argument(
        "--baseline-model-class",
        type=Path,
        default=Path(
            "experiments/02_baseline/2026-11-30_15-07-50-morgan_rdkit_mlp-classification-seed42"
        ),
    )
    p.add_argument(
        "--atom-jepa-model-reg",
        type=Path,
        default=Path(
            "experiments/03_atom_jepa/atom_jepa_base/2026-11-17_23-17-50-atom_jepa-regression-seed42"
        ),
    )
    p.add_argument(
        "--atom-jepa-model-class",
        type=Path,
        default=Path(
            "experiments/03_atom_jepa/combination/2026-11-30_11-02-29-atom_jepa-reg-and-classification-seed42"
        ),
    )
    args = p.parse_args()

    val_reg = pd.read_csv("data/regression/val.csv")
    val_cls = pd.read_csv("data/classification/val.csv")
    val_reg_and_cls = pd.read_csv("data/reg-and-classification/val.csv")

    baseline_reg_pred = pd.read_csv(
        args.baseline_model_reg / "validation_predictions.csv"
    )
    baseline_cls_pred = pd.read_csv(
        args.baseline_model_class / "validation_predictions.csv"
    )

    atom_jepa_reg_pred = pd.read_csv(
        args.atom_jepa_model_reg / "validation_predictions.csv"
    )
    atom_jepa_cls_pred = pd.read_csv(
        args.atom_jepa_model_class / "validation_class_predictions.csv"
    )
    assert val_reg["Molecule_Name"].equals(baseline_reg_pred["Molecule_Name"])
    assert val_cls["Molecule_Name"].equals(baseline_cls_pred["Molecule_Name"])
    assert val_reg["Molecule_Name"].equals(atom_jepa_reg_pred["Molecule_Name"])
    assert val_reg_and_cls["Molecule_Name"].equals(atom_jepa_cls_pred["Molecule_Name"])

    metrics_baseline_reg = metrics(
        val_reg, baseline_reg_pred[REG].to_numpy(), REG, "regression"
    )
    metrics_baseline_cls = metrics(
        val_cls, baseline_cls_pred[CLS].to_numpy(), CLS, "classification"
    )

    metrics_atom_jepa_reg = metrics(
        val_reg, atom_jepa_reg_pred[REG].to_numpy(), REG, "regression"
    )

    metrics_atom_jepa_cls = metrics(
        val_reg_and_cls, atom_jepa_cls_pred[CLS].to_numpy(), CLS, "classification"
    )

    print(f"Baseline macro_ST-RAE: {metrics_baseline_reg['macro_ST-RAE']}")
    print(f"Baseline macro_MCC: {metrics_baseline_cls['macro_MCC']}")

    print(f"Atom-JEPA macro_ST-RAE: {metrics_atom_jepa_reg['macro_ST-RAE']}")
    print(f"Atom-JEPA macro_MCC: {metrics_atom_jepa_cls['macro_MCC']}")


if __name__ == "__main__":
    main()
