import argparse
from pathlib import Path

import numpy as np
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
    p.add_argument(
        "--chemberta-model-reg",
        type=Path,
        default=Path("missing"),
    )
    p.add_argument(
        "--chemberta-model-class",
        type=Path,
        default=Path("missing"),
    )
    args = p.parse_args()

    val_reg = pd.read_csv("data/regression/val.csv")
    val_cls = pd.read_csv("data/classification/val.csv")
    val_reg_and_cls = pd.read_csv("data/reg-and-classification/val.csv")
    test_reg = pd.read_csv("data/regression/test.csv")
    test_cls = pd.read_csv("data/classification/test.csv")
    test_reg_and_cls = pd.read_csv("data/reg-and-classification/test.csv")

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

    chemberta_reg_pred = pd.read_csv(
        args.chemberta_model_reg / "validation_predictions.csv"
    )
    chemberta_cls_pred = pd.read_csv(
        args.chemberta_model_class / "validation_class_predictions.csv"
    )

    assert val_reg["Molecule_Name"].equals(baseline_reg_pred["Molecule_Name"])
    assert val_cls["Molecule_Name"].equals(baseline_cls_pred["Molecule_Name"])
    assert val_reg["Molecule_Name"].equals(atom_jepa_reg_pred["Molecule_Name"])
    assert val_reg_and_cls["Molecule_Name"].equals(atom_jepa_cls_pred["Molecule_Name"])
    assert val_reg["Molecule_Name"].equals(chemberta_reg_pred["Molecule_Name"])
    assert val_reg_and_cls["Molecule_Name"].equals(chemberta_cls_pred["Molecule_Name"])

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

    metrics_chemberta_reg = metrics(
        val_reg, chemberta_reg_pred[REG].to_numpy(), REG, "regression"
    )
    metrics_chemberta_cls = metrics(
        val_reg_and_cls, chemberta_cls_pred[CLS].to_numpy(), CLS, "classification"
    )

    print(f"Baseline macro_ST-RAE: {metrics_baseline_reg['macro_ST-RAE']}")
    print(f"Baseline macro_MCC: {metrics_baseline_cls['macro_MCC']}")

    print(f"Atom-JEPA macro_ST-RAE: {metrics_atom_jepa_reg['macro_ST-RAE']}")
    print(f"Atom-JEPA macro_MCC: {metrics_atom_jepa_cls['macro_MCC']}")

    print(f"ChemBerta-2 macro_ST-RAE: {metrics_chemberta_reg['macro_ST-RAE']}")
    print(f"ChemBerta-2 macro_MCC: {metrics_chemberta_cls['macro_MCC']}")

    base_reg_np = baseline_reg_pred[REG].to_numpy()
    atom_reg_np = atom_jepa_reg_pred[REG].to_numpy()
    chem_reg_np = chemberta_reg_pred[REG].to_numpy()

    mean_ensemble_reg_pred = np.mean([base_reg_np, atom_reg_np, chem_reg_np], axis=0)
    val_metrics_mean_ensemble_reg = metrics(
        val_reg, mean_ensemble_reg_pred, REG, "regression"
    )

    atom_jepa_cls_pred = val_cls[["SMILES"]].merge(
        atom_jepa_cls_pred, on="SMILES", how="left", validate="one_to_one"
    )
    chemberta_cls_pred = val_cls[["SMILES"]].merge(
        chemberta_cls_pred, on="SMILES", how="left", validate="one_to_one"
    )
    base_cls_np = baseline_cls_pred[CLS].to_numpy()
    atom_cls_np = atom_jepa_cls_pred[CLS].to_numpy()
    chem_cls_np = chemberta_cls_pred[CLS].to_numpy()

    mean_ensemble_cls_pred = np.mean([base_cls_np, atom_cls_np, chem_cls_np], axis=0)
    val_metrics_mean_ensemble_cls = metrics(
        val_cls, mean_ensemble_cls_pred, CLS, "classification"
    )

    print(f"Ensembel macro_ST-RAE: {val_metrics_mean_ensemble_reg['macro_ST-RAE']}")
    print(f"Ensemble macro MCC: {val_metrics_mean_ensemble_cls['macro_MCC']}")


if __name__ == "__main__":
    main()
