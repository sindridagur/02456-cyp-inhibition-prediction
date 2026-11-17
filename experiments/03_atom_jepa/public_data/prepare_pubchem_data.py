import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_data import REG, canonical, conformer


def main():
    pubchem_frame = pd.read_csv(
        "experiments/03_atom_jepa/public_data/aid410_cyp1a2.csv"
    )[["PUBCHEM_EXT_DATASOURCE_SMILES", "Qualified AC50", "PUBCHEM_ACTIVITY_OUTCOME"]]
    pubchem_frame["Qualified AC50"] = pd.to_numeric(
        pubchem_frame["Qualified AC50"], errors="coerce"
    )
    pubchem_frame = pubchem_frame.dropna()

    pubchem_frame = pubchem_frame[
        pubchem_frame["PUBCHEM_ACTIVITY_OUTCOME"] != "Inconclusive"
    ]

    rename_cols = {
        "PUBCHEM_EXT_DATASOURCE_SMILES": "SMILES",
        "Qualified AC50": REG[0],
    }
    pubchem_frame = pubchem_frame.rename(columns=rename_cols)

    pubchem_frame[REG[0]] = -np.log10(pubchem_frame[REG[0]])

    pubchem_frame["canonical_smiles"] = pubchem_frame.SMILES.map(canonical)

    pubchem_frame = (
        pubchem_frame.groupby("canonical_smiles")
        .agg({"SMILES": "first", REG[0]: "median"})
        .reset_index()
    )

    # pubchem data doesnt have all the regression targets
    pubchem_frame[[*REG[1:4]]] = float("nan")

    print(f"Original pubchem data has {len(pubchem_frame)} rows after dropping NAs")
    print(f"It has {pubchem_frame.canonical_smiles.nunique()} unique canonical SMILES")

    pubchem_frame_original = pubchem_frame.copy()

    val_frame = pd.read_csv("data/regression/val.csv")
    test_frame = pd.read_csv("data/regression/test.csv")
    train_frame = pd.read_csv("data/regression/train.csv")

    val_duplicates = set(pubchem_frame["canonical_smiles"]) & set(
        val_frame["canonical_smiles"]
    )

    pubchem_frame = pubchem_frame[
        ~pubchem_frame["canonical_smiles"].isin(val_duplicates)
    ]
    print(
        f"after removing duplicates with data/regression/val.csv it has {len(pubchem_frame)} rows"
    )

    test_duplicates = set(pubchem_frame["canonical_smiles"]) & set(
        test_frame["canonical_smiles"]
    )

    pubchem_frame = pubchem_frame[
        ~pubchem_frame["canonical_smiles"].isin(test_duplicates)
    ]

    print(
        f"after removing duplicates with data/regression/val.csv and data/regression/test.csv it has {len(pubchem_frame)} rows"
    )
    train_duplicates = set(pubchem_frame["canonical_smiles"]) & set(
        train_frame["canonical_smiles"]
    )

    pubchem_frame = pubchem_frame[
        ~pubchem_frame["canonical_smiles"].isin(train_duplicates)
    ]

    print(
        f"after removing duplicates with data/regression/val.csv, data/regression/test.csv and data/regression/train.csv it has {len(pubchem_frame)} rows"
    )

    pubchem_frame["key"] = pubchem_frame.SMILES.map(
        lambda s: hashlib.sha256(s.encode()).hexdigest()
    )

    folder = Path("data/conformers")
    folder.mkdir(exist_ok=True)
    unique = pubchem_frame.drop_duplicates("key")
    work = [(r.key, r.SMILES, str(folder), 42) for r in unique.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(conformer, work), 1):
            results.append(result)
            if i % 100 == 0:
                print(f"Conformers {i}/{len(work)}", flush=True)
    report = pd.DataFrame(results, columns=["key", "error"])
    report.to_csv(Path("data/conformer_report_pubchem_data.csv"), index=False)
    failed = set(report.loc[report.error != "", "key"])
    pubchem_frame[pubchem_frame.key.isin(failed)].to_csv(
        Path("data/excluded_conformer_failures_pubchem_data.csv"), index=False
    )
    pubchem_frame = pubchem_frame[~pubchem_frame.key.isin(failed)].reset_index(
        drop=True
    )
    pubchem_frame["split"] = "train"
    pubchem_frame = pubchem_frame.reindex(columns=train_frame.columns)
    pubchem_frame.to_csv(Path("data/regression/train_pubchem.csv"), index=False)

    ## Investigate a little the extra data and compare to original training data
    pubchem_investigate_frame = pubchem_frame_original.drop(
        columns=["SMILES", "canonical_smiles"]
    )
    mean_pubchem = pubchem_investigate_frame.mean(axis=0, skipna=True)
    std_pubchem = pubchem_investigate_frame.std(axis=0, skipna=True)
    n_pubchem = pubchem_investigate_frame.count(axis=0, numeric_only=True)

    train_investigate_frame = train_frame[REG]
    mean_train = train_investigate_frame.mean(axis=0, skipna=True)
    std_train = train_investigate_frame.std(axis=0)
    n_train = train_investigate_frame.count(axis=0, numeric_only=True)

    investigate_output = pd.DataFrame(
        {
            "mean_pubchem": mean_pubchem,
            "std_pubchem": std_pubchem,
            "n_pubchem": n_pubchem,
            "mean_training": mean_train,
            "std_training": std_train,
            "n_train": n_train,
        }
    )

    disrepency_investigation_df = train_frame[["canonical_smiles", *REG]].merge(
        pubchem_frame_original[["canonical_smiles", *REG]],
        on="canonical_smiles",
        suffixes=("_train", "_pubchem"),
        validate="one_to_one",
    )

    simple_diff = {}
    max_abs_diff = {}
    abs_diff = {}
    n_overlap = {}
    for cyp in REG:
        diff = (
            disrepency_investigation_df[f"{cyp}_train"]
            - disrepency_investigation_df[f"{cyp}_pubchem"]
        )
        simple_diff[cyp] = diff.mean()
        max_abs_diff[cyp] = diff.abs().max()
        abs_diff[cyp] = diff.abs().mean()
        n_overlap[cyp] = diff.count()

    investigate_output["n_overlap"] = pd.Series(n_overlap)
    investigate_output["simple_diff"] = pd.Series(simple_diff)
    investigate_output["abs_diff"] = pd.Series(abs_diff)
    investigate_output["max_abs_diff"] = pd.Series(max_abs_diff)

    investigate_output.round(3).to_csv(
        "experiments/03_atom_jepa/public_data/unfiltered_pubchem_mean_std_investigation.csv",
    )

    # Make boxplot
    pubchem_frame_original["source"], train_frame["source"] = "pubchem", "train"
    boxplot_frame = pd.concat(
        [train_frame, pubchem_frame_original],
        axis=0,
    ).drop(columns=REG[1:])

    boxplot_frame.boxplot(
        column=[REG[0]],
        by="source",
        figsize=(4, 4),
        layout=(1, 1),
        showfliers=False,
    )
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig("experiments/03_atom_jepa/public_data/boxplot_comparison.png")


if __name__ == "__main__":
    main()
