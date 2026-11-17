import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from prepare_data import REG, canonical, conformer


def main():
    pubchem_frame = pd.read_csv(
        "experiments/03_atom_jepa/extra_data/public_data/aid410_cyp1a2.csv"
    ).dropna()

    rename_cols = {
        "Structure": "SMILES",
        "pIC50_CYP3A4": REG[3],
        "pIC50_CYP2C9": REG[1],
        "pIC50_CYP2D6": REG[2],
    }
    surrogate_frame = surrogate_frame.rename(columns=rename_cols)

    # surrogate data doesnt have all the regression targets
    surrogate_frame[REG[0]] = float("nan")

    surrogate_frame["canonical_smiles"] = surrogate_frame.SMILES.map(canonical)

    print(f"Original surrogate data has {len(surrogate_frame)} rows after dropping NAs")
    print(
        f"It has {surrogate_frame.canonical_smiles.nunique()} unique canonical SMILES"
    )

    surrogate_frame_original = surrogate_frame.copy()

    val_frame = pd.read_csv("data/regression/val.csv")
    test_frame = pd.read_csv("data/regression/test.csv")
    train_frame = pd.read_csv("data/regression/train.csv")

    val_duplicates = set(surrogate_frame["canonical_smiles"]) & set(
        val_frame["canonical_smiles"]
    )

    surrogate_frame = surrogate_frame[
        ~surrogate_frame["canonical_smiles"].isin(val_duplicates)
    ]
    print(
        f"after removing duplicates with data/regression/val.csv it has {len(surrogate_frame)} rows"
    )

    test_duplicates = set(surrogate_frame["canonical_smiles"]) & set(
        test_frame["canonical_smiles"]
    )

    surrogate_frame = surrogate_frame[
        ~surrogate_frame["canonical_smiles"].isin(test_duplicates)
    ]

    print(
        f"after removing duplicates with data/regression/val.csv and data/regression/test.csv it has {len(surrogate_frame)} rows"
    )
    train_duplicates = set(surrogate_frame["canonical_smiles"]) & set(
        train_frame["canonical_smiles"]
    )

    surrogate_frame = surrogate_frame[
        ~surrogate_frame["canonical_smiles"].isin(train_duplicates)
    ]

    print(
        f"after removing duplicates with data/regression/val.csv, data/regression/test.csv and data/regression/train.csv it has {len(surrogate_frame)} rows"
    )

    surrogate_frame["key"] = surrogate_frame.SMILES.map(
        lambda s: hashlib.sha256(s.encode()).hexdigest()
    )

    folder = Path("data/conformers")
    folder.mkdir(exist_ok=True)
    unique = surrogate_frame.drop_duplicates("key")
    work = [(r.key, r.SMILES, str(folder), 42) for r in unique.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(conformer, work), 1):
            results.append(result)
            if i % 100 == 0:
                print(f"Conformers {i}/{len(work)}", flush=True)
    report = pd.DataFrame(results, columns=["key", "error"])
    report.to_csv(Path("data/conformer_report_extra_data.csv"), index=False)
    failed = set(report.loc[report.error != "", "key"])
    surrogate_frame[surrogate_frame.key.isin(failed)].to_csv(
        Path("data/excluded_conformer_failures_extra_data.csv"), index=False
    )
    surrogate_frame = surrogate_frame[~surrogate_frame.key.isin(failed)].reset_index(
        drop=True
    )
    surrogate_frame["split"] = "train"
    surrogate_frame = surrogate_frame.reindex(columns=train_frame.columns)
    surrogate_frame.to_csv(Path("data/regression/train_extra.csv"), index=False)

    ## Investigate a little the extra data and compare to original training data
    surroogate_investigate_frame = surrogate_frame_original.drop(
        columns=["SMILES", "canonical_smiles", "Source", "log_kobs"]
    )
    mean_surrogate = surroogate_investigate_frame.mean(axis=0, skipna=True)
    std_surrogate = surroogate_investigate_frame.std(axis=0, skipna=True)
    n_surrogate = surroogate_investigate_frame.count(axis=0, numeric_only=True)

    train_investigate_frame = train_frame[REG]
    mean_train = train_investigate_frame.mean(axis=0, skipna=True)
    std_train = train_investigate_frame.std(axis=0)
    n_train = train_investigate_frame.count(axis=0, numeric_only=True)

    investigate_output = pd.DataFrame(
        {
            "mean_surrogate": mean_surrogate,
            "std_surrogate": std_surrogate,
            "n_surrogate": n_surrogate,
            "mean_training": mean_train,
            "std_training": std_train,
            "n_train": n_train,
        }
    )

    disrepency_investigation_df = train_frame[["canonical_smiles", *REG]].merge(
        surrogate_frame_original[["canonical_smiles", *REG]],
        on="canonical_smiles",
        suffixes=("_train", "_surrogate"),
        validate="one_to_one",
    )

    simple_diff = {}
    max_abs_diff = {}
    abs_diff = {}
    n_overlap = {}
    for cyp in REG:
        diff = (
            disrepency_investigation_df[f"{cyp}_train"]
            - disrepency_investigation_df[f"{cyp}_surrogate"]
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
        "experiments/03_atom_jepa/extra_data/unfiltered_surrogate_mean_std_investigation.csv",
    )

    # Make boxplot
    surrogate_frame_original["source"], train_frame["source"] = "surrogate", "train"
    boxplot_frame = pd.concat(
        [train_frame, surrogate_frame_original],
        axis=0,
    ).drop(columns=[REG[0]])

    boxplot_frame.boxplot(
        column=[*REG[1:]],
        by="source",
        figsize=(12, 4),
        layout=(1, 3),
        showfliers=False,
    )
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig("experiments/03_atom_jepa/extra_data/boxplot_comparison.png")


if __name__ == "__main__":
    main()
