import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from prepare_data import REG, canonical, conformer


def main():
    surrogate_frame = pd.read_csv(
        "experiments/03_atom_jepa/extra_data/novartis_surrogate.csv"
    ).dropna()

    rename_cols = {
        "Structure": "SMILES",
        "pIC50_CYP3A4": REG[3],
        "pIC50_CYP2C9": REG[1],
        "pIC50_CYP2D6": REG[2],
    }
    surrogate_frame = surrogate_frame.rename(columns=rename_cols)

    # surrogate data doesnt have all the regression targets
    surrogate_frame[REG[0]] = pd.NA

    surrogate_frame["canonical_smiles"] = surrogate_frame.SMILES.map(canonical)

    print(f"Original surrogate data has {len(surrogate_frame)} rows after dropping NAs")
    print(
        f"It has {surrogate_frame.canonical_smiles.nunique()} unique canonical SMILES"
    )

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


if __name__ == "__main__":
    main()
