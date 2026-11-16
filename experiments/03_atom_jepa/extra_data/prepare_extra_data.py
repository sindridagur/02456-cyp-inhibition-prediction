import pandas as pd

from prepare_data import REG, canonical, conformer


def main():
    surrogate_frame = pd.read_csv(
        "experiments/03_atom_jepa/extra_data/novartis_surrogate.csv"
    ).dropna()

    surrogate_frame["canonical_smiles"] = surrogate_frame.Structure.map(canonical)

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


if __name__ == "__main__":
    main()
