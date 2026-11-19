from pathlib import Path

import pandas as pd


def main():
    data = Path("data")
    train_reg = pd.read_csv(data / "regression" / "train.csv")
    val_reg = pd.read_csv(data / "regression" / "val.csv")
    test_reg = pd.read_csv(data / "regression" / "test.csv")

    train_class = pd.read_csv(data / "classification" / "train.csv")
    val_class = pd.read_csv(data / "classification" / "val.csv")
    test_class = pd.read_csv(data / "classification" / "test.csv")

    train_combined = train_reg.merge(train_class, how="outer")
    val_combined = val_reg.merge(val_class, how="outer")
    test_combined = test_reg.merge(test_class, how="outer")

    (data / "reg-and-classification").mkdir(exist_ok=True)
    train_combined.to_csv(data / "reg-and-classification" / "train.csv", index=False)
    val_combined.to_csv(data / "reg-and-classification" / "val.csv", index=False)
    test_combined.to_csv(data / "reg-and-classification" / "test.csv", index=False)


if __name__ == "__main__":
    main()
