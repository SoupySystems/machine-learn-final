import os
import pandas as pd
from sklearn.model_selection import train_test_split
from .load_data import load_dataset


    # def split_dataset(
    #     df: pd.DataFrame,
    #     train_frac: float = 0.6,
    #     val_frac: float = 0.2,
    #     test_frac: float = 0.2,
    #     seed: int = 123,
    # ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    #     """Split the DataFrame into train, validation and test sets."""
    #     if not abs(train_frac + val_frac + test_frac - 1.0) < 1e-8:
    #         raise ValueError("Fractions must sum to 1.0")

    #     train_df, temp_df = train_test_split(
    #         df, train_size=train_frac, random_state=seed, stratify=df["Churn"]
    #     )
    #     val_size = val_frac / (val_frac + test_frac)
    #     val_df, test_df = train_test_split(
    #         temp_df, test_size=1 - val_size, random_state=seed, stratify=temp_df["Churn"]
    #     )

    #     return train_df, val_df, test_df

def split_data(df: pd.DataFrame):
    """Split dataframe into train/validation/test sets."""
    print("---Splitting data into train and validation/test sets...") 
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=123, stratify=y
    )
    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    cleaned_path = "data/processed/card_transdata_clean.csv"
    df = load_dataset(cleaned_path)

    X_train, X_val, y_train, y_val = split_data(df)

    # os.makedirs("data/processed", exist_ok=True)
    # train.to_csv("data/processed/card_transdata_train.csv", index=False)
    # val.to_csv("data/processed/card_transdata_validation.csv", index=False)
    # test.to_csv("data/processed/card_transdata_test.csv", index=False)

    print("Train, validation, and test sets have been saved to data/processed/")
