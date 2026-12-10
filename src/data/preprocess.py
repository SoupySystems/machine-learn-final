import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("---Cleaning dataset...")
    temp=df.copy()

    """Dropping CustomerID column as it is not needed for analysis."""
    temp=temp.drop(columns=["CustomerID"])

    """Converting date columns to datetime."""
    temp['Last Due Date']=pd.to_datetime(temp['Last Due Date'], errors='coerce', format='%m-%d')
    temp['Last Payment Date']=pd.to_datetime(temp['Last Payment Date'], errors='coerce', format='%m-%d')
    
    """Converting datetime to numeric: day of the year."""
    temp['Last Payment Date'] = temp['Last Payment Date'].dt.day_of_year
    temp['Last Due Date'] = temp['Last Due Date'].dt.day_of_year

    """Converting Support Calls to numeric."""
    temp = temp.replace("none", 0)
    temp['Support Calls'] = pd.to_numeric(temp['Support Calls'], errors='coerce')

    """Recalculating Payment Delay to fill missing values."""
    temp['Payment Delay'] = (temp['Last Payment Date'] - temp['Last Due Date'])

    """Dropping Customer Status because it causes target leakage."""
    temp=temp.drop(columns=["Customer Status"])

    return temp


if __name__ == "__main__":
    # Load the raw dataset
    raw = load_dataset("data/raw/card_transdata.csv")
    # Clean the dataset
    cleaned = clean_dataset(raw)
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/processed/card_transdata_clean.csv"
    cleaned.to_csv(processed_path, index=False)
    print(f"Cleaned data saved to {processed_path}")
