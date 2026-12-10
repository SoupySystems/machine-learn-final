import math
from matplotlib.ticker import PercentFormatter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_eda(df: pd.DataFrame) -> None:
  print("---Creating EDA visuals...")
  # Select only numeric columns (exclude your target if it's numeric)

  # def plot_eda2(df: pd.DataFrame)-> None:
  num_cols = df.select_dtypes(include="number").columns #selecting columns based on data type
  cat_cols = df.select_dtypes(include="object").columns
  num_cols=num_cols.drop("Churn")

  # Set up the subplot grid
  n_cols = 4
  n_rows = math.ceil((len(num_cols) + len(cat_cols)) / n_cols)
  fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
  axes = axes.flatten()

  for i, col in enumerate(num_cols):
    sns.boxplot(y=df[col], ax=axes[i], hue=df["Churn"])
    axes[i].set_title(col)

  offset = len(num_cols)

  for i, col in enumerate(cat_cols):
      # sns.countplot(y=df[col], ax=axes[i+offset], hue=df["Churn"])
      sns.histplot(
          data=df,
          y=df[col],
          hue="Churn",
          multiple="fill",
          shrink=0.8,
          ax=axes[i+offset]
      )
      axes[i+offset].xaxis.set_major_formatter(PercentFormatter(1))
      axes[i+offset].set_xlabel("Percentage")
      axes[i+offset].set_title(col)

  # Hide any unused subplot boxes
  for j in range(i + 1 + offset, len(axes)):
    axes[j].set_visible(False)

  plt.tight_layout()
  print("---Showing EDA visuals.")
  plt.show()

##no data gained
# Last Due Date
##little data gained
# Tenure
# Usage Frequency
# 

## good columns to with significant difference between churn and non-churn:
# ~ :similar
# >:more difference than
# Payment Delay ~> Age
# Support Calls *(amazing)
# Total Spend
# Last Interaction (ish)
# Last Payment Date (ish)
# Gender (ish)
# Contract Length

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    clean_df = load_dataset("data/processed/train_clean.csv")
    plot_eda(clean_df)