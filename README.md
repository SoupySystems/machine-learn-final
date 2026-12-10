# Machine Learning Final

## Purpose
This repository is intended to demostrate a good data science pipeline. The project itself compares 3 different models: a dumb baseline, k-nn, and a decision tree. We used sklearn for these models.

## Project layout

```
├── main.py
├── README.md
├── requirements.txt
├── data
│   ├── processed
│   │   ├── test_clean.csv
│   │   └── train_clean.csv
│   └── raw
│       ├── sample_submission.csv
│       ├── test.csv
│       └── train.csv
├── src
│   ├── data
│   │   ├── load_data.py
│   │   ├── preprocess.py
│   │   └── split_data.py
│   ├── features
│   │   └── build_features.py
│   ├── models
│   │   ├── decisionTree_model.py
│   │   ├── dumb_model.py
│   │   ├── evaluate_model.py
│   │   ├── knn_kselection.py
│   │   ├── knn_model.py
│   │   └── train_model.py
│   └── visualization
│       ├── EDA_comparing_columns.png
│       └── eda.py
└── submission.csv
```

## Running the example

Install the dependencies and run the pipeline. You should use the versions of the dependencies as specified by the requirements file:

```bash
conda create -n machine_learning_final --file requirements.txt
conda activate machine_learning_final
python main.py
```

For running other individual python files, you may need to run it directly in ther termininal pointing to the file you want to run like this:
```bash
python -m src.models.train_model
```
I had to do this while developing.

## Project specifics

### Data cleaning
1. I dropped the `Customer ID` column because it was independent of anything I was analysing
2. I transformed columns `Last Due Date` and `Last Payment Date` into numeric values for the day of the year.
3. In `Support Calls` I replaced instances of 'none' with '0' and converted the column to numeric.
4. I dropped `Customer Status` because it caused target leakage.

### Models

#### Dumb (Baseline) Model
Nothing special here. I took the this directly from the example provided.

#### K-NN Model
I used the EDA visualization to determine which columns I should use. I selected columns based on how different the distributions or proportions where between churn and no churn groups. I found that "Payment Delay", "Support Calls", and "Total Spend" had the greatest difference in these groups. You can check it out yourself by running `eda.py` or viewing the `EDA_comparing_columns.png` picture.
The `knn-kselection.py` file finds the best k-value for the model. To develop it, I used the method I learned in DataCamp with the `GridSearchCV` and kFolds.
I also had to use a data imputer in the model pipeline because sklearn's knn model doesn't allow missing values. I found online that a median imputer would work fine.

#### Decision Tree
This was the first model I developed, and the model I used for the kaggle competition. I found that you have to convert categorical variables to numeric variables to use them in this model. Thus, I included `OneHotEncoder` and `OrdinalEncoder` to do this. I then trained the model off of all columns since it would figure out which ones it needed by itself. Based off the testing results, this is my most successful model.




## Sample output of `main.py`

```
---Loading dataset from: data/raw/train.csv
Raw dataset shape: (303124, 15)
Cleaning dataset...
Cleaned dataset shape: (303124, 13)
---Creating EDA visuals...
---Showing EDA visuals.
---Splitting data into train and validation/test sets...
---Training models...
---Evaluating on validation set...

--- Dumb Model ---
Confusion Matrix:
[[42438     0]
 [18187     0]]
Accuracy:    0.7000
Precision:   0.0000
Recall:      0.0000
Specificity: 1.0000
F1 Score:    0.0000

--- k-NN Model ---
Confusion Matrix:
[[37803  4635]
 [ 3507 14680]]
Accuracy:    0.8657
Precision:   0.7600
Recall:      0.8072
Specificity: 0.8908
F1 Score:    0.7829

--- Decision Tree Model ---
Confusion Matrix:
[[36658  5780]
 [  751 17436]]
Accuracy:    0.8923
Precision:   0.7510
Recall:      0.9587
Specificity: 0.8638
F1 Score:    0.8423
Dumb Model AUC: 0.500
k-NN Model AUC: 0.880
Decision Tree Model AUC: 0.946
Done.
```