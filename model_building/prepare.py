from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from model_building.register import register_dataset

FEATURES = ['Age', 'CityTier', 'Occupation', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']
TARGET = "ProdTaken"
CATEGORICAL = ['Occupation', 'MaritalStatus', 'Designation']

def prepare_data():
    customers = register_dataset()
    # Normalize labels without relying on the purchase outcome.
    customers["Gender"] = customers["Gender"].replace({"Fe Male": "Female"})
    for col in CATEGORICAL:
        customers[col] = customers[col].str.strip()
    customers = customers.drop_duplicates()
    predictors = customers.loc[:, FEATURES]
    labels = customers[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        predictors, labels, test_size=0.20, stratify=labels, random_state=42
    )
    Path("splits").mkdir(exist_ok=True)
    for filename, frame in {"Xtrain": X_train, "Xtest": X_test,
                            "ytrain": y_train, "ytest": y_test}.items():
        frame.to_csv(f"splits/{filename}.csv", index=False)
    print(f"Training: {len(X_train):,}; holdout: {len(X_test):,}")
    print(f"Positive shares: train={y_train.mean():.3%}, test={y_test.mean():.3%}")
    print("Retained predictors:", ", ".join(FEATURES))

if __name__ == "__main__":
    prepare_data()
