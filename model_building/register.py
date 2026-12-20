import pandas as pd
from pathlib import Path

EXPECTED = ['CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 'Occupation', 'Gender', 'NumberOfPersonVisiting', 'NumberOfFollowups', 'ProductPitched', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'PitchSatisfactionScore', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']

def register_dataset(csv_file=Path("data/tourism.csv")):
    customers = pd.read_csv(csv_file)
    absent = set(EXPECTED).difference(customers.columns)
    unexpected = set(customers.columns).difference(EXPECTED + ["Unnamed: 0"])
    if absent or unexpected:
        raise ValueError(f"Schema mismatch: missing={sorted(absent)}, unexpected={sorted(unexpected)}")
    if customers["CustomerID"].isna().any() or not customers["CustomerID"].is_unique:
        raise ValueError("Customer identifiers must be non-null and unique.")
    if set(customers["ProdTaken"].unique()) != {0, 1}:
        raise ValueError("Purchase indicator must contain both binary classes.")
    print(f"Validated {len(customers):,} customers and {len(EXPECTED)} expected fields.")
    print("Missing values:", int(customers.isna().sum().sum()))
    print("Exact duplicates:", int(customers.duplicated().sum()))
    print(customers["ProdTaken"].value_counts().rename("Customers").to_string())
    return customers

if __name__ == "__main__":
    register_dataset()
