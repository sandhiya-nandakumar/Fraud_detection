import pandas as pd

input_file = "data/creditcard.csv"
output_file = "data/creditcard_unlabelled.csv"

df = pd.read_csv(input_file)

if "Class" in df.columns:
    df.drop(columns=["Class"]).to_csv(output_file, index=False)
    print("Created:", output_file)
else:
    print("Class column not found.")