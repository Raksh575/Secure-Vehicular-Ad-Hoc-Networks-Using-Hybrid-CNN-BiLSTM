import pandas as pd

path = r"D:\OneDrive\Documents\Final Year Project\final data set .csv"

df = pd.read_csv(path)

print("SHAPE:")
print(df.shape)

print("\nCOLUMNS:")
print(df.columns.tolist())

print("\nATTACK DISTRIBUTION:")
print(df["attack"].value_counts())

print("\nFIRST 20 ROWS:")
print(df.head(20).to_string())