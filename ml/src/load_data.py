import pandas as pd

# CSV file padho. Is file me values ke beech ";" hai, "," nahi
df = pd.read_csv("ml/data/student-mat.csv", sep=";")

print("Shape (rows, columns):", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print()
print("G3 (final grade) summary:")
print(df["G3"].describe())
print()
print("Kitne students ke G3 < 10:", (df["G3"] < 10).sum())