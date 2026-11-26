import pandas as pd

df = pd.read_csv("ml/data/student-mat.csv", sep=";")

# Alag-alag thresholds par kitne % students "support" wale banenge
for t in [8, 10, 12]:
    share = (df["G3"] < t).mean()
    print(f"G3 < {t}: {share:.1%} students")

print("Students with G3 = 0:", (df["G3"] == 0).sum())