import pandas as pd
from sklearn.model_selection import train_test_split

THRESHOLD = 10  # G3 < 10 matlab "support se fayda ho sakta hai"


def load_split():
    df = pd.read_csv("ml/data/student-mat.csv", sep=";")

    # Target: 1 = support class, 0 = no immediate support indicator
    y = (df["G3"] < THRESHOLD).astype(int)

    # Input: G1, G2, G3 hata do (ye final answer ke bahut kareeb hain)
    X = df.drop(columns=["G1", "G2", "G3"])

    # 80% train, 20% test
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_split()
    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("Input columns:", X_train.shape[1])
    print("Support share in train:", round(y_train.mean(), 3))
    print("Support share in test:", round(y_test.mean(), 3))