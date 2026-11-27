import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from data_prep import load_split

K = 10  # advisor ek baar me ~10 students se mil sakta hai

X_train, X_test, y_train, y_test = load_split()


def precision_at_k(y_true, scores, k):
    """Top-k students (sabse high score wale) me se kitne sach me support class ke hain."""
    tie_break = np.random.default_rng(42).random(len(scores))   # barabar score par random order
    order = np.lexsort((tie_break, -np.asarray(scores)))        # high score pehle
    return np.asarray(y_true)[order[:k]].mean()


print(f"Base rate (random chunne par expected P@K): {y_test.mean():.3f}\n")

# ---- Level 0 baseline: sabko same score (majority class) ----
scores0 = np.full(len(y_test), y_train.mean())
print(f"Level 0 (majority)     P@{K} = {precision_at_k(y_test, scores0, K):.2f}")

# ---- Level 1 baseline: previous failures hai ya nahi, uske group ka rate ----
group_train = (X_train["failures"] > 0).astype(int)
rate = y_train.groupby(group_train).mean()
scores1 = (X_test["failures"] > 0).astype(int).map(rate).values
print(f"Level 1 (by failures)  P@{K} = {precision_at_k(y_test, scores1, K):.2f}")

# ---- Logistic Regression ----
num_cols = X_train.select_dtypes("number").columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),                       # numbers ko same scale par
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols), # text ko 0/1 columns me
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

scores = model.predict_proba(X_test)[:, 1]   # support score (0 se 1)
pred = model.predict(X_test)
print(f"Logistic Regression    P@{K} = {precision_at_k(y_test, scores, K):.2f}"
      f" | precision = {precision_score(y_test, pred):.2f}"
      f" | recall = {recall_score(y_test, pred):.2f}")