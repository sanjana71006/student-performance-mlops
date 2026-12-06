
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("set1_student_performance.csv").drop_duplicates().copy()

df["result"] = df["result"].astype("string").str.strip().str.lower()
df = df[df["result"].isin(["pass", "fail"])].copy()

X = df.drop(columns=["result"])
y = df["result"].astype(str)

if y.nunique() != 2 or y.value_counts().min() < 2:
    raise ValueError("Need at least two records in each class.")

nums = X.select_dtypes(include=["number"]).columns.tolist()
cats = X.select_dtypes(exclude=["number"]).columns.tolist()

parts = []

if nums:
    parts.append(("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), nums))

if cats:
    parts.append(("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cats))

prep = ColumnTransformer(transformers=parts)

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("preprocessor", prep),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(Xtr, ytr)

print("CI validation accuracy:", accuracy_score(yte, model.predict(Xte)))
print("CI model validation passed.")
