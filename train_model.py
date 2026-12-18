import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Customer Churn.csv")
df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5)),
])
model.fit(X_train, y_train)

print("Test accuracy:", round(model.score(X_test, y_test), 4))
joblib.dump(model, "model.joblib")
