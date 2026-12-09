import mlflow
import mlflow.sklearn
import pandas as pd
from deltalake import DeltaTable, write_deltalake
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

gold = "data/lakehouse/gold"


def load(name):
    return DeltaTable(f"{gold}/{name}").to_pyarrow_table().to_pandas()


fact = load("fact_encounters")
patients = load("dim_patient")
diagnoses = load("dim_diagnosis")
dates = load("dim_date")

df = (
    fact.merge(patients[["patient_key", "age", "gender", "chronic_conditions"]], on="patient_key")
    .merge(diagnoses[["diagnosis_key", "icd_code"]], on="diagnosis_key")
    .merge(dates[["date_key", "month"]], left_on="admit_date_key", right_on="date_key")
)

numeric = ["length_of_stay", "total_cost", "age", "chronic_conditions", "month"]
categorical = ["department", "gender", "icd_code"]
X = df[numeric + categorical]
y = df["readmitted_30d"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

params = {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.1, "random_state": 42}
model = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical)], remainder="passthrough")),
    ("clf", GradientBoostingClassifier(**params)),
])

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("readmission_risk")

with mlflow.start_run(run_name="gradient_boosting"):
    model.fit(X_train, y_train)
    proba_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_test)
    ap = average_precision_score(y_test, proba_test)
    mlflow.log_params(params)
    mlflow.log_param("features", ",".join(numeric + categorical))
    mlflow.log_metric("auc", auc)
    mlflow.log_metric("average_precision", ap)
    mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    print("auc", round(auc, 3))
    print("average_precision", round(ap, 3))

scores = pd.DataFrame({
    "encounter_id": df["encounter_id"],
    "patient_key": df["patient_key"],
    "risk_score": model.predict_proba(X)[:, 1].round(4),
})
scores["risk_band"] = pd.cut(scores["risk_score"], bins=[-0.01, 0.08, 0.15, 1.0], labels=["Low", "Medium", "High"]).astype(str)
scores["scored_at"] = pd.Timestamp.now().isoformat()

write_deltalake(f"{gold}/readmission_scores", scores, mode="overwrite")
print("scored", len(scores))
print(scores["risk_band"].value_counts().to_string())
