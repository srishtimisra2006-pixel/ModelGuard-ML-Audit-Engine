from __future__ import annotations

import hashlib
import io
import json
import platform
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TEST_SIZE = 0.20


def _json_safe(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
    out = out.replace({"?": pd.NA, "NA": pd.NA, "N/A": pd.NA, "null": pd.NA, "NULL": pd.NA, "None": pd.NA})
    out = out.dropna(axis=1, how="all")
    return out


def validate_dataset(df: pd.DataFrame, target: str) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    if df is None or df.empty:
        issues.append("The dataset is empty.")
        return {"valid": False, "issues": issues, "warnings": warnings}
    if target not in df.columns:
        issues.append(f"Target column '{target}' does not exist.")
        return {"valid": False, "issues": issues, "warnings": warnings}
    missing_target = int(df[target].isna().sum())
    if missing_target:
        warnings.append(f"{missing_target} target value(s) are missing and will be excluded from model evaluation.")
    classes = int(df[target].nunique(dropna=True))
    if classes < 2:
        issues.append("The target must contain at least two valid classes.")
    if classes > 50:
        warnings.append("The target has more than 50 unique values; classification may not be appropriate.")
    dup = int(df.duplicated().sum())
    if dup:
        warnings.append(f"{dup} duplicate row(s) detected.")
    miss_pct = float(df.isna().sum().sum() / max(df.size, 1) * 100)
    if miss_pct >= 30:
        warnings.append(f"{miss_pct:.1f}% of dataset cells are missing.")
    constant = [c for c in df.columns if c != target and df[c].nunique(dropna=True) <= 1]
    if constant:
        warnings.append(f"Constant feature(s): {', '.join(constant[:8])}{'...' if len(constant) > 8 else ''}.")
    dist = df[target].value_counts(normalize=True, dropna=True)
    if not dist.empty and float(dist.max()) >= 0.90:
        warnings.append(f"Target imbalance is high: largest class is {float(dist.max())*100:.1f}% of valid targets.")
    return {"valid": not issues, "issues": issues, "warnings": warnings}


def dataset_profile(df: pd.DataFrame, target: str) -> dict[str, Any]:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": len(numeric),
        "categorical_columns": len(categorical),
        "missing_cells": missing,
        "duplicate_rows": duplicates,
        "target": target,
        "target_classes": int(df[target].nunique(dropna=True)) if target in df else 0,
    }


def data_quality(df: pd.DataFrame, target: str) -> dict[str, Any]:
    missing = df.isna().sum().sort_values(ascending=False)
    missing_table = pd.DataFrame({
        "feature": missing.index,
        "missing": missing.values,
        "missing_pct": (missing.values / max(len(df), 1) * 100).round(3),
    })
    missing_table = missing_table[missing_table["missing"] > 0]
    numeric = df.select_dtypes(include=np.number)
    outliers = []
    for col in numeric.columns:
        if col == target:
            continue
        s = numeric[col].dropna()
        if len(s) < 5 or s.nunique() < 2:
            continue
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        if iqr == 0:
            count = int(((s != s.median())).sum())
        else:
            count = int(((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum())
        outliers.append({"feature": col, "outliers": count, "outlier_pct": round(count/max(len(s),1)*100, 3)})
    risks = []
    for col in df.columns:
        if col == target:
            continue
        nunique = int(df[col].nunique(dropna=True))
        miss_pct = float(df[col].isna().mean()*100)
        if miss_pct >= 30:
            risks.append({"feature": col, "risk": "High Missingness", "detail": f"{miss_pct:.1f}% missing"})
        if nunique <= 1:
            risks.append({"feature": col, "risk": "Constant Feature", "detail": "Only one valid unique value"})
        if len(df) > 10 and nunique / len(df) >= .95:
            risks.append({"feature": col, "risk": "ID-like Feature", "detail": "Very high uniqueness"})
        if nunique > 50 and not pd.api.types.is_numeric_dtype(df[col]):
            risks.append({"feature": col, "risk": "High Cardinality", "detail": f"{nunique} categories"})
    corr = []
    if len(numeric.columns) >= 2:
        cm = numeric.drop(columns=[target], errors="ignore").corr(numeric_only=True)
        cols = cm.columns.tolist()
        for i, a in enumerate(cols):
            for b in cols[i+1:]:
                value = cm.loc[a, b]
                if pd.notna(value) and abs(value) >= .80:
                    corr.append({"feature_a": a, "feature_b": b, "correlation": round(float(value), 4)})
    total = max(df.size, 1)
    miss_ratio = missing.sum()/total
    dup_ratio = df.duplicated().sum()/max(len(df),1)
    constant_count = sum(df[c].nunique(dropna=True) <= 1 for c in df.columns if c != target)
    score = 100 - min(miss_ratio*100, 40) - min(dup_ratio*100, 20) - min(constant_count*2, 15)
    score = round(max(0, score), 1)
    target_dist = df[target].value_counts(dropna=True).reset_index()
    target_dist.columns = ["class", "count"]
    target_dist["percentage"] = (target_dist["count"] / max(target_dist["count"].sum(),1)*100).round(2)
    return {
        "audit_score": score,
        "missing_table": _df_records(missing_table),
        "outliers": outliers,
        "feature_risks": risks,
        "strong_correlations": corr,
        "target_distribution": _df_records(target_dist),
    }


def _make_model(X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocessor", pre), ("classifier", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE))])


def model_evaluation(df: pd.DataFrame, target: str) -> dict[str, Any]:
    work = df.dropna(subset=[target]).copy()
    y = work[target]
    if y.nunique() < 2:
        return {"status": "skipped", "reason": "The target does not contain at least two classes."}
    if y.nunique() > 50:
        return {"status": "skipped", "reason": "Target has too many unique values for the classification baseline."}
    X = work.drop(columns=[target])
    counts = y.value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify)
        model = _make_model(X_train)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        labels = list(model.named_steps["classifier"].classes_)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
        }
        auc = None
        try:
            proba = model.predict_proba(X_test)
            if len(labels) == 2:
                auc = float(roc_auc_score(y_test, proba[:,1]))
            else:
                auc = float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted", labels=labels))
            metrics["roc_auc"] = round(auc, 4)
        except Exception:
            metrics["roc_auc"] = None
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        class_rows = []
        for key, val in report.items():
            if key in {"accuracy", "macro avg", "weighted avg", "samples avg"}:
                continue
            if isinstance(val, dict):
                class_rows.append({"class": str(key), "precision": round(float(val["precision"]),4), "recall": round(float(val["recall"]),4), "f1": round(float(val["f1-score"]),4), "support": int(val["support"])})
        matrix = confusion_matrix(y_test, pred, labels=labels).tolist()
        return {
            "status": "completed",
            "metrics": metrics,
            "classes": [str(x) for x in labels],
            "confusion_matrix": matrix,
            "class_metrics": class_rows,
            "test_rows": int(len(y_test)),
            "train_rows": int(len(y_train)),
            "model": "Logistic Regression",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        }
    except Exception as exc:
        return {"status": "failed", "reason": f"Baseline model could not be evaluated safely: {exc}"}


def leakage_screen(df: pd.DataFrame, target: str) -> dict[str, Any]:
    findings = []
    target_norm = target.lower().replace("_", " ")
    for col in df.columns:
        if col == target:
            continue
        name = col.lower().replace("_", " ")
        tokens = [t for t in target_norm.split() if len(t) >= 4]
        if tokens and any(t in name for t in tokens):
            findings.append({"feature": col, "risk": "Review", "reason": "Feature name overlaps the target name; verify prediction-time availability."})
        nunique = df[col].nunique(dropna=True)
        if len(df) > 20 and nunique / max(len(df),1) > .98:
            findings.append({"feature": col, "risk": "Review", "reason": "Very high uniqueness may indicate an identifier or post-event field."})
    # Numeric target correlation is a screening signal only.
    if pd.api.types.is_numeric_dtype(df[target]):
        for col in df.select_dtypes(include=np.number).columns:
            if col == target:
                continue
            pair = df[[col,target]].dropna()
            if len(pair) >= 10 and pair[col].nunique() > 1 and pair[target].nunique() > 1:
                corr = pair[col].corr(pair[target])
                if pd.notna(corr) and abs(corr) >= .80:
                    findings.append({"feature": col, "risk": "Potential", "reason": f"Absolute Pearson correlation with target is {abs(corr):.2f}. Correlation is a screening signal, not proof of leakage."})
    # Deduplicate by feature, keep strongest first.
    seen = set(); unique = []
    for item in findings:
        if item["feature"] not in seen:
            unique.append(item); seen.add(item["feature"])
    return {"count": len(unique), "findings": unique}


def fairness_screen(df: pd.DataFrame, target: str, group: str | None) -> dict[str, Any]:
    if not group or group not in df.columns or group == target:
        return {"status": "not_evaluated", "reason": "Select a non-target group column to run the fairness screen."}
    work = df.dropna(subset=[target, group]).copy()
    if work[group].nunique() < 2 or work[group].nunique() > 20:
        return {"status": "skipped", "reason": "Group column must contain between 2 and 20 groups."}
    counts = work[target].value_counts()
    stratify = work[target] if counts.min() >= 2 else None
    try:
        X = work.drop(columns=[target, group]); y = work[target]; g = work[group]
        Xtr, Xte, ytr, yte, gtr, gte = train_test_split(X,y,g,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=stratify)
        model = _make_model(Xtr); model.fit(Xtr,ytr); pred=model.predict(Xte)
        rows=[]
        for value in sorted(gte.dropna().unique(), key=lambda x:str(x)):
            mask = gte == value
            if int(mask.sum()) < 2: continue
            rows.append({"group": str(value), "samples": int(mask.sum()), "accuracy": round(float(accuracy_score(yte[mask],pred[mask])),4), "precision": round(float(precision_score(yte[mask],pred[mask],average="weighted",zero_division=0)),4), "recall": round(float(recall_score(yte[mask],pred[mask],average="weighted",zero_division=0)),4), "f1": round(float(f1_score(yte[mask],pred[mask],average="weighted",zero_division=0)),4)})
        if len(rows) < 2: return {"status":"skipped","reason":"Not enough groups with at least two test observations."}
        gaps={m: round(max(r[m] for r in rows)-min(r[m] for r in rows),4) for m in ["accuracy","precision","recall","f1"]}
        max_gap=max(gaps.values())
        return {"status":"completed","group_column":group,"groups":rows,"gaps":gaps,"max_gap":max_gap,"threshold":0.20}
    except Exception as exc:
        return {"status":"failed","reason":f"Fairness screening could not be completed safely: {exc}"}


def reproducibility() -> dict[str, Any]:
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__, "random_state": RANDOM_STATE, "test_size": TEST_SIZE, "model": "Logistic Regression", "timestamp_utc": datetime.now(timezone.utc).isoformat()}


def build_findings(validation, quality, model, leakage, fairness):
    findings=[]
    if validation["issues"]:
        for x in validation["issues"]: findings.append({"category":"Validation","severity":"Potential Risk","finding":x,"recommendation":"Fix the dataset issue before running a production model."})
    for x in validation["warnings"]:
        findings.append({"category":"Validation","severity":"Review","finding":x,"recommendation":"Inspect the warning and decide whether remediation is required."})
    if quality["audit_score"] < 80:
        findings.append({"category":"Data Quality","severity":"Review","finding":f"Data quality score is {quality['audit_score']}/100.","recommendation":"Review missingness, duplicates and feature risks."})
    for x in leakage["findings"]:
        findings.append({"category":"Data Leakage","severity":"Review" if x["risk"]=="Review" else "Potential Risk","finding":f"{x['feature']}: {x['reason']}","recommendation":"Confirm the feature is available before prediction time."})
    if model.get("status")=="completed":
        for metric in ["accuracy","precision","recall","f1"]:
            v=model["metrics"].get(metric)
            if v is not None and v < .70:
                findings.append({"category":"Model Performance","severity":"Review","finding":f"{metric.upper()} is {v:.3f}, below the 0.70 screening threshold.","recommendation":"Review feature quality, class balance, model choice and evaluation strategy."})
    if fairness.get("status")=="completed" and fairness.get("max_gap",0)>=.20:
        findings.append({"category":"Fairness","severity":"Review","finding":f"Maximum group-performance gap is {fairness['max_gap']:.3f}.","recommendation":"Inspect group sizes, representation and model behaviour."})
    if not findings:
        findings.append({"category":"Overall","severity":"Low","finding":"No major screening findings were generated.","recommendation":"Continue with deeper validation before deployment."})
    return findings


def overall_score(quality, model, leakage, fairness, findings):
    score=float(quality["audit_score"])
    if model.get("status")=="completed":
        vals=[v for k,v in model["metrics"].items() if k in {"accuracy","precision","recall","f1"} and v is not None]
        if vals: score = score*.60 + float(np.mean(vals))*100*.40
    score -= min(leakage["count"]*5,20)
    if fairness.get("status")=="completed": score -= min(float(fairness.get("max_gap",0))*30,15)
    score -= min(sum(1 for f in findings if f["severity"]=="Potential Risk")*5,15)
    return int(round(max(0,min(100,score))))


def run_audit(df: pd.DataFrame, target: str, group: str | None = None, dataset_name: str = "dataset.csv") -> dict[str, Any]:
    df=clean_dataframe(df)
    validation=validate_dataset(df,target)
    profile=dataset_profile(df,target) if target in df.columns else {"rows":len(df),"columns":len(df.columns),"target":target}
    if not validation["valid"]:
        return {"audit_id":str(uuid.uuid4()),"dataset_name":dataset_name,"target":target,"validation":validation,"profile":profile,"status":"failed","error":"Dataset validation failed."}
    quality=data_quality(df,target)
    model=model_evaluation(df,target)
    leakage=leakage_screen(df,target)
    fairness=fairness_screen(df,target,group)
    findings=build_findings(validation,quality,model,leakage,fairness)
    score=overall_score(quality,model,leakage,fairness,findings)
    status="Low Risk" if score>=80 else "Review" if score>=60 else "Potential Risk"
    return {"audit_id":str(uuid.uuid4()),"dataset_name":dataset_name,"target":target,"status":"completed","overall_status":status,"overall_score":score,"validation":validation,"profile":profile,"quality":quality,"model":model,"leakage":leakage,"fairness":fairness,"reproducibility":reproducibility(),"findings":findings}


def dataframe_from_upload(content: bytes, filename: str) -> pd.DataFrame:
    suffix=filename.lower().rsplit('.',1)[-1] if '.' in filename else 'csv'
    if suffix=='csv': return pd.read_csv(io.BytesIO(content))
    if suffix in {'xlsx','xls'}: return pd.read_excel(io.BytesIO(content))
    raise ValueError('Only CSV, XLSX and XLS files are supported.')
