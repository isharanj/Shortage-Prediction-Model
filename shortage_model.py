# Databricks notebook source
# MAGIC %md
# MAGIC # PO Shortage Prediction
# MAGIC **Question:** which open POs due in the next 28 days are likely to arrive after the part runs out?
# MAGIC
# MAGIC Data here is **synthetic**. Replace section 1 with your PO, inventory and demand tables.

# COMMAND ----------

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
HORIZON = 28
AS_OF = pd.Timestamp("2026-12-07")
rng = np.random.default_rng(SEED)

# COMMAND ----------

# MAGIC %md ## 1. Synthetic data

# COMMAND ----------

n_sup, n_part, n_po = 40, 600, 30000

suppliers = pd.DataFrame({
    "supplier_id": [f"S{i:03d}" for i in range(n_sup)],
    "region": rng.choice(["Domestic", "Nearshore", "Overseas"], n_sup, p=[.5, .2, .3]),
    "weakness": rng.normal(0, 1, n_sup),  # hidden driver, never given to the model
})
parts = pd.DataFrame({
    "part_id": [f"P{i:04d}" for i in range(n_part)],
    "supplier_id": rng.choice(suppliers.supplier_id, n_part),
    "commodity": rng.choice(["Electronics", "Castings", "Fasteners", "Plastics", "Harness"], n_part),
    "lines_affected": rng.integers(1, 6, n_part),
    "daily_demand": rng.integers(5, 200, n_part),
})

po = parts.sample(n_po, replace=True, random_state=SEED).reset_index(drop=True)
po = po.merge(suppliers, on="supplier_id")
po["po_id"] = [f"PO{i:06d}" for i in range(n_po)]
base_lt = po.region.map({"Domestic": 14, "Nearshore": 28, "Overseas": 56})
po["lead_time_days"] = (base_lt * rng.uniform(.7, 1.4, n_po)).round().astype(int)
po["promise_date"] = AS_OF + pd.to_timedelta(rng.integers(-720, HORIZON + 1, n_po), unit="D")
po["order_date"] = po.promise_date - pd.to_timedelta(po.lead_time_days, unit="D")
po["order_qty"] = (po.daily_demand * rng.uniform(5, 30, n_po)).round().astype(int)
po["reschedule_count"] = rng.poisson(np.exp(-1.2 + .5 * po.weakness))
po["supplier_confirmed"] = (rng.random(n_po) < 1 / (1 + np.exp(-(1.5 - .8 * po.weakness)))).astype(int)

logit = (-1.7 + .9 * po.weakness + .55 * po.reschedule_count - .9 * po.supplier_confirmed
         + .7 * (po.region == "Overseas") + .5 * (po.commodity == "Electronics")
         + .4 * po.promise_date.dt.month.isin([11, 12, 1]))
is_late = rng.random(n_po) < 1 / (1 + np.exp(-logit))
delay = np.where(is_late, np.ceil(rng.gamma(2, 5, n_po)), -rng.integers(0, 4, n_po))
po["receipt_date"] = po.promise_date + pd.to_timedelta(delay, unit="D")

# Snapshot = the day a planner looks at the PO, 0-28 days before it is due.
po["snapshot_date"] = po.promise_date - pd.to_timedelta(rng.integers(0, HORIZON + 1, n_po), unit="D")
po.loc[po.promise_date >= AS_OF, "snapshot_date"] = AS_OF
po["days_to_due"] = (po.promise_date - po.snapshot_date).dt.days
# Days of stock on hand at snapshot (excluding this PO)
po["days_of_cover"] = np.maximum(0, po.days_to_due + rng.normal(5, 7, n_po)).round()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Features and label
# MAGIC - **Label:** shortage = the PO arrives after stock runs out.
# MAGIC - **No leakage:** supplier history counts only POs received *before* the snapshot date.

# COMMAND ----------

po["slack_days"] = po.days_of_cover - po.days_to_due
po["late"] = (po.receipt_date > po.promise_date).astype(int)
po["shortage"] = ((po.receipt_date - po.snapshot_date).dt.days > po.days_of_cover).astype(int)

def add_supplier_history(df, window=180):
    df = df.copy()
    df["sup_late_rate"], df["sup_receipts"] = np.nan, 0
    for _, g in df.groupby("supplier_id"):
        h = g[g.receipt_date < AS_OF].sort_values("receipt_date")
        dates = h.receipt_date.values
        cum = np.concatenate([[0], h.late.cumsum().values])
        hi = np.searchsorted(dates, g.snapshot_date.values, side="left")
        lo = np.searchsorted(dates, (g.snapshot_date - pd.Timedelta(days=window)).values, side="left")
        n = hi - lo
        df.loc[g.index, "sup_receipts"] = n
        df.loc[g.index, "sup_late_rate"] = np.where(n > 0, (cum[hi] - cum[lo]) / np.maximum(n, 1), np.nan)
    df["sup_late_rate"] = df.sup_late_rate.fillna(0.25)
    return df

po = add_supplier_history(po)
po["qty_vs_demand"] = po.order_qty / po.daily_demand

NUM = ["days_to_due", "days_of_cover", "slack_days", "lead_time_days", "qty_vs_demand",
       "reschedule_count", "supplier_confirmed", "sup_late_rate", "sup_receipts"]
CAT = ["region", "commodity"]
FEATURES = NUM + CAT

# COMMAND ----------

# MAGIC %md ## 3. Train, validate and test (split by time)

# COMMAND ----------

# Keep only POs still open on their snapshot date. Training uses only outcomes already known.
open_at_snap = po.receipt_date > po.snapshot_date
known = po[(po.promise_date < AS_OF) & (po.receipt_date < AS_OF) & open_at_snap]
valid_start, test_start = AS_OF - pd.Timedelta(days=270), AS_OF - pd.Timedelta(days=150)
train = known[known.receipt_date < valid_start]
valid = known[(known.snapshot_date >= valid_start) & (known.receipt_date < test_start)]
test = known[known.snapshot_date >= test_start]

def preprocess():
    return ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)],
                             sparse_threshold=0)

models = {
    "logistic_regression": make_pipeline(preprocess(), LogisticRegression(max_iter=2000)),
    "gradient_boosting": make_pipeline(preprocess(), HistGradientBoostingClassifier(
        max_depth=3, learning_rate=.05, max_iter=250, random_state=SEED)),
}

def evaluate(name, y, p, k=0.10):
    top = np.argsort(-p)[: int(len(p) * k)]
    return {"model": name, "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "precision_top10pct": y.values[top].mean(),
            "recall_top10pct": y.values[top].sum() / y.sum()}

val_rows = []
for name, m in models.items():
    m.fit(train[FEATURES], train.shortage)
    val_rows.append(evaluate(name, valid.shortage, m.predict_proba(valid[FEATURES])[:, 1]))
val_results = pd.DataFrame(val_rows)
best_name = val_results.sort_values("pr_auc", ascending=False).model.iloc[0]
best = models[best_name]

# Baseline a planner could do in Excel: tightest slack first
baseline = 1 / (1 + np.exp(test.slack_days / 5))
test_results = pd.DataFrame([
    evaluate("baseline_slack_only", test.shortage, baseline.values),
    evaluate(best_name, test.shortage, best.predict_proba(test[FEATURES])[:, 1]),
])
print("Validation\n", val_results.round(3).to_string(index=False))
print("\nTest\n", test_results.round(3).to_string(index=False))
print(f"\nRows train/valid/test: {len(train)}/{len(valid)}/{len(test)}; test shortage rate {test.shortage.mean():.1%}")

# COMMAND ----------

imp = permutation_importance(best, test[FEATURES], test.shortage, scoring="average_precision",
                             n_repeats=5, random_state=SEED)
importance = pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean}) \
    .sort_values("importance", ascending=False)
print(importance.round(3).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Score open POs and rank
# MAGIC Priority score = shortage probability x lines affected x urgency.
# MAGIC Overdue POs are already late, so they are not scored here; chase them from your past-due report.

# COMMAND ----------

open_po = po[(po.promise_date >= AS_OF) & (po.receipt_date >= AS_OF)].copy()
open_po["shortage_prob"] = best.predict_proba(open_po[FEATURES])[:, 1]
open_po = open_po[open_po.days_of_cover <= HORIZON].copy()  # runs out within the horizon
urgency = 1 / (1 + open_po.days_of_cover / 14)
open_po["priority_score"] = (100 * open_po.shortage_prob * open_po.lines_affected / 5 * urgency).round(1)
open_po["risk_band"] = pd.cut(open_po.shortage_prob, [-.01, .3, .6, 1], labels=["Low", "Medium", "High"]).astype(str)
open_po["stockout_date"] = AS_OF + pd.to_timedelta(open_po.days_of_cover, unit="D")

def action(r):
    if r.risk_band == "Low": return "Monitor"
    if r.supplier_confirmed == 0: return "Get supplier confirmation"
    if r.days_of_cover <= 7: return "Expedite / premium freight"
    return "Escalate with supplier, check alternates"

open_po["recommended_action"] = open_po.apply(action, axis=1)
open_po = open_po.sort_values("priority_score", ascending=False)
open_po["rank"] = range(1, len(open_po) + 1)
open_po["as_of_date"] = AS_OF

scores = open_po[["as_of_date", "rank", "po_id", "part_id", "supplier_id", "region", "commodity",
                  "promise_date", "stockout_date", "days_of_cover", "lines_affected",
                  "reschedule_count", "supplier_confirmed", "sup_late_rate",
                  "shortage_prob", "risk_band", "priority_score", "recommended_action"]]
metrics = pd.concat([val_results.assign(split="validation"), test_results.assign(split="test")])
print(scores.head(10).to_string(index=False))
print(scores.risk_band.value_counts())

# COMMAND ----------

# MAGIC %md ## 5. Save for Power BI

# COMMAND ----------

outputs = {"po_shortage_scores": scores, "po_model_metrics": metrics, "po_feature_importance": importance}
if "spark" in globals():  # Databricks: Delta tables
    for name, df in outputs.items():
        spark.createDataFrame(df).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(name)
else:  # local: CSV files
    for name, df in outputs.items():
        df.to_csv(f"{name}.csv", index=False)
