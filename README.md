# PO Shortage Prediction

Ranks open purchase orders by the risk that they arrive after the part runs out, so planners know what to act on first.

## Results (synthetic data, time-based test split)

| Model | ROC AUC | PR AUC | Brier (lower is better) |
|---|---|---|---|
| Baseline: tightest slack first | 0.867 | 0.791 | 0.122 |
| Gradient boosting | 0.901 | 0.843 | 0.086 |

- Gradient boosting beat logistic regression on validation (PR AUC 0.860 vs 0.811).
- Slack (days of cover minus days until due) is by far the strongest signal.
- The model and the simple rule are equally precise in the top 10% of POs. The model's gain is further down the list and in better probabilities.

## Run in Databricks
1. Workspace > Import > `shortage_model.py` (it opens as a notebook).
2. Attach compute and Run all.
3. It writes three tables: `po_shortage_scores`, `po_model_metrics`, `po_feature_importance`.

## Build the Power BI page
Connect with Get data > Azure Databricks (or load the three CSV files).

Measures:

```DAX
Open POs = COUNTROWS(po_shortage_scores)
High Risk POs = CALCULATE([Open POs], po_shortage_scores[risk_band] = "High")
Parts at Risk = CALCULATE(DISTINCTCOUNT(po_shortage_scores[part_id]), po_shortage_scores[risk_band] = "High")
Expected Shortages = SUM(po_shortage_scores[shortage_prob])
```

Layout:
1. **Cards:** High Risk POs, Parts at Risk, Expected Shortages, as_of_date.
2. **Main table:** rank, part_id, po_id, supplier_id, stockout_date, promise_date, shortage_prob, lines_affected, recommended_action. Sort by rank. Colour shortage_prob with conditional formatting.
3. **Bar chart:** High Risk POs by supplier_id (top 10).
4. **Slicers:** commodity, region, risk_band.

## Limits
- All data is synthetic, so the scores show that the method works, not real-world accuracy.
- Each PO is treated on its own. Real use should net all open POs for a part against its demand (MRP).
- Overdue POs are not scored.
- Priority weights (lines affected, urgency) and risk band cut-offs are assumptions to agree with planners.
