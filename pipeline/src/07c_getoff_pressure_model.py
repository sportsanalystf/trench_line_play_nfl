# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: PySpark 4.2.0
#     language: python
#     name: pyspark-4.2.0
# ---

# %% [markdown]
# # 07c · Does faster get-off translate to pressure?
# **DS 5110 — Trench Play**
#
# We test whether observed NFL get-off time adds information about pressure generation beyond pre-snap game context. This is a retrospective association, not a pre-snap forecast or causal estimate. All models use identical snaps and the existing player-grouped splits. Run notebook 05 first if the processed tables do not exist.

# %%
import sys, json, os
from pathlib import Path
root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.py").exists()), None)
if root is None:
    raise FileNotFoundError("Place this notebook inside the ds5110-trench-play project.")
sys.path.insert(0, str(root))
shared = Path("/standard/ds7200-apt4c/DS5110_Fall26_Group3/processed")
if shared.is_dir():
    os.environ.setdefault("BDB_PROCESSED_DIR", str(shared))
import config as C
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array
# Small held-out prediction arrays only; no additional sklearn dependency.
def roc_auc_score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ranks = pd.Series(p).rank(method="average").to_numpy()
    n = int(y.sum()); m = len(y)-n
    return (ranks[y == 1].sum()-n*(n+1)/2)/(n*m)

def average_precision_score(y, p):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    g = d.groupby("p", sort=True).y.agg(["sum", "count"]).iloc[::-1]
    return float((g["sum"] / g["sum"].sum() * g["sum"].cumsum() / g["count"].cumsum()).sum())

def brier_score_loss(y, p):
    return float(np.mean((np.asarray(y)-np.asarray(p))**2))
from IPython.display import display
spark = C.get_spark("07c_getoff_pressure")
FS = json.loads((C.OUTPUT_DIR / "feature_sets.json").read_text())
KEY = ["game_id", "play_id", "nfl_id"]
CAT, NUM = FS["context_cat"], FS["context_num"]
OUT = C.TABLE_DIR
FIG = C.FIG_DIR

# %% [markdown]
# ## 1. Join the two task tables
# Both tables are built from the same DL pass-rush population in notebook 05. Check uniqueness and matching splits before modeling.

# %%
pressure = spark.read.parquet(C.p("task_dl_pressure.parquet"))
getoff = spark.read.parquet(C.p("task_dl_getoff.parquet")).select(
    *KEY, F.col("target").cast("double").alias("get_off"),
    F.col("split").alias("getoff_split"), F.col("fold").alias("getoff_fold"))
for table in [pressure, getoff]:
    assert table.groupBy(*KEY).count().filter("count > 1").limit(1).count() == 0, "Duplicate snap keys"
df = pressure.join(getoff, KEY, "inner")
assert df.count() == pressure.count() == getoff.count(), "Task populations differ; inspect unmatched keys"
assert df.filter((F.col("split") != F.col("getoff_split")) | (F.col("fold") != F.col("getoff_fold"))).count() == 0
# Keep recorded, finite, nonnegative times; do not remove slow but valid observations.
n_before = df.count()
df = (df.drop("getoff_split", "getoff_fold")
      .filter(F.col("get_off").isNotNull() & ~F.isnan("get_off") & (F.col("get_off") >= 0) & (F.col("get_off") < float("inf")))
      .withColumn("getoff_01", F.col("get_off") * 10).cache())
print("Excluded invalid get-off times:", n_before - df.count())
assert df.groupBy("nfl_id").agg(F.countDistinct("split").alias("n")).filter("n > 1").count() == 0
summary = df.groupBy("split").agg(F.count("*").alias("snaps"), F.countDistinct("nfl_id").alias("players"), F.avg("target").alias("pressure_rate"), F.avg("get_off").alias("mean_getoff")).toPandas()
display(summary)
summary.to_csv(OUT / "07c_sample_summary.csv", index=False)
train = df.filter("split = 'train'").cache()
valid = df.filter("split = 'validation'")
test = df.filter("split = 'test'")

# %% [markdown]
# ## 2. Exploratory analysis (training players only)
# Use 0.2-second bins, aggregated in Spark. The plot is descriptive and unadjusted for game context.

# %%
bins = (train.withColumn("bin", F.floor(F.col("get_off") / 0.2))
        .groupBy("bin").agg(F.avg("get_off").alias("get_off"), F.avg("target").alias("pressure_rate"), F.count("*").alias("snaps"))
        .orderBy("bin").toPandas())
display(bins)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(bins.get_off, 100*bins.pressure_rate, "o-")
for r in bins.itertuples():
    ax.annotate(f"n={r.snaps:,}", (r.get_off, 100*r.pressure_rate), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
ax.set(xlabel="Mean get-off time (seconds)", ylabel="Observed pressure rate (%)", title="Get-off and pressure: training snaps")
ax.margins(y=.2); fig.tight_layout()
fig.savefig(FIG / "07c_getoff_pressure_rate.png", dpi=200); plt.show()

# %% [markdown]
# ## 3. Train three logistic regressions
# Use the original folds and regularization grid. Unlike the original weighted classifier, these models are unweighted so probabilities and odds ratios describe the observed snap population. Refit the context-only benchmark under the same convention for a fair comparison. Get-off is expressed in tenths of a second; scaling is handled by the pipeline.

# %%
specs = {"Context only": (CAT, NUM), "Get-off only": ([], ["getoff_01"]), "Context + get-off": (CAT, NUM + ["getoff_01"])}
evaluator = BinaryClassificationEvaluator(labelCol="target", metricName="areaUnderROC")
models, cv_rows = {}, []
for name, (cats, nums) in specs.items():
    stages = [StringIndexer(inputCol=c, outputCol=c+"_idx", handleInvalid="keep") for c in cats]
    if cats:
        stages.append(OneHotEncoder(inputCols=[c+"_idx" for c in cats], outputCols=[c+"_ohe" for c in cats], handleInvalid="keep"))
    stages += [VectorAssembler(inputCols=[c+"_ohe" for c in cats]+nums, outputCol="features_raw"),
               StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)]
    lr = LogisticRegression(labelCol="target", featuresCol="features", maxIter=200, standardization=False)
    pipe = Pipeline(stages=stages+[lr])
    grid = ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.01]).build()
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                        numFolds=C.N_FOLDS, foldCol="fold", seed=C.SEED,
                        parallelism=int(os.environ.get("CV_PARALLELISM", "2"))).fit(train)
    models[name] = cv.bestModel
    for params, score in zip(grid, cv.avgMetrics):
        cv_rows.append({"model": name, "regParam": params[lr.regParam], "cv_auroc": score})
    cv.bestModel.write().overwrite().save(str(C.MODEL_DIR / "07c_getoff_pressure" / name.lower().replace(" ", "_")))
cv_results = pd.DataFrame(cv_rows)
display(cv_results)
cv_results.to_csv(OUT / "07c_cv_results.csv", index=False)

# %% [markdown]
# ## 4. Evaluate on validation and held-out 2025 players
# Average precision is reported as a summary of the precision-recall curve. Brier score measures probability error (lower is better).

# %%
predictions, rows = {}, []
for split, data in [("validation", valid), ("test", test)]:
    for name, model in models.items():
        p = model.transform(data).select(*KEY, "target", vector_to_array("probability")[1].alias("p")).toPandas()
        predictions[(split, name)] = p
        rows.append({"split": split, "model": name, "AUROC": roc_auc_score(p.target, p.p),
                     "Average precision": average_precision_score(p.target, p.p),
                     "Brier": brier_score_loss(p.target, p.p)})
results = pd.DataFrame(rows)
display(results.round(4))
results.to_csv(OUT / "07c_model_metrics.csv", index=False)
test_results = results[results.split == "test"].set_index("model")
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(test_results.index, test_results.AUROC)
ax.axhline(.5, linestyle="--", color="gray", label="Random ranking")
for i, v in enumerate(test_results.AUROC): ax.text(i, v+.015, f"{v:.3f}", ha="center")
ax.set(ylim=(0, 1), ylabel="AUROC", title="Held-out 2025 draft class")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "07c_model_comparison.png", dpi=200); plt.show()


# %%
# Additional classification metrics and confusion matrices
# Select thresholds by maximizing F1 on the validation set.
# Apply the same thresholds to the held-out test set.

def classification_metrics(y, p, threshold):
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)

    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))

    accuracy = (tp + tn) / len(y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


classification_rows = []
thresholds = {}

for name in models:
    # Choose threshold using validation data only.
    val = predictions[("validation", name)]

    candidates = np.unique(val.p.to_numpy())

    best_threshold = max(
        candidates,
        key=lambda t: classification_metrics(
            val.target, val.p, t
        )["F1"]
    )

    thresholds[name] = float(best_threshold)

    # Evaluate both splits using the selected threshold.
    for split in ["validation", "test"]:
        pred_df = predictions[(split, name)]

        metrics = classification_metrics(
            pred_df.target, pred_df.p, best_threshold
        )

        classification_rows.append({
            "split": split,
            "model": name,
            "threshold": best_threshold,
            **metrics
        })

classification_results = pd.DataFrame(classification_rows)

# Combine with existing AUROC, average precision and Brier scores.
full_metrics = results.merge(
    classification_results,
    on=["split", "model"],
    validate="one_to_one"
)

display(full_metrics.round(4))

full_metrics.to_csv(
    OUT / "07c_model_metrics.csv", index=False
)

# Save confusion matrices separately.
confusion_results = classification_results[
    ["split", "model", "threshold", "TN", "FP", "FN", "TP"]
]

confusion_results.to_csv(
    OUT / "07c_confusion_matrices.csv", index=False
)

# Visualize held-out test confusion matrices.
fig, axes = plt.subplots(1, len(models), figsize=(13, 4))

for ax, name in zip(axes, models):
    r = confusion_results[
        (confusion_results["split"] == "test") &
        (confusion_results["model"] == name)
    ].iloc[0]

    cm = np.array([
        [r.TN, r.FP],
        [r.FN, r.TP]
    ], dtype=int)

    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black"
            )

    ax.set_xticks([0, 1], ["No pressure", "Pressure"])
    ax.set_yticks([0, 1], ["No pressure", "Pressure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}\nThreshold: {r.threshold:.3f}")

fig.suptitle("Held-out 2025 Test Confusion Matrices")
fig.tight_layout()

fig.savefig(
    FIG / "07c_confusion_matrices.png",
    dpi=200, bbox_inches="tight"
)

plt.show()

# %% [markdown]
# ## 5. Paired player-bootstrap confidence interval
# Resample whole test players with replacement, keeping all their snaps. This measures uncertainty in the AUROC improvement on unseen players, conditional on the fitted models.

# %%
a = predictions[("test", "Context only")].rename(columns={"p":"baseline"})
b = predictions[("test", "Context + get-off")][KEY+["p"]].rename(columns={"p":"extended"})
paired = a.merge(b, on=KEY, validate="one_to_one")
groups = list(paired.groupby("nfl_id").indices.values())
y = paired.target.to_numpy(); p0 = paired.baseline.to_numpy(); p1 = paired.extended.to_numpy()
rng = np.random.default_rng(C.SEED)
deltas = []
for _ in range(int(os.environ.get("N_BOOT", "300"))):
    idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    if np.unique(y[idx]).size < 2: continue
    deltas.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p0[idx]))
delta = roc_auc_score(y,p1)-roc_auc_score(y,p0)
lo, hi = np.quantile(deltas, [.025,.975])
print(f"AUROC improvement: {delta:+.4f}; 95% player-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
pd.DataFrame([{"delta_auroc":delta,"ci_low":lo,"ci_high":hi,"bootstrap_draws":len(deltas)}]).to_csv(OUT / "07c_bootstrap.csv", index=False)

# %% [markdown]
# ## 6. Interpret get-off coefficient
# Undo the StandardScaler transformation. A one-unit decrease in getoff_01 represents a 0.1-second faster get-off. The resulting odds ratio is conditional on the other model predictors; it is not a causal effect.

# %%
model = models["Context + get-off"]
scaler, lr = model.stages[-2:]
# getoff_01 is the last assembled feature.
std = float(scaler.std[-1])
assert std > 0
beta = float(lr.coefficients[-1]) / std
odds_ratio = np.exp(-beta)
print(f"Odds ratio for 0.1 s faster get-off: {odds_ratio:.4f}")
print(f"Change in pressure odds: {100*(odds_ratio-1):+.2f}%")
pd.DataFrame([{"coefficient_per_0.1s_slower":beta,"odds_ratio_per_0.1s_faster":odds_ratio}]).to_csv(OUT / "07c_coefficient.csv", index=False)

# %% [markdown]
# ## 7. Context-adjusted probability curves
# For each alignment group (based on the existing player position grouping), set get-off to a common value for every held-out snap and average the predicted probabilities. Restrict the curve to overlapping training support. These are model-based associations, not interventions.

# %%
support = train.groupBy("pos_group").agg(F.percentile_approx("get_off", .05).alias("lo"), F.percentile_approx("get_off", .95).alias("hi")).toPandas()
support = support[support.pos_group.isin(["edge", "interior"])]
low, high = support.lo.max(), support.hi.min()
assert len(support)==2 and low < high, "No common get-off support"
grid = spark.createDataFrame([(float(t),) for t in np.linspace(low, high, 25)], ["scenario_getoff"])
scenarios = (test.filter(F.col("pos_group").isin("edge", "interior")).crossJoin(F.broadcast(grid))
             .withColumn("getoff_01", F.col("scenario_getoff")*10))
curve = (model.transform(scenarios).withColumn("p", vector_to_array("probability")[1])
         .groupBy("pos_group", "scenario_getoff").agg(F.avg("p").alias("pressure_probability")).toPandas())
fig, ax = plt.subplots(figsize=(7,4))
for group, part in curve.groupby("pos_group"):
    part = part.sort_values("scenario_getoff")
    ax.plot(part.scenario_getoff, 100*part.pressure_probability, label=group.title())
ax.set(xlabel="Get-off time (seconds)", ylabel="Predicted pressure probability (%)", title="Context-adjusted pressure by player position group")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "07c_adjusted_probability.png", dpi=200); plt.show()
curve.to_csv(OUT / "07c_probability_curve.csv", index=False)

# %% [markdown]
# ## 8. Conclusions
# Adding get-off time to the context-only model improved test AUROC from 0.5602 to 0.5727, though the 95% confidence interval of [-0.0112, 0.0387] makes this improvement statistically inconclusive. Holding game context constant, every 0.1 seconds faster get-off was associated with 10.27% higher odds of generating pressure. This relationship appears in both edge and interior linemen, though the model does not test differences in the effect by position.
#
# Because get-off is measured after the snap and may be influenced by events during the rush, no causal or pre-snap predictive claims can be made. Additionally, the reuse of the 2025 test cohort makes this an exploratory analysis rather than independent confirmation. Overall, faster get-off appears to provide useful but limited information about pass-rush success.
