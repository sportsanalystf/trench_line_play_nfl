# %% [markdown]
# # 07c · Does faster get-off translate to pressure?
# **DS 5110 Big Data Systems — Final Project: Trench Play (OL and DL)**
#
# **Team contribution.** This analysis is **Weston Williams's**. The questions, models and plots are his; the scoring (AUROC, average precision, Brier, the F1 threshold, confusion matrices) and the player bootstrap now run as Spark aggregations, like the rest of the pipeline. pandas only receives the small finished tables to plot or save.
#
# We test whether observed NFL get-off time adds information about pressure generation beyond pre-snap game context. This is a retrospective association, not a pre-snap forecast or causal estimate. All models use identical snaps and the existing player-grouped splits from notebook 05.
#
# **Inputs:** `processed/task_dl_pressure.parquet`, `processed/task_dl_getoff.parquet`, `outputs/feature_sets.json`.
# **Outputs:** `outputs/tables/07c_*.csv`, `outputs/figures/07c_*.png`, `outputs/models/07c_getoff_pressure/`.
#
# Environment: `N_BOOT` = player-bootstrap draws (300 on Rivanna); `CV_PARALLELISM` = models fitted in parallel during CV.

# %%
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array
from IPython.display import display
import config as C

spark = C.get_spark("07c_getoff_pressure")
FS = json.loads((C.OUTPUT_DIR / "feature_sets.json").read_text())
KEY = ["game_id", "play_id", "nfl_id"]
CAT, NUM = FS["context_cat"], FS["context_num"]
OUT, FIG = C.TABLE_DIR, C.FIG_DIR
B = int(os.environ.get("N_BOOT", "300"))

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
      .withColumn("target", F.col("target").cast("double"))
      .withColumn("getoff_01", F.col("get_off") * 10).cache())
print("Excluded invalid get-off times:", n_before - df.count())
assert df.groupBy("nfl_id").agg(F.countDistinct("split").alias("n")).filter("n > 1").count() == 0
summary = (df.groupBy("split").agg(F.count("*").alias("snaps"), F.countDistinct("nfl_id").alias("players"),
                                   F.avg("target").alias("pressure_rate"), F.avg("get_off").alias("mean_getoff"))
             .orderBy("split").toPandas())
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
ax.plot(bins.get_off, 100 * bins.pressure_rate, "o-")
for r in bins.itertuples():
    ax.annotate(f"n={r.snaps:,}", (r.get_off, 100 * r.pressure_rate), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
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
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if cats:
        stages.append(OneHotEncoder(inputCols=[c + "_idx" for c in cats], outputCols=[c + "_ohe" for c in cats], handleInvalid="keep"))
    stages += [VectorAssembler(inputCols=[c + "_ohe" for c in cats] + nums, outputCol="features_raw"),
               StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)]
    lr = LogisticRegression(labelCol="target", featuresCol="features", maxIter=200, standardization=False)
    pipe = Pipeline(stages=stages + [lr])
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
# Every prediction goes into one Spark table, so each metric below is a Spark aggregation over it. Average precision is reported as a summary of the precision-recall curve. Brier score measures probability error (lower is better).

# %%
parts = []
for split, data in [("validation", valid), ("test", test)]:
    for name, model in models.items():
        parts.append(model.transform(data).select(F.lit(split).alias("split"), F.lit(name).alias("model"), *KEY, "pos_group",
                                                  "target", vector_to_array("probability")[1].alias("p")))
PRED = parts[0]
for p_ in parts[1:]:
    PRED = PRED.unionByName(p_)
PRED.write.mode("overwrite").parquet(C.p("eval_07c_predictions.parquet"))
PRED = spark.read.parquet(C.p("eval_07c_predictions.parquet")).cache()
G = ["split", "model"]

# AUROC from average ranks (ties share their rank), as in notebook 07
r = PRED.withColumn("_r", C.avg_rank("p", G))
auc = (r.groupBy(*G).agg(F.sum(F.col("_r") * F.col("target")).alias("sr"), F.sum("target").alias("n1"), F.count(F.lit(1)).alias("n"))
        .select(*G, ((F.col("sr") - F.col("n1") * (F.col("n1") + 1) / 2) / (F.col("n1") * (F.col("n") - F.col("n1")))).alias("AUROC")))
# Average precision: precision at each distinct score, weighted by the share of positives at that score
# (column names avoid "P": Spark column names are case-insensitive, so it would clash with the score "p")
byp = PRED.groupBy(*G, "p").agg(F.sum("target").alias("pos"), F.count(F.lit(1)).alias("cnt"))
top = Window.partitionBy(*G).orderBy(F.desc("p")).rowsBetween(Window.unboundedPreceding, Window.currentRow)
byp = (byp.withColumn("cum_pos", F.sum("pos").over(top)).withColumn("cum_cnt", F.sum("cnt").over(top))
          .withColumn("n_pos", F.sum("pos").over(Window.partitionBy(*G))).cache())
ap = byp.groupBy(*G).agg(F.sum(F.col("pos") / F.col("n_pos") * F.col("cum_pos") / F.col("cum_cnt")).alias("Average precision"))
brier = PRED.groupBy(*G).agg(F.avg((F.col("target") - F.col("p")) ** 2).alias("Brier"))
results = auc.join(ap, G).join(brier, G).orderBy(F.desc("split"), "model").toPandas()
display(results.round(4))
results.to_csv(OUT / "07c_model_metrics.csv", index=False)

test_results = results[results.split == "test"].set_index("model").loc[list(specs)]
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(test_results.index, test_results.AUROC)
ax.axhline(.5, linestyle="--", color="gray", label="Random ranking")
for i, v in enumerate(test_results.AUROC): ax.text(i, v + .015, f"{v:.3f}", ha="center")
ax.set(ylim=(0, 1), ylabel="AUROC", title="Held-out 2025 draft class")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "07c_model_comparison.png", dpi=200); plt.show()

# %% [markdown]
# ### Additional classification metrics and confusion matrices
# Select thresholds by maximizing F1 on the validation set (every distinct predicted probability is a candidate; ties go to the lowest threshold). Apply the same thresholds to the held-out test set.

# %%
# at threshold t = p, the predicted positives are every snap scored >= p: the cumulative counts from the top
f1 = (byp.filter("split = 'validation'")
         .withColumn("tp", F.col("cum_pos")).withColumn("fp", F.col("cum_cnt") - F.col("cum_pos")).withColumn("fn", F.col("n_pos") - F.col("cum_pos"))
         .withColumn("F1", 2 * F.col("tp") / (2 * F.col("tp") + F.col("fp") + F.col("fn"))))
pick = Window.partitionBy("model").orderBy(F.desc("F1"), "p")
thr = f1.withColumn("_k", F.row_number().over(pick)).filter("_k = 1").select("model", F.col("p").alias("threshold"))

pred = (F.col("p") >= F.col("threshold")).cast("int")
cm = (PRED.join(F.broadcast(thr), "model")
          .groupBy(*G, "threshold").agg(F.sum(((F.col("target") == 0) & (pred == 0)).cast("int")).alias("TN"),
                                        F.sum(((F.col("target") == 0) & (pred == 1)).cast("int")).alias("FP"),
                                        F.sum(((F.col("target") == 1) & (pred == 0)).cast("int")).alias("FN"),
                                        F.sum(((F.col("target") == 1) & (pred == 1)).cast("int")).alias("TP"))
          .withColumn("Accuracy", (F.col("TP") + F.col("TN")) / (F.col("TP") + F.col("TN") + F.col("FP") + F.col("FN")))
          .withColumn("Precision", F.coalesce(F.col("TP") / (F.col("TP") + F.col("FP")), F.lit(0.0)))
          .withColumn("Recall", F.coalesce(F.col("TP") / (F.col("TP") + F.col("FN")), F.lit(0.0)))
          .withColumn("F1", F.coalesce(2 * F.col("TP") / (2 * F.col("TP") + F.col("FP") + F.col("FN")), F.lit(0.0))))
classification_results = cm.orderBy(F.desc("split"), "model").toPandas()

# Combine with the AUROC, average precision and Brier scores.
full_metrics = results.merge(classification_results, on=["split", "model"], validate="one_to_one")
cols = ["split", "model", "AUROC", "Average precision", "Brier", "threshold", "Accuracy", "Precision", "Recall", "F1", "TN", "FP", "FN", "TP"]
full_metrics = full_metrics[cols]
display(full_metrics.round(4))
full_metrics.to_csv(OUT / "07c_model_metrics.csv", index=False)
confusion_results = classification_results[["split", "model", "threshold", "TN", "FP", "FN", "TP"]]
confusion_results.to_csv(OUT / "07c_confusion_matrices.csv", index=False)

# Visualize held-out test confusion matrices.
fig, axes = plt.subplots(1, len(models), figsize=(13, 4))
for ax, name in zip(axes, models):
    r_ = confusion_results[(confusion_results["split"] == "test") & (confusion_results["model"] == name)].iloc[0]
    m_ = np.array([[r_.TN, r_.FP], [r_.FN, r_.TP]], dtype=int)
    ax.imshow(m_, cmap="Blues", vmin=0, vmax=m_.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m_[i, j]:,}", ha="center", va="center", color="white" if m_[i, j] > m_.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No pressure", "Pressure"])
    ax.set_yticks([0, 1], ["No pressure", "Pressure"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name}\nThreshold: {r_.threshold:.3f}")
fig.suptitle("Held-out 2025 Test Confusion Matrices")
fig.tight_layout()
fig.savefig(FIG / "07c_confusion_matrices.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Paired player-bootstrap confidence interval
# Resample whole test players, keeping all their snaps. As in notebook 07, each of `N_BOOT` draws gives every test player a Poisson(1) weight from a seeded hash (the standard way to bootstrap players in Spark without reshuffling the data). Both models are scored on the **same** draws, so the AUROC difference is paired. This measures uncertainty in the AUROC improvement on unseen players, conditional on the fitted models.

# %%
POIS = [0.36787944, 0.73575888, 0.91969860, 0.98101184, 0.99634015, 0.99940582, 0.99991676, 0.99998975]   # Poisson(1) CDF
u = F.abs(F.xxhash64(F.lit("07c"), "nfl_id", "b", F.lit(C.SEED)) % 1_000_000_007).cast("double") / 1_000_000_007
k = sum(F.when(u > c, 1).otherwise(0) for c in POIS)
T = PRED.filter((F.col("split") == "test") & F.col("model").isin("Context only", "Context + get-off"))
draws = (spark.range(B).withColumnRenamed("id", "b").crossJoin(T.select("nfl_id").distinct())
              .withColumn("w", k.cast("double")).filter(F.col("w") > 0))
Bg = ["model", "b"]
wp = (T.join(draws, "nfl_id").groupBy(*Bg, "p")
       .agg(F.sum(F.col("w") * F.col("target")).alias("wpos"), F.sum(F.col("w") * (1 - F.col("target"))).alias("wneg")))
below = Window.partitionBy(*Bg).orderBy("p").rowsBetween(Window.unboundedPreceding, -1)
boot = (wp.withColumn("negbelow", F.coalesce(F.sum("wneg").over(below), F.lit(0.0)))
          .groupBy(*Bg).agg((F.sum(F.col("wpos") * (F.col("negbelow") + 0.5 * F.col("wneg"))) /
                             (F.sum("wpos") * F.sum("wneg"))).alias("auc")))
deltas = (boot.groupBy("b").pivot("model", ["Context only", "Context + get-off"]).agg(F.first("auc"))
              .withColumn("delta", F.col("Context + get-off") - F.col("Context only")).dropna(subset=["delta"]))
ci = deltas.agg(F.percentile("delta", [0.025, 0.975]).alias("ci"), F.count(F.lit(1)).alias("n")).first()
pt = {r_.model: r_.AUROC for r_ in results[results.split == "test"].itertuples()}
delta = pt["Context + get-off"] - pt["Context only"]
lo, hi = ci.ci
print(f"AUROC improvement: {delta:+.4f}; 95% player-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
pd.DataFrame([{"delta_auroc": delta, "ci_low": lo, "ci_high": hi, "bootstrap_draws": ci.n}]).to_csv(OUT / "07c_bootstrap.csv", index=False)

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
odds_ratio = float(np.exp(-beta))
print(f"Odds ratio for 0.1 s faster get-off: {odds_ratio:.4f}")
print(f"Change in pressure odds: {100 * (odds_ratio - 1):+.2f}%")
pd.DataFrame([{"coefficient_per_0.1s_slower": beta, "odds_ratio_per_0.1s_faster": odds_ratio}]).to_csv(OUT / "07c_coefficient.csv", index=False)

# %% [markdown]
# ## 7. Context-adjusted probability curves
# For each alignment group (based on the existing player position grouping), set get-off to a common value for every held-out snap and average the predicted probabilities. Restrict the curve to overlapping training support. These are model-based associations, not interventions.

# %%
support = (train.filter(F.col("pos_group").isin("edge", "interior")).groupBy("pos_group")
                .agg(F.percentile_approx("get_off", .05).alias("lo"), F.percentile_approx("get_off", .95).alias("hi")).collect())
low, high = max(r_.lo for r_ in support), min(r_.hi for r_ in support)
assert len(support) == 2 and low < high, "No common get-off support"
grid = spark.range(25).select((F.lit(low) + F.col("id") * (high - low) / 24).alias("scenario_getoff"))
scenarios = (test.filter(F.col("pos_group").isin("edge", "interior")).crossJoin(F.broadcast(grid))
             .withColumn("getoff_01", F.col("scenario_getoff") * 10))
curve = (model.transform(scenarios).withColumn("p", vector_to_array("probability")[1])
         .groupBy("pos_group", "scenario_getoff").agg(F.avg("p").alias("pressure_probability"))
         .orderBy("pos_group", "scenario_getoff").toPandas())
fig, ax = plt.subplots(figsize=(7, 4))
for group, part in curve.groupby("pos_group"):
    ax.plot(part.scenario_getoff, 100 * part.pressure_probability, label=group.title())
ax.set(xlabel="Get-off time (seconds)", ylabel="Predicted pressure probability (%)", title="Context-adjusted pressure by player position group")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "07c_adjusted_probability.png", dpi=200); plt.show()
curve.to_csv(OUT / "07c_probability_curve.csv", index=False)

# %% [markdown]
# ## 8. Conclusions
# Adding get-off time to the context-only model improved test AUROC from 0.560 to 0.573, though the 95% player-bootstrap interval (section 5) includes zero, so this improvement is statistically inconclusive. Holding game context constant, every 0.1 seconds faster get-off was associated with roughly 10% higher odds of generating pressure (section 6). This relationship appears in both edge and interior linemen, though the model does not test differences in the effect by position.
#
# Because get-off is measured after the snap and may be influenced by events during the rush, no causal or pre-snap predictive claims can be made. Additionally, the reuse of the 2025 test cohort makes this an exploratory analysis rather than independent confirmation. Overall, faster get-off appears to provide useful but limited information about pass-rush success.
