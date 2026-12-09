# %% [markdown]
# # 07d · Combine pass-rush drill tracking and a DL's average get-off
# **DS 5110 Big Data Systems — Final Project: Trench Play (OL and DL)**
#
# **Team contribution.** This notebook is **Isaac Marr's** pass-rush drill analysis (his EDA and modeling notebooks, combined). It keeps his steps and model choices and reads the pipeline's processed tables instead of a personal Parquet copy. Every computation runs in Spark; pandas only receives small finished tables to display or plot. His earlier whole-release EDA (what is in the data, snap thresholds, get-off by alignment, the 10-yard split scatter, the `dis` check) is already in notebook 02, section 6.
#
# **Research question.** Do a defensive lineman's movement metrics in the Combine `PASS_RUSH_DRILL` (speed, acceleration, split times) predict how quickly he gets off the snap in NFL games?
#
# **Unit of analysis.** One row per player.
# * **Target:** `avg_player_get_off`, the mean seconds to cross the line of scrimmage on pass-rush snaps (edge and interior alignments).
# * **Features:** that player's drill metrics averaged over his valid attempts, plus `edge_share` (share of snaps at EDGE) to control for alignment.
#
# **Differences from the original notebooks.** The population is the project's Combine DL cohort (notebook 01), and Combine frames faster than 12 yd/s were already dropped there. Results can therefore differ slightly from Isaac's first run.
#
# **Inputs:** `processed/combine_tracking.parquet`, `processed/line_player_play.parquet`.  **Outputs:** `outputs/tables/07d_*.csv`, `outputs/figures/07d_*.png`.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.stat import Correlation
from pyspark.ml.regression import LinearRegression
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import RegressionEvaluator
from IPython.display import display
import config as C

spark = C.get_spark("07d_pass_rush_drill")
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
SEED = 327   # Isaac's seed

combine_tracking = spark.read.parquet(C.p("combine_tracking.parquet"))
player_play = spark.read.parquet(C.p("line_player_play.parquet"))

# %% [markdown]
# ## 1. Anatomy of one `PASS_RUSH_DRILL` attempt
# Pick one attempt and check the frame rate and the speed signal.

# %%
pass_rush = combine_tracking.filter(F.col("drill_name") == "PASS_RUSH_DRILL")
first = pass_rush.select("nfl_id", "event_id").distinct().orderBy("event_id").first()
w_ev = Window.partitionBy("event_id").orderBy("ts")
one_attempt = (pass_rush.filter((F.col("nfl_id") == first["nfl_id"]) & (F.col("event_id") == first["event_id"]))
               .withColumn("time_dif", F.round(F.col("ts").cast("double") - F.lag("ts").over(w_ev).cast("double"), 3)))
print("frames:", one_attempt.count())
one_attempt.groupBy("time_dif").count().show()

# %% [markdown]
# Frames are 0.1 s apart, so the data is **10 frames per second**.

# %%
graph_1 = one_attempt.orderBy("ts").select("t_sec", "s").toPandas()
plt.plot(graph_1["t_sec"], graph_1["s"])
plt.xlabel("Seconds since start of attempt"); plt.ylabel("Speed (yards per second)")
plt.title("Pass-rush drill: speed over time (one attempt)")
plt.savefig(C.FIG_DIR / "07d_one_attempt_speed.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# Recording starts while the player is already moving slightly, and it cuts off before he stops. Peak speed comes late in the rep. I assume that this shows a d-lineman accelerating towards a blocker, making contact, and getting past.
#
# ## 2. All pass-rush attempts: structure and data quality

# %%
# Players per pass-rush event
(pass_rush.groupBy("event_id").agg(F.countDistinct("nfl_id").alias("n_players"))
          .groupBy("n_players").count().show())

# %% [markdown]
# Every pass-rush event involves **one** player, so `event_id` identifies distinct reps.

# %%
# Frame-level table for every pass-rush attempt: time since the first frame, and straight-line
# distance from the first recorded frame (recomputed from x/y, since `dis` is unreliable)
pass_rush_frames = (pass_rush.select("nfl_id", "event_id", "ts", F.col("t_sec").alias("seconds"), "x", "y", "s")
    .withColumn("x0", F.first("x").over(w_ev))
    .withColumn("y0", F.first("y").over(w_ev))
    .withColumn("dist_from_start", F.hypot(F.col("x") - F.col("x0"), F.col("y") - F.col("y0"))))

attempt_summary = pass_rush_frames.groupBy("nfl_id", "event_id").agg(
    F.count("*").alias("frame_count"),
    F.max("seconds").alias("duration"),
    F.max("s").alias("max_speed"),
    F.min_by("s", "seconds").alias("start_speed")).cache()
attempt_summary.describe().show()

# %%
# Speed traces for 10 attempts
ten_ids = [r["event_id"] for r in pass_rush_frames.select("event_id").distinct().orderBy("event_id").limit(10).collect()]
graph_2 = pass_rush_frames.filter(F.col("event_id").isin(ten_ids)).orderBy("event_id", "ts").select("event_id", "seconds", "s").toPandas()
for event_id, group in graph_2.groupby("event_id"):
    plt.plot(group["seconds"], group["s"], alpha=0.6)
plt.xlabel("Seconds since start of attempt"); plt.ylabel("Speed (yards per second)")
plt.title("Pass-rush drill: speed over time (10 attempts)")
plt.savefig(C.FIG_DIR / "07d_ten_attempts_speed.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Outlier checks

# %%
print("Unusually long recordings (> 5.2 s)")
attempt_summary.filter(F.col("duration") > 5.2).show()
print("Player already moving fast in the first frame (a late start to the recording)")
attempt_summary.filter(F.col("start_speed") > 1.2).show()
print("Implausible top speeds")
attempt_summary.filter((F.col("max_speed") > 8.8) | (F.col("max_speed") < 6.4)).show()

# %%
long_ids = [r["event_id"] for r in attempt_summary.filter(F.col("duration") > 8).select("event_id").collect()]
if long_ids:
    long_df = pass_rush_frames.filter(F.col("event_id").isin(long_ids)).orderBy("event_id", "ts").select("event_id", "seconds", "s").toPandas()
    for event_id, group in long_df.groupby("event_id"):
        plt.plot(group["seconds"], group["s"], label=event_id[:8])
    plt.legend(); plt.xlabel("Seconds since start of attempt"); plt.ylabel("Speed (yards per second)")
    plt.title("Long attempts: speed over time")
    plt.savefig(C.FIG_DIR / "07d_long_attempts_speed.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# Attempts longer than 8 s contain more than one rep or long dead time, so they're **dropped** in modeling. Attempts that start at > 1.2 yd/s miss the get-off, so their split-time features are **set to null** in modeling.
#
# ## 3. Speed vs. distance covered

# %%
plot_df = (pass_rush_frames.filter(F.col("event_id").isin(ten_ids)).orderBy("event_id", "ts")
                           .select("event_id", "dist_from_start", "s", "x", "y").toPandas())
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for event_id, group in plot_df.groupby("event_id"):
    ax1.plot(group["dist_from_start"], group["s"], alpha=0.6)
    ax2.plot(group["x"], group["y"], alpha=0.6)
ax1.set(xlabel="Distance from start (yards)", ylabel="Speed (yards per second)", title="Speed vs. distance from start (10 attempts)")
ax2.set(xlabel="x (yards)", ylabel="y (yards)", title="Path of each attempt")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "07d_speed_vs_distance.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# This shows that the 5-yard mark is important for modeling, likely where the blocker is placed relative to the rusher. I will use time to 5 and 10 yards, speed at 5 and 10 yards, and the 5–10 yard split.
#
# ## 4. Target: in-game get-off time
# `player_get_off` is only populated on pass-rush snaps. Almost all of them come from EDGE and INTERIOR_LINE alignments (CB/SLOT_CB blitzes are rare), so the analysis keeps those two alignments.

# %%
rush_snaps = player_play.filter(F.col("player_get_off").isNotNull() & (F.col("line_group") == "DL"))
(rush_snaps.groupBy("lined_up_position")
    .agg(F.count("*").alias("Snaps"), F.countDistinct("nfl_id").alias("Players"), F.mean("player_get_off").alias("mean_get_off"))
    .orderBy("Snaps").show())
dl_rush_snaps = rush_snaps.filter(F.col("lined_up_position").isin("EDGE", "INTERIOR_LINE"))

# %% [markdown]
# ## 5. Combine pass-rush drill features

# %%
# Outlier treatment: attempts > 8 s contain multiple reps or dead time (section 2), so they are dropped.
long_attempts = attempt_summary.filter(F.col("duration") > 8).select("event_id")
frames = pass_rush_frames.join(long_attempts, on="event_id", how="left_anti")
attempts = attempt_summary.join(long_attempts, on="event_id", how="left_anti")

def split_at(dist):
    """First frame at or beyond `dist` yards from start: time elapsed and speed at that moment."""
    return (frames.filter(F.col("dist_from_start") >= dist)
            .groupBy("event_id")
            .agg(F.min("seconds").alias(f"time_to_{dist}yd"),
                 F.min_by("s", "seconds").alias(f"speed_at_{dist}yd")))

# Peak acceleration from frame-to-frame speed change (0.1 s per frame)
max_accel = (frames.withColumn("per_frame_acc", (F.col("s") - F.lag("s").over(w_ev)) / 0.1)
                   .groupBy("event_id").agg(F.max("per_frame_acc").alias("max_accel")))

feature_set = (attempts
    .join(split_at(5), on="event_id", how="left")
    .join(split_at(10), on="event_id", how="left")
    .join(max_accel, on="event_id", how="left")
    .withColumn("time_5_to_10yd", F.col("time_to_10yd") - F.col("time_to_5yd"))
    # Recording started after the player was already moving (> 1.2 yd/s): the get-off was missed,
    # so the split-time features are unreliable -> set them to null (max speed/accel are kept).
    .withColumn("late_start", F.col("start_speed") > 1.2))

SPLIT_COLS = ["time_to_5yd", "speed_at_5yd", "time_to_10yd", "speed_at_10yd", "time_5_to_10yd"]
for c in SPLIT_COLS:
    feature_set = feature_set.withColumn(c, F.when(~F.col("late_start"), F.col(c)))
feature_set = feature_set.cache()
feature_set.select("max_speed", "max_accel", *SPLIT_COLS).summary().show()

# %%
def corr_table(df, cols):
    """Pearson correlation matrix of `cols` (rows with nulls skipped), computed in Spark."""
    vec = VectorAssembler(inputCols=cols, outputCol="corr_features", handleInvalid="skip").transform(df)
    mat = Correlation.corr(vec, "corr_features").head()[0].toArray()
    return pd.DataFrame(mat, index=cols, columns=cols).round(2)

# Attempt-level correlations: time_to_10yd is ~0.9 correlated with time_to_5yd, so it's dropped below.
attempt_corr = corr_table(feature_set, ["max_speed", "max_accel"] + SPLIT_COLS)
attempt_corr.to_csv(C.TABLE_DIR / "07d_attempt_correlations.csv")
display(attempt_corr)

# %% [markdown]
# ## 6. Player-level modeling table

# %%
TRACKING_COLS = ["max_speed", "max_accel", "time_to_5yd", "speed_at_5yd", "speed_at_10yd", "time_5_to_10yd"]

# Average each player's valid attempts
feature_set_per_player = feature_set.groupBy("nfl_id").agg(
    *[F.mean(c).alias(c) for c in TRACKING_COLS],
    F.count("time_to_5yd").alias("n_valid_attempts"))

# Target, per player: mean/std get-off and share of rush snaps at EDGE
player_target = (dl_rush_snaps
    .join(attempts.select("nfl_id"), on="nfl_id", how="left_semi")
    .groupBy("nfl_id")
    .agg(F.count("*").alias("Snaps"),
         F.mean("player_get_off").alias("avg_player_get_off"),
         F.std("player_get_off").alias("player_get_off_std"),
         F.mean(F.when(F.col("lined_up_position") == "EDGE", 1).otherwise(0)).alias("edge_share")))

# Keep players with a stable target (>= 50 rush snaps) and at least one usable drill attempt
model_df = (feature_set_per_player
    .join(player_target, on="nfl_id", how="inner")
    .filter(F.col("Snaps") >= 50)
    .filter(F.col("n_valid_attempts") > 0)
    .cache())
print("modeling rows (players):", model_df.count())
model_df.select("avg_player_get_off", "edge_share", "Snaps", *TRACKING_COLS).summary().show()

# %%
ALL_FEATURES = ["edge_share"] + TRACKING_COLS
player_corr = corr_table(model_df, ALL_FEATURES + ["avg_player_get_off"])
player_corr.to_csv(C.TABLE_DIR / "07d_player_correlations.csv")
display(player_corr)

# %% [markdown]
# ## 7. Train/test split

# %%
# Split by player (one row per player), so no player appears in both sets.
train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=SEED)
print("train:", train_df.count(), " test:", test_df.count())

# %% [markdown]
# ## 8. Models (5-fold cross-validation on the training set)
# Every model is a `Pipeline` of VectorAssembler → StandardScaler → LinearRegression, tuned with `CrossValidator`. Scaling doesn't change OLS predictions, but it makes coefficients comparable across features and it's needed for the elastic-net penalty.

# %%
LABEL = "avg_player_get_off"
rmse_eval = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName="rmse")
# a player missing a split feature (every attempt a late start) can't be scored by these linear models
train_fit = train_df.dropna(subset=ALL_FEATURES)
print("training players with every feature:", train_fit.count())

def fit_cv(name, features, grid_fn=None):
    """5-fold CV of a scaled linear regression on `features`. grid_fn(lr) -> list of param maps."""
    assembler = VectorAssembler(inputCols=features, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
    lr = LinearRegression(featuresCol="features", labelCol=LABEL)
    grid = grid_fn(lr) if grid_fn else ParamGridBuilder().build()
    cv = CrossValidator(estimator=Pipeline(stages=[assembler, scaler, lr]),
                        estimatorParamMaps=grid, evaluator=rmse_eval, numFolds=5, seed=SEED)
    model = cv.fit(train_fit)
    best = min(range(len(model.avgMetrics)), key=lambda i: model.avgMetrics[i])
    lr_model = model.bestModel.stages[-1]
    return {
        "model": name,
        "cv_rmse": round(float(model.avgMetrics[best]), 4),
        "params": {p.name: v for p, v in grid[best].items()},
        "intercept": round(float(lr_model.intercept), 4),
        "coefficients (standardized)": dict(zip(features, [round(float(c), 4) for c in lr_model.coefficients])),
        "cv_model": model,
    }

results = []

# %% [markdown]
# ### 8a. Benchmark: alignment only

# %%
results.append(fit_cv("benchmark: edge_share", ["edge_share"]))

# %% [markdown]
# ### 8b. Benchmark + one tracking feature at a time

# %%
for feat in TRACKING_COLS:
    results.append(fit_cv(f"edge_share + {feat}", ["edge_share", feat]))

# %% [markdown]
# ### 8c. All features, elastic net (regParam × elasticNetParam tuned by CV)

# %%
enet_grid = lambda lr: (ParamGridBuilder()
                        .addGrid(lr.regParam, [0.0, 0.01, 0.1, 1.0])
                        .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0])
                        .build())
results.append(fit_cv("elastic net: all features", ALL_FEATURES, enet_grid))

# %% [markdown]
# ## 9. Cross-validated comparison

# %%
summary = pd.DataFrame([{k: v for k, v in r.items() if k != "cv_model"} for r in results]).sort_values("cv_rmse")
summary.to_csv(C.TABLE_DIR / "07d_cv_comparison.csv", index=False)
summary[["model", "cv_rmse", "params", "coefficients (standardized)"]]
