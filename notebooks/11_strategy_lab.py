# Databricks notebook source
# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP TABLE IF EXISTS main.cineverse_dev.gold_strategy_metrics;

# COMMAND ----------

from pyspark.sql import functions as F

# -------------------------------------------------------------------
# 1) Base joined dataset from Gold tables
# -------------------------------------------------------------------
GOLD_MOVIES = "main.cineverse_dev.gold_movie_full"
GOLD_VIEWS  = "main.cineverse_dev.gold_views_pred"
GOLD_RATING = "main.cineverse_dev.gold_rating_pred"

# One row per title with all signals we care about
base = (
    spark.table(GOLD_MOVIES).alias("m")
    .join(spark.table(GOLD_VIEWS).select("title_id", "pred_views"), "title_id", "left")
    .join(spark.table(GOLD_RATING).select("title_id", "p_high"), "title_id", "left")
    .select(
        "title_id",
        "title",
        "genre",
        "age_cert",
        "country",
        "total_views",
        "avg_rating",
        F.col("pred_views"),
        F.col("p_high"),
    )
    .na.fill({"pred_views": 0.0, "p_high": 0.0})
)

print("Rows in base frame:", base.count())

# -------------------------------------------------------------------
# 2) Define "hidden gems" + ML mix score
# -------------------------------------------------------------------
# Hidden gem = high predicted quality (p_high) but still under-watched
quantiles = base.approxQuantile("total_views", [0.3], 0.01)
low_views_threshold = quantiles[0] if quantiles else 0

scored = (
    base
    .withColumn(
        "is_hidden_gem",
        (F.col("p_high") >= 0.7) & (F.col("total_views") <= low_views_threshold)
    )
    # ML mix score = mostly predicted views, with some bonus for high p_high
    .withColumn(
        "score_ml_mix",
        0.7 * F.col("pred_views") + 0.3 * F.col("p_high") * 1000  # scale p_high a bit
    )
)

# -------------------------------------------------------------------
# 3) Helper to compute metrics for top N titles under a strategy
# -------------------------------------------------------------------
def strategy_metrics(df, strategy_name: str, order_col: str, top_n: int = 20):
    """
    df        : DataFrame with 'pred_views', 'avg_rating', 'is_hidden_gem'
    strategy  : label, e.g. "A_ViewsOnly"
    order_col : column name to sort by (desc)
    top_n     : number of homepage slots to simulate
    """
    top = (
        df.orderBy(F.col(order_col).desc())
          .limit(top_n)
    )

    total_pred_views = float(top.select(F.sum("pred_views")).first()[0] or 0.0)
    avg_rating       = float(top.select(F.avg("avg_rating")).first()[0] or 0.0)
    hidden_gems      = int(top.where("is_hidden_gem").count())

    return {
        "strategy": strategy_name,
        "slots": top_n,
        "total_pred_views": total_pred_views,
        "avg_rating": avg_rating,
        "hidden_gems": hidden_gems,
    }
TOP_N = 20  # number of homepage slots to simulate

metrics = []
metrics.append(strategy_metrics(scored, "A_ViewsOnly",  "total_views",   top_n=TOP_N))
metrics.append(strategy_metrics(scored, "B_ML_Mix",     "score_ml_mix",  top_n=TOP_N))
metrics.append(strategy_metrics(scored, "C_HiddenGems", "is_hidden_gem", top_n=TOP_N))

metrics_df = spark.createDataFrame(
    [
        (
            m["strategy"],
            m["slots"],
            m["total_pred_views"],
            m["avg_rating"],
            m["hidden_gems"],
        )
        for m in metrics
    ],
    ["strategy", "slots", "total_pred_views", "avg_rating", "hidden_gems"],
)

# -------------------------------------------------------------------
# 4) Compare strategies vs baseline A_ViewsOnly
# -------------------------------------------------------------------
baseline = metrics_df.where(F.col("strategy") == "A_ViewsOnly").collect()[0]

metrics_final = (
    metrics_df
    .withColumn(
        "view_lift_vs_A",
        (
            F.col("total_pred_views") - F.lit(baseline.total_pred_views)
        ) / (F.lit(baseline.total_pred_views) + F.lit(1e-6))
    )
    .withColumn(
        "rating_lift_vs_A",
        F.col("avg_rating") - F.lit(baseline.avg_rating)
    )
    # NEW: efficiency = view lift (vs baseline) per slot used
    .withColumn(
        "efficiency",
        F.col("view_lift_vs_A") / F.col("slots")
    )
    .orderBy("strategy")
)

print("🔹 Cineverse Promotion Strategy Lab – Global Comparison")
display(metrics_final)

# -------------------------------------------------------------------
# 5) Show actual titles for Strategy B (ML Mix)
# -------------------------------------------------------------------
print(f"🔹 Top {TOP_N} titles under Strategy B (ML Mix)")
top_ml = (
    scored.orderBy(F.col("score_ml_mix").desc())
          .select(
              "title",
              "genre",
              "age_cert",
              "total_views",
              "pred_views",
              "p_high",
              "is_hidden_gem",
          )
          .limit(TOP_N)
)
display(top_ml)

# -------------------------------------------------------------------
# 6) Save the metrics to a Gold table for dashboards
# -------------------------------------------------------------------
TARGET_TABLE = "main.cineverse_dev.gold_strategy_metrics"

(
    metrics_final
    .write
    .mode("overwrite")
    .format("delta")
    .saveAsTable(TARGET_TABLE)
)

print(f"✅ Saved strategy metrics to {TARGET_TABLE}")
def explain_strategy(metrics_final):
    # Work in pandas for easy stats
    pdf = metrics_final.toPandas()

    # How many strategies did we test?
    n_strategies = len(pdf)

    # Baseline = A_ViewsOnly (assumed to exist)
    baseline = pdf[pdf["strategy"] == "A_ViewsOnly"].iloc[0]

    # Best by total predicted views
    best_views_row = pdf.loc[pdf["total_pred_views"].idxmax()]

    # Best by efficiency (view lift per slot) – in case it's different
    best_eff_row = pdf.loc[pdf["efficiency"].idxmax()]

    # View lift vs baseline for the "best by views" strategy
    lift_vs_baseline = (
        (best_views_row["total_pred_views"] - baseline["total_pred_views"])
        / baseline["total_pred_views"]
        * 100.0
    )

    # Convenience vars
    best_strategy = best_views_row["strategy"]
    best_views = best_views_row["total_pred_views"]
    best_rating = best_views_row["avg_rating"]
    best_hidden = best_views_row["hidden_gems"]

    best_efficiency = best_eff_row["efficiency"]
    baseline_views = baseline["total_pred_views"]

    # Build markdown-style executive summary
    explanation = f"""
### **Cineverse Strategy Lab — Executive Decision Summary**

#### 📊 1. Overview
We evaluated **{n_strategies} homepage promotion strategies** using predicted views, ratings and a custom **efficiency index** (view lift per slot).

#### 🏆 2. Best Strategy by Reach
**{best_strategy}**  
- Predicted views: **{best_views:,.0f}**  
- Lift vs baseline (**A_ViewsOnly**): **{lift_vs_baseline:.2f}%**  
- Average rating: **{best_rating:.2f}**  
- Hidden gems surfaced: **{best_hidden}**

#### ⚙️ 3. Efficiency Insight
- Baseline predicted views: **{baseline_views:,.0f}**  
- Highest efficiency (view lift per slot): **{best_efficiency:.3f}**  
- This means we get **more incremental views for each homepage slot** when we follow the ML-driven mix instead of pure “most-viewed” ranking.

#### 🧠 4. Recommendation
Prioritize homepage promotions using **{best_strategy}** for the next refresh.  
Use it as the **default ranking policy** for featured rows, and monitor performance using the Strategy Lab dashboard.
"""

    return explanation
def recommend_next_actions(metrics_final):
    """
    Turn the strategy metrics into concrete next actions
    that a growth/merchandising team can follow.
    """
    pdf = metrics_final.toPandas()

    # basic handles
    baseline = pdf[pdf["strategy"] == "A_ViewsOnly"].iloc[0]
    best = pdf.loc[pdf["total_pred_views"].idxmax()]
    # sort by efficiency (view lift per slot)
    eff_sorted = pdf.sort_values("efficiency", ascending=False)

    # maybe there is a hidden-gem strategy
    hidden_strats = pdf[pdf["hidden_gems"] > 0].sort_values("hidden_gems", ascending=False)
    top_hidden = hidden_strats.iloc[0] if not hidden_strats.empty else None

    lift_pct = (best["total_pred_views"] - baseline["total_pred_views"]) / baseline["total_pred_views"] * 100

    text_lines = []

    text_lines.append("### What Should Cineverse Do Next?\n")
    text_lines.append(f"- **Adopt `{best['strategy']}` as the _primary_ homepage strategy.** "
                      f"It drives ~**{lift_pct:.1f}% more predicted views** than the current baseline "
                      f"(`A_ViewsOnly`).")

    text_lines.append(f"- **Allocate more slots to the most efficient strategy.** "
                      f"By efficiency (view lift per slot), the top performer is "
                      f"`{eff_sorted.iloc[0]['strategy']}` with efficiency **{eff_sorted.iloc[0]['efficiency']:.3f}**. "
                      f"Shift a few slots away from the weakest strategy and into this one.")

    if top_hidden is not None and top_hidden["strategy"] != best["strategy"]:
        text_lines.append(f"- **Keep a “hidden gems” rail using `{top_hidden['strategy']}`.** "
                          f"It surfaces **{int(top_hidden['hidden_gems'])} hidden gems** without "
                          f"hurting overall views too much, which is good for catalog health.")
    elif top_hidden is not None:
        text_lines.append("- **Your best strategy already surfaces hidden gems.** "
                          "Lean into this by highlighting that rail as a ‘Recommended for You’ row.")

    # ratings guardrail
    low_rating = pdf["avg_rating"].min()
    if low_rating < baseline["avg_rating"]:
        text_lines.append("- **Monitor ratings quality.** At least one strategy has lower "
                          "average rating than the baseline. Include a guardrail KPI so we "
                          "don’t chase views at the cost of user satisfaction.")

    text_lines.append("- **Re-run this Strategy Lab weekly.** Plug in fresh predictions and let the "
                      "dashboard update which strategy should run next week.")
    text_lines.append("- **Share this dashboard with Content & Growth teams** so everyone can agree "
                      "on the promotion plan backed by data.")

    return "\n".join(text_lines)
# Display summary
displayHTML(explain_strategy(metrics_final))

# COMMAND ----------

summary_str = explain_strategy(metrics_final)
displayHTML(f"<div style='font-size:16px;'>{summary_str}</div>")

# COMMAND ----------

TOP_TABLE = "main.cineverse_dev.gold_strategy_top_b"

(
    top_ml
    .write
    .mode("overwrite")
    .format("delta")
    .saveAsTable(TOP_TABLE)
)

print("Saved Strategy B top titles to:", TOP_TABLE)

# COMMAND ----------

from pyspark.sql import Row

# 1) Generate AI-style explanation text from metrics_final
insight = explain_strategy(metrics_final)   # <-- you already have this function

# 2) Wrap it as a tiny dataframe (1 row, 1 column)
df_insight = spark.createDataFrame([Row(ai_text=insight)])

# 3) Save / overwrite a Gold table for the dashboard
(
    df_insight.write
        .mode("overwrite")
        .option("mergeSchema", "true")
        .saveAsTable("main.cineverse_dev.gold_strategy_insights")
)

print("✅ Saved AI insight to main.cineverse_dev.gold_strategy_insights")

# COMMAND ----------

from pyspark.sql import Row

# Generate next-action recommendations text
actions_text = recommend_next_actions(metrics_final)

actions_df = spark.createDataFrame([Row(ai_text=actions_text)])

actions_df.write \
    .mode("overwrite") \
    .option("mergeSchema", "true") \
    .saveAsTable("main.cineverse_dev.gold_strategy_actions")

print("✅ Saved next-action recommendations to main.cineverse_dev.gold_strategy_actions")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * 
# MAGIC FROM main.cineverse_dev.gold_strategy_insights;