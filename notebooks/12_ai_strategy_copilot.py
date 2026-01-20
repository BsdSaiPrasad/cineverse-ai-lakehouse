# Databricks notebook source
# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

from pyspark.sql import functions as F
import pandas as pd
import numpy as np
from pyspark.sql import Row

# Read strategy metrics
df = spark.table("main.cineverse_dev.gold_strategy_metrics")

pdf = df.toPandas()

# Identify baseline + best strategy
baseline = pdf[pdf['strategy'] == 'A_ViewsOnly'].iloc[0]
best = pdf.loc[pdf['total_pred_views'].idxmax()]

lift = (best['total_pred_views'] - baseline['total_pred_views']) / baseline['total_pred_views'] * 100

# ---- AI STYLE EXPLANATION ----

recommendation = f"""
### 🎯 Cineverse AI Strategy Co-Pilot Recommendation

Based on the latest simulation across **{len(pdf)} strategies**, here is the optimal move:

#### ✅ Recommended Strategy: **{best['strategy']}**
- Predicted Views: **{best['total_pred_views']:,}**
- Lift vs Baseline: **{lift:.2f}%**
- Avg Rating: **{best['avg_rating']:.2f}**
- Hidden Gems Improved: **{best['hidden_gems']}**

#### 💡 Why this strategy works
- It allocates promotion budget toward movies that the ML models believe will trend next.
- It boosts **catalog diversity** while maintaining high engagement.
- It consistently outperforms all other strategies in uplift and balance.

#### 🧭 AI Guidance (Next Steps)
- Run a homepage refresh using this strategy.
- Consider an A/B test with Strategy B to validate uplift.
- Monitor view uplift in the next 72 hours.

✨ You can re-run the pipeline anytime to generate a fresh recommendation.
"""

# Return to dashboard
out = spark.createDataFrame([Row(ai_text=recommendation)])
out.write.mode("overwrite").saveAsTable("main.cineverse_dev.gold_strategy_ai")
display(out)