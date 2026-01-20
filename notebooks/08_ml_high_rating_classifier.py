# Databricks notebook source
import gc

# --- LIGHT RESET FOR SERVERLESS / CONNECT (safe) ---

# 1) Make shuffles cheaper (helps memory on big joins)
spark.conf.set("spark.sql.shuffle.partitions", "32")  # or "16" if data is small

# 2) Help Python GC
gc.collect()

print("Light reset done (no CLEAR CACHE – serverless-safe).")

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

# ======== SERVERLESS-SAFE MEMORY RESET BLOCK ========

import gc

print("=== Resetting memory (Serverless Safe) ===")

# 1) Cancel any running jobs
try:
    spark.sparkContext.cancelAllJobs()
    print("✔ All Spark jobs cancelled")
except:
    print("⚠ Could not cancel jobs (ignored)")

# 2) Unpersist all DataFrames (the real fix!)
try:
    spark.sharedState.cacheManager.clearCache()
    print("✔ Unpersisted cached DataFrames (serverless-safe)")
except:
    print("⚠ CacheManager clear failed (safe to ignore)")

# 3) Force Python garbage collection
gc.collect()
print("✔ Python GC complete")

# 4) Reduce shuffle partitions (keeps memory small)
spark.conf.set("spark.sql.shuffle.partitions", "16")
print("✔ Shuffle partitions set to 16")

print("=== Memory reset complete ===")

# COMMAND ----------

from pyspark.sql import functions as F

sm = spark.table("main.cineverse_dev.silver_movies").select(
    "title_id","title","release_year","duration_min","country","age_cert","genres_arr"
).withColumn("primary_genre", F.element_at("genres_arr", 1))

gm = spark.table("main.cineverse_dev.gold_movie_summary").select("title_id","avg_rating")

dfc = (sm.join(gm, "title_id", "inner")
        .withColumn("is_high", (F.col("avg_rating") >= 3.5).cast("int"))
        .fillna({"country":"Unknown","age_cert":"Unrated","primary_genre":"Other"}))

display(dfc.limit(5))
print("class balance:", dfc.groupBy("is_high").count().orderBy("is_high").collect())

# COMMAND ----------

# MAGIC %md
# MAGIC **ML pipeline (classifier)**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

# ---------------------------
# 1) Build the pipeline
# ---------------------------
cat = ["country", "age_cert", "primary_genre"]
num = ["release_year", "duration_min"]

indexers = [
    StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    for c in cat
]
encoders = [
    OneHotEncoder(inputCols=[f"{c}_idx"], outputCols=[f"{c}_oh"])
    for c in cat
]

assembler = VectorAssembler(
    inputCols=[*num, *[f"{c}_oh" for c in cat]],
    outputCol="features"
)

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="is_high",
    predictionCol="pred_is_high",
    probabilityCol="prob",
    numTrees=10,
    maxDepth=3,
    seed=42
)

pipe = Pipeline(stages=[*indexers, *encoders, assembler, rf])

# dfc should already be built earlier in the notebook
train, test = dfc.randomSplit([0.7, 0.3], seed=42)

# ---------------------------
# 2) Train + evaluate (no MLflow)
# ---------------------------
model = pipe.fit(train)
pred  = model.transform(test)

# Metrics
auc = BinaryClassificationEvaluator(
    labelCol="is_high",
    rawPredictionCol="prob",
    metricName="areaUnderROC"
).evaluate(pred)

auc_pr = BinaryClassificationEvaluator(
    labelCol="is_high",
    rawPredictionCol="prob",
    metricName="areaUnderPR"
).evaluate(pred)

print(f"AUC={auc:.3f}  AUC-PR={auc_pr:.3f}")

# Notebook-friendly view
display(
    pred.select(
        "title",
        "avg_rating",
        "is_high",
        F.round(vector_to_array("prob").getItem(1), 3).alias("p_high"),
        "pred_is_high"
    ).orderBy(F.desc("p_high"))
)

# COMMAND ----------

out = pred.select(
    "title_id","title","avg_rating","is_high",
    vector_to_array("prob").getItem(1).alias("p_high")
)
(out.write.mode("overwrite").format("delta")
    .saveAsTable("main.cineverse_dev.gold_rating_pred"))

print("rows in gold_rating_pred:", spark.table("main.cineverse_dev.gold_rating_pred").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM main.cineverse_dev.gold_rating_pred;
# MAGIC SELECT * FROM main.cineverse_dev.gold_rating_pred ORDER BY p_high DESC LIMIT 10;