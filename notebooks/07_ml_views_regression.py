# Databricks notebook source
# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

import mlflow
import mlflow.spark  # we’re using Spark Pipelines/Models

# COMMAND ----------

# MAGIC %md
# MAGIC **training data - 
# MAGIC features + target**

# COMMAND ----------

from pyspark.sql import functions as F

# features
sm = spark.table("main.cineverse_dev.silver_movies").select(
    "title_id","title","release_year","duration_min","country","age_cert","genres_arr"
).withColumn("primary_genre", F.element_at("genres_arr", 1))

# target
gm = spark.table("main.cineverse_dev.gold_movie_summary").select("title_id","total_views")

df = (sm.join(gm, "title_id", "inner")
        .fillna({"country":"Unknown","age_cert":"Unrated","primary_genre":"Other"}))

display(df.limit(5))
print("rows:", df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **ML pipeline (index→one-hot→assemble→RandomForest)**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import mlflow
import mlflow.spark
from mlflow.models import infer_signature

# ------------------------------------------------------------------
# 1) Base dataset from Gold layer
# ------------------------------------------------------------------
df = (
    spark.table("main.cineverse_dev.gold_movie_summary")
         .select(
             "title_id","title",
             "avg_rating","ratings_count","total_views",
             "release_year","duration_min",
             "country","age_cert"
         )
)

# 2) Log-transform target
df = df.withColumn("y", F.log1p("total_views"))

# 3) Feature engineering
cat = ["country","age_cert"]
num = ["avg_rating","ratings_count","release_year","duration_min"]

indexers = [
    StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    for c in cat
]
encoders = [
    OneHotEncoder(inputCols=[f"{c}_idx"], outputCols=[f"{c}_oh"])
    for c in cat
]

assembler = VectorAssembler(
    inputCols=num + [f"{c}_oh" for c in cat],
    outputCol="features",
    handleInvalid="keep"
)

# 4) Random Forest model
rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="y",
    maxDepth=6,
    numTrees=120,
    seed=42
)

pipe = Pipeline(stages=[*indexers, *encoders, assembler, rf])

train, test = df.randomSplit([0.8, 0.2], seed=42)

# ------------------------------------------------------------------
# 5) MLflow registration inside Unity Catalog (with signature)
# ------------------------------------------------------------------
with mlflow.start_run(run_name="views_regression_rf_log"):

    # Train
    model = pipe.fit(train)

    # Predictions on test set
    pred = model.transform(test).withColumn("pred_views", F.expm1("prediction"))

    # Metrics in log-space
    rmse_log = RegressionEvaluator(
        labelCol="y",
        predictionCol="prediction",
        metricName="rmse"
    ).evaluate(pred)
    r2_log = RegressionEvaluator(
        labelCol="y",
        predictionCol="prediction",
        metricName="r2"
    ).evaluate(pred)

    print(f"Log-RMSE={rmse_log:.3f}  Log-R2={r2_log:.3f}")

    mlflow.log_metric("rmse_log", rmse_log)
    mlflow.log_metric("r2_log", r2_log)

    # ---- Build signature + input example (required by UC) ----
    sample_spark = train.limit(5)
    sample_input = sample_spark.toPandas()
    sample_output = (
        model.transform(sample_spark)
             .select("prediction")
             .toPandas()
    )

    signature = infer_signature(sample_input, sample_output)
    input_example = sample_input.head(1)   # just 1 row as example

    # ⭐ REGISTER MODEL IN UNITY CATALOG ⭐
    mlflow.spark.log_model(
        model,
        artifact_path="model",
        registered_model_name="main.cineverse_dev.views_rf_model",
        dfs_tmpdir="/Volumes/main/cineverse_dev/files/mlflow_tmp",
        signature=signature,
        input_example=input_example
    )

    # Show a few predictions for the demo
    display(
        pred.select("title", "total_views", "pred_views")
            .orderBy(F.desc("pred_views"))
            .limit(20)
    )

# COMMAND ----------

out = pred.select("title_id","title","total_views","pred_views").withColumn("pred_views", F.round("pred_views", 2))
(out.write.mode("overwrite").format("delta").saveAsTable("main.cineverse_dev.gold_views_pred"))
print("rows in gold_views_pred:", spark.table("main.cineverse_dev.gold_views_pred").count())