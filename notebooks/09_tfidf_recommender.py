# Databricks notebook source
# MAGIC %md
# MAGIC **tokenize & TF-IDF**

# COMMAND ----------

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

# ===== 09_tfidf_recommender : FAST, FREE-EDITION SAFE =====

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover, HashingTF, IDF, Normalizer
)
from pyspark.ml.functions import vector_to_array

# Keep shuffle small for free/serverless clusters
spark.conf.set("spark.sql.shuffle.partitions", "48")

# -----------------------------------------------------------
# 1) Load movies from Silver and build TF-IDF
# -----------------------------------------------------------
movies = (
    spark.table("main.cineverse_dev.silver_movies")
         .select("title_id", "title", "description_clean", "release_year")
)

tok = RegexTokenizer(
    inputCol="description_clean",
    outputCol="tokens",
    pattern="\\W+"
)
rem = StopWordsRemover(inputCol="tokens", outputCol="tokens2")

# Fewer features to keep model small + fast
tf  = HashingTF(inputCol="tokens2", outputCol="tf", numFeatures=1 << 12)
idf = IDF(inputCol="tf", outputCol="tfidf")

tokens = rem.transform(tok.transform(movies))
tfm    = tf.transform(tokens)

idf_model = idf.fit(tfm)
tfidf = (
    idf_model
    .transform(tfm)
    .select("title_id", "title", "release_year", "tfidf")
)

# -----------------------------------------------------------
# 2) Normalize vectors and convert to ARRAY<double>
# -----------------------------------------------------------
normed = Normalizer(inputCol="tfidf", outputCol="vec", p=2).transform(tfidf)

tfidfN = (
    normed
    .select(
        "title_id",
        "title",
        F.col("release_year").alias("year"),
        vector_to_array("vec").alias("vec_arr")  # <-- now an ARRAY<DOUBLE>
    )
    .na.fill({"year": 0})
)

# -----------------------------------------------------------
# 3) Pairwise cosine with light blocking (same-ish year)
# -----------------------------------------------------------
a = tfidfN.alias("a")
b = tfidfN.alias("b")

pairs = (
    a.join(
        b,
        (F.col("a.title_id") != F.col("b.title_id")) &
        (F.abs(F.col("a.year") - F.col("b.year")) <= 5),  # block by year window
        "inner"
    )
    .select(
        F.col("a.title_id").alias("title_id"),
        F.col("a.title").alias("title"),
        F.col("b.title_id").alias("rec_id"),
        F.col("b.title").alias("rec_title"),
        F.expr(
            """
            aggregate(
              zip_with(a.vec_arr, b.vec_arr, (x, y) -> x * y),
              0D,
              (acc, v) -> acc + v
            )
            """
        ).alias("cosine")
    )
    # Cheap quality / speed filter – bump threshold up if you want even faster
    .where(F.col("cosine") > F.lit(0.20))
)

# -----------------------------------------------------------
# 4) Top-3 recommendations per title
# -----------------------------------------------------------
w = Window.partitionBy("title_id").orderBy(F.desc("cosine"), F.asc("rec_title"))
topk = pairs.withColumn("rk", F.row_number().over(w)).where(F.col("rk") <= 3)

# -----------------------------------------------------------
# 5) Blend with classifier quality signal (if available)
#    gold_rating_pred is created by your classifier notebook
# -----------------------------------------------------------
preds = spark.table("main.cineverse_dev.gold_rating_pred").select("title_id", "p_high")

recs = (
    topk.join(preds.withColumnRenamed("title_id", "rec_id"), "rec_id", "left")
        .na.fill({"p_high": 0.0})
        .withColumn("score", 0.7 * F.col("cosine") + 0.3 * F.col("p_high"))
        .select(
            "title_id",
            "title",
            "rec_id",
            "rec_title",
            "cosine",
            "p_high",
            "score",
            "rk"
        )
        .orderBy("title", "rk")
)

# -----------------------------------------------------------
# 6) Save to Gold + quick sanity check
# -----------------------------------------------------------
recs.write.mode("overwrite").format("delta").saveAsTable(
    "main.cineverse_dev.gold_tfidf_recs"
)

row_count = spark.table("main.cineverse_dev.gold_tfidf_recs").count()
print("rows in main.cineverse_dev.gold_tfidf_recs:", row_count)

display(spark.table("main.cineverse_dev.gold_tfidf_recs").limit(20))