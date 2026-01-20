# Databricks notebook source
# MAGIC %md
# MAGIC ### Set catalog & schema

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
# MAGIC -- Configure Unity Catalog context
# MAGIC CREATE CATALOG IF NOT EXISTS main;
# MAGIC CREATE SCHEMA  IF NOT EXISTS main.cineverse_dev;
# MAGIC
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

# MAGIC %md
# MAGIC ### paths & table names

# COMMAND ----------

# Volume base path 
catalog = "main"
schema  = "cineverse_dev"
base    = f"/Volumes/{catalog}/{schema}/files"

# Landing input locations
landing_movies   = f"{base}/landing/movies_csv"
landing_views    = f"{base}/landing/views_parquet"
landing_ratings  = f"{base}/landing/ratings_json"

# Auto Loader helper locations
schema_location  = f"{base}/schemas/ratings_json"
checkpoint_dir   = f"{base}/checkpoint/ratings_json"

# Target bronze tables 
bronze_movies_tbl  = f"{catalog}.{schema}.bronze_movies"
bronze_views_tbl   = f"{catalog}.{schema}.bronze_views"
bronze_ratings_tbl = f"{catalog}.{schema}.bronze_ratings"

spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

display({
    "landing_movies": landing_movies,
    "landing_views": landing_views,
    "landing_ratings": landing_ratings,
    "schema_location": schema_location,
    "checkpoint_dir": checkpoint_dir,
    "bronze_movies_tbl": bronze_movies_tbl,
    "bronze_views_tbl": bronze_views_tbl,
    "bronze_ratings_tbl": bronze_ratings_tbl
})

# COMMAND ----------

# MAGIC %md
# MAGIC ### Batch ingest movies.csv → bronze_movies

# COMMAND ----------

# Read movies.csv (with country + age_cert) and write to Delta
movies_df = (spark.read
    .option("header", True)
    .csv(landing_movies))  # reads movies.csv inside this folder

# Overwrite bronze table (idempotent)
(movies_df.write
    .mode("overwrite")
    .format("delta")
    .saveAsTable(bronze_movies_tbl))

spark.sql(f"OPTIMIZE {bronze_movies_tbl}")  # harmless on small data
display(spark.table(bronze_movies_tbl).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Batch ingest views (Parquet) → bronze_views

# COMMAND ----------

views_df = spark.read.parquet(landing_views)
views_df.write\
    .mode('overwrite')\
    .format('delta')\
    .saveAsTable(bronze_views_tbl)
display(spark.table(bronze_views_tbl).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Auto Loader ingest (JSON) → bronze_ratings

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType

ratings_schema = StructType([
    StructField("user_id", StringType(), True),
    StructField("title",   StringType(), True),
    StructField("rating",  IntegerType(), True),
    StructField("ts",      StringType(), True)     # will cast later in Silver
])

stream_df = (spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", schema_location)
    .schema(ratings_schema)
    .load(landing_ratings))

# Process all available files once, then stop 
query = (stream_df.writeStream
    .format("delta")
    .option("checkpointLocation", checkpoint_dir)
    .trigger(availableNow=True)
    .toTable(bronze_ratings_tbl))

query.awaitTermination()  # mkes us wait until it's done

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA cineverse_dev;
# MAGIC
# MAGIC SELECT 'bronze_movies'  AS table_name, COUNT(*) AS rows FROM bronze_movies
# MAGIC UNION ALL
# MAGIC SELECT 'bronze_views',  COUNT(*) FROM bronze_views
# MAGIC UNION ALL
# MAGIC SELECT 'bronze_ratings',COUNT(*) FROM bronze_ratings;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM bronze_movies;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM bronze_views;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM bronze_ratings;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY bronze_movies;