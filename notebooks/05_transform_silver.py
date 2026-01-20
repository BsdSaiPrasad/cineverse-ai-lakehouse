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
# MAGIC USE SCHEMA cineverse_dev;

# COMMAND ----------

# MAGIC %md
# MAGIC **location of the tables**

# COMMAND ----------

from pyspark.sql import functions as F

bronze_movies_tbl = 'main.cineverse_dev.bronze_movies'
bronze_views_tbl = 'main.cineverse_dev.bronze_views'
bronze_ratings_tbl = 'main.cineverse_dev.bronze_ratings'

silver_movies_tbl = 'main.cineverse_dev.silver_movies'
silver_views_tbl = 'main.cineverse_dev.silver_views'
silver_ratings_tbl = 'main.cineverse_dev.silver_ratings'



# COMMAND ----------

# MAGIC %md
# MAGIC **read bronze + basic trims & type casts for movie columns.**

# COMMAND ----------

m = spark.table(bronze_movies_tbl)
m_cast = (m
          .withColumn('title', F.trim(F.col('title')))
          .withColumn('country', F.trim(F.col('country')))
          .withColumn('age_cert', F.trim(F.col('age_cert')))
          .withColumn('release_year', F.col('release_year').cast('int'))
          .withColumn('duration_min', F.col('duration_min').cast('int'))
          )
display(m_cast.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC **data-quality filters for movies**

# COMMAND ----------

m_clean = (m_cast
           .where((F.col('release_year') >= 1950) & (F.col('release_year') <= 2025))
           .where((F.col('Title').isNotNull()) & (F.length('title') > 0))
           .where((F.col('duration_min') >= 30) & (F.col('duration_min') <= 300))
        )
display(m_clean.limit(5))
print("rows after filters:", m_clean.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **normalize + surrogate key → write silver_movies**

# COMMAND ----------

m_norm = (m_clean
          .withColumn('genres_arr', F.split(F.col('genres'), r'\|'))
          .withColumn('description_clean', F.regexp_replace(F.lower('description'), r'[^a-z0-9 ]', ""))
          )
silver_movies_df = (
    m_norm.withColumn('title_id',F.md5(F.concat_ws(":",F.col('title'), F.col('release_year').cast('string')))
                      )
    .select("title_id","title","release_year","duration_min",
        "genres_arr","description_clean","country","age_cert")
)

(silver_movies_df.write
 .mode('overwrite')
 .format('delta')
 .saveAsTable(silver_movies_tbl)
 )
print("silver_movies rows:", spark.table(silver_movies_tbl).count())
display(spark.table(silver_movies_tbl).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **silver_genres (explode genres array)**

# COMMAND ----------

silver_genres_tbl = 'main.cineverse_dev.silver_genres'

mg = (spark.table(silver_movies_tbl)
      .select("title_id","title","release_year", F.explode("genres_arr").alias("genre")))

(mg.write.mode("overwrite").format("delta").saveAsTable(silver_genres_tbl))

print("rows in silver_genres:", spark.table(silver_genres_tbl).count())
display(spark.table(silver_genres_tbl).orderBy("genre","title").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **silver_views (type, filter, join to valid movies)**

# COMMAND ----------

v = spark.table(bronze_views_tbl)

sv = (v
      .withColumn("view_count", F.col("view_count").cast("int"))
      .join(spark.table(silver_movies_tbl).select("title_id","title"), on="title", how="inner")
      .where(F.col("view_count").isNotNull() & (F.col("view_count") >= 0))
      .select("title_id","title","view_count"))

(sv.write.mode("overwrite").format("delta").saveAsTable(silver_views_tbl))

print("rows in silver_views:", spark.table(silver_views_tbl).count())
display(spark.table(silver_views_tbl).orderBy(F.desc("view_count")).limit(10))

# COMMAND ----------

r = spark.table(bronze_ratings_tbl)

sr = (r
      .withColumn("rating", F.col("rating").cast("int"))
      .withColumn("ts", F.to_timestamp("ts"))  
      .where((F.col("rating") >= 1) & (F.col("rating") <= 5))
      .join(spark.table(silver_movies_tbl).select("title_id","title"), on="title", how="inner")
      .select("title_id","title","user_id","rating","ts"))

(sr.write.mode("overwrite").format("delta").saveAsTable(silver_ratings_tbl))

print("rows in silver_ratings:", spark.table(silver_ratings_tbl).count())
display(spark.table(silver_ratings_tbl).orderBy(F.desc("ts")).limit(10))

# COMMAND ----------

# MAGIC %sql
# MAGIC -- row counts
# MAGIC SELECT 'silver_movies' AS tbl, COUNT(*) AS rows FROM silver_movies
# MAGIC UNION ALL SELECT 'silver_genres', COUNT(*) FROM silver_genres
# MAGIC UNION ALL SELECT 'silver_views',  COUNT(*) FROM silver_views
# MAGIC UNION ALL SELECT 'silver_ratings',COUNT(*) FROM silver_ratings;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- duplicates check: title + year should be unique in silver_movies
# MAGIC SELECT title, release_year, COUNT(*) AS c
# MAGIC FROM silver_movies
# MAGIC GROUP BY title, release_year
# MAGIC HAVING c > 1;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT MIN(release_year) AS min_year, MAX(release_year) AS max_year,
# MAGIC        MIN(duration_min) AS min_dur,   MAX(duration_min) AS max_dur
# MAGIC FROM silver_movies;

# COMMAND ----------

# MAGIC %md
# MAGIC ****

# COMMAND ----------

# MAGIC %sql
# MAGIC -- ratings outside bounds? (should be zero)
# MAGIC SELECT COUNT(*) AS out_of_bounds
# MAGIC FROM silver_ratings
# MAGIC WHERE rating < 1 OR rating > 5;