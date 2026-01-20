# Databricks notebook source
# MAGIC %sql
# MAGIC USE CATALOG main;
# MAGIC USE SCHEMA  cineverse_dev;

# COMMAND ----------

# MAGIC %md
# MAGIC **per-movie metrics(cache + temp view)**

# COMMAND ----------

from pyspark.sql import functions as F

sm = spark.table("main.cineverse_dev.silver_movies")
sv = spark.table("main.cineverse_dev.silver_views")
sr = spark.table("main.cineverse_dev.silver_ratings")

# Aggregate views and ratings
views_agg = sv.groupBy("title_id").agg(F.sum("view_count").alias("total_views"))
ratings_agg = sr.groupBy("title_id").agg(
    F.avg("rating").alias("avg_rating"),
    F.count("*").alias("ratings_count")
)

# Left-join to keep all movies even if missing views/ratings
movie_metrics = (
    sm.select("title_id","title","release_year","duration_min","country","age_cert")  # keep only useful cols
      .join(views_agg, "title_id", "left")
      .join(ratings_agg, "title_id", "left")
      .fillna({"total_views":0})
)

# Delta + temp view for quick SQL/Genie use
(movie_metrics.write.mode("overwrite").format("delta")
 .saveAsTable("main.cineverse_dev.gold_movie_summary"))

movie_metrics.createOrReplaceTempView("gold_movie_summary_vw")

print("rows in gold_movie_summary:", spark.table("main.cineverse_dev.gold_movie_summary").count())
display(spark.table("main.cineverse_dev.gold_movie_summary").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **KPIs by genre & year.**

# COMMAND ----------

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

sg = spark.table("main.cineverse_dev.silver_genres").select("title_id", "genre") 

joined = F.broadcast(sg).join(
    movie_metrics.select("title_id","release_year","avg_rating","ratings_count","total_views"),
    on="title_id",
    how="inner"
)

gold_kpis = (
    joined.groupBy("genre","release_year")
          .agg(
              F.countDistinct("title_id").alias("titles"),
              F.avg("avg_rating").alias("avg_of_avg_rating"),
              F.sum("ratings_count").alias("total_ratings"),
              F.sum("total_views").alias("total_views")
          )
)

(gold_kpis.write.mode("overwrite").format("delta")
    .saveAsTable("main.cineverse_dev.gold_kpis_genre_year"))

print("rows in gold_kpis_genre_year:", spark.table("main.cineverse_dev.gold_kpis_genre_year").count())
display(spark.table("main.cineverse_dev.gold_kpis_genre_year").orderBy("genre","release_year").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **Top-N titles per genre-year**

# COMMAND ----------


from pyspark.sql import Window, functions as F

sg = spark.table("main.cineverse_dev.silver_genres").select("title_id", "genre")

gm = spark.table("main.cineverse_dev.gold_movie_summary") \
        .select("title_id","title","release_year","avg_rating","total_views")

# rank within each (genre, release_year) by views desc, tie-break by avg_rating
w = Window.partitionBy("genre", "release_year") \
          .orderBy(F.col("total_views").desc(), F.col("avg_rating").desc_nulls_last())

topn = (
    F.broadcast(sg)
    .join(gm, on="title_id", how="inner")
    .withColumn("rk", F.row_number().over(w))
    .where(F.col("rk") <= 3)  # top 3 per bucket
    .select("genre","release_year","rk","title","total_views","avg_rating")
    .orderBy("genre","release_year","rk")
)

(topn.write.mode("overwrite").format("delta")
     .saveAsTable("main.cineverse_dev.gold_top_titles_by_genre_year"))

display(spark.table("main.cineverse_dev.gold_top_titles_by_genre_year").limit(20))

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 1 Releases per year
# MAGIC SELECT release_year, COUNT(*) AS titles
# MAGIC FROM gold_movie_summary
# MAGIC GROUP BY release_year
# MAGIC ORDER BY release_year;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 2) Top 10 genres by total titles (from KPIs)
# MAGIC SELECT genre, SUM(titles) AS total_titles
# MAGIC FROM gold_kpis_genre_year
# MAGIC GROUP BY genre
# MAGIC ORDER BY total_titles DESC
# MAGIC LIMIT 10;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 3) Views by decade
# MAGIC SELECT (release_year/10)*10 AS decade, SUM(total_views) AS views
# MAGIC FROM gold_kpis_genre_year
# MAGIC GROUP BY (release_year/10)*10
# MAGIC ORDER BY decade;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY gold_movie_summary;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT 'gold_movie_summary' AS tbl, COUNT(*) AS rows FROM gold_movie_summary
# MAGIC UNION ALL SELECT 'gold_kpis_genre_year', COUNT(*) FROM gold_kpis_genre_year
# MAGIC UNION ALL SELECT 'gold_top_titles_by_genre_year', COUNT(*) FROM gold_top_titles_by_genre_year;
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT MIN(release_year) AS min_year, MAX(release_year) AS max_year FROM gold_movie_summary;
# MAGIC SELECT COUNT(*) AS null_titles FROM gold_movie_summary WHERE title IS NULL;