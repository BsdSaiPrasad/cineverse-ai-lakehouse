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

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE main.cineverse_dev.gold_movie_full AS
# MAGIC SELECT 
# MAGIC     s.title_id,
# MAGIC     s.title,
# MAGIC     s.release_year,
# MAGIC     s.duration_min,
# MAGIC     s.country,
# MAGIC     s.age_cert,
# MAGIC     s.total_views,
# MAGIC     s.avg_rating,
# MAGIC     s.ratings_count,
# MAGIC     g.genre
# MAGIC FROM main.cineverse_dev.gold_movie_summary s
# MAGIC LEFT JOIN main.cineverse_dev.silver_genres g
# MAGIC     ON s.title_id = g.title_id;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * 
# MAGIC FROM main.cineverse_dev.gold_movie_full
# MAGIC LIMIT 20;

# COMMAND ----------

# 10_nl_recommender

import re
from pyspark.sql import functions as F

# Handy aliases
GOLD_MOVIES = "main.cineverse_dev.gold_movie_full"     # <-- was gold_movie_summary
GOLD_VIEWS  = "main.cineverse_dev.gold_views_pred"
GOLD_RATING = "main.cineverse_dev.gold_rating_pred"
GOLD_TFIDF  = "main.cineverse_dev.gold_tfidf_recs"

def clean(text: str) -> str:
    return text.strip().strip('"').strip("'")

def recommend(query: str, top_k: int = 5):
    """
    Very simple NL router over your Cineverse tables.

    Supported patterns (case-insensitive):
      - "movies like <title>"
      - "similar to <title>"
      - "top predicted movies"
      - "top predicted high rating movies"
      - "top viewed movies"
      - "short movies" / "long movies"
      - "top <genre> movies"  (uses 'genre' from gold_movie_full)
    """
    q = query.lower().strip()
    print(f"🔎 Query: {query}")

    # 1) "movies like X"  -> TF-IDF recs
    m_like = re.search(r"(movies\s+)?(like|similar to)\s+(.+)", q)
    if m_like:
        title_frag = clean(m_like.group(3))
        print(f"→ Mode: content-based recs for titles like '{title_frag}'")

        df = (
            spark.table(GOLD_TFIDF)
                 .where(F.lower("title").contains(title_frag.lower()))
                 .orderBy(F.desc("score"))
                 .select("title", "rec_title", "score")
                 .limit(top_k)
        )
        display(df)
        return df

    # 2) "top predicted high rating movies"
    if "high rating" in q or "best rated" in q or "top rated" in q:
        print("→ Mode: top movies by predicted high rating probability")

        df = (
            spark.table(GOLD_RATING)
                 .orderBy(F.desc("p_high"))
                 .select("title", "avg_rating", "p_high")
                 .limit(top_k)
        )
        display(df)
        return df

    # 3) "top predicted movies" (by predicted views)
    if "predicted" in q and ("views" in q or "popular" in q or "trending" in q):
        print("→ Mode: top movies by predicted views")

        df = (
            spark.table(GOLD_VIEWS)
                 .orderBy(F.desc("pred_views"))
                 .select("title", "total_views", "pred_views")
                 .limit(top_k)
        )
        display(df)
        return df

    # 4) "top viewed movies"
    if "top viewed" in q or "most viewed" in q or "top views" in q:
        print("→ Mode: historical top views")

        df = (
            spark.table(GOLD_MOVIES)
                 .orderBy(F.desc("total_views"))
                 .select("title", "total_views", "avg_rating")
                 .limit(top_k)
        )
        display(df)
        return df

    # 5) "short movies" / "long movies"
    if "short movie" in q or "short movies" in q:
        print("→ Mode: short movies (duration_min <= 100) with good ratings")

        df = (
            spark.table(GOLD_MOVIES)
                 .where(F.col("duration_min") <= 100)
                 .orderBy(F.desc("avg_rating"))
                 .select("title", "duration_min", "avg_rating")
                 .limit(top_k)
        )
        display(df)
        return df

    if "long movie" in q or "long movies" in q:
        print("→ Mode: long movies (duration_min >= 140) with good ratings")

        df = (
            spark.table(GOLD_MOVIES)
                 .where(F.col("duration_min") >= 140)
                 .orderBy(F.desc("avg_rating"))
                 .select("title", "duration_min", "avg_rating")
                 .limit(top_k)
        )
        display(df)
        return df

    # 6) "top <genre> movies"  (uses genre from gold_movie_full)
    #    e.g., "top sci-fi movies", "best drama movies"
    genres = [
        "action", "comedy", "drama", "sci-fi", "sci fi", "horror",
        "romance", "thriller", "animation", "fantasy"
    ]
    for g in genres:
        if g in q:
            print(f"→ Mode: top movies in genre '{g}' by predicted rating probability")

            df = (
                spark.table(GOLD_MOVIES)
                     .join(
                         spark.table(GOLD_RATING)
                              .select("title_id", "p_high"),
                         on="title_id",
                         how="left"
                     )
                     # match on lowercased genre
                     .where(F.lower("genre") == g.replace(" ", "-").lower())
                     .orderBy(F.desc("p_high"))
                     .select("title", "genre", "avg_rating", "p_high")
                     .limit(top_k)
            )
            display(df)
            return df

    # Fallback: show something reasonable
    print("→ Mode: fallback – top movies by total_views")
    df = (
        spark.table(GOLD_MOVIES)
             .orderBy(F.desc("total_views"))
             .select("title", "total_views", "avg_rating")
             .limit(top_k)
    )
    display(df)
    return df
import json
import numpy as np

def explain_results(df, query: str) -> str:
    """
    Lightweight 'AI-style' explanation of why these movies show up together.
    No external LLM – just summarizes patterns in the result DataFrame.
    """
    try:
        pdf = df.limit(20).toPandas()
        if pdf.empty:
            return f"For the question '{query}', no matching movies were found."

        cols = pdf.columns.tolist()

        # 1) Basic info
        n = len(pdf)

        # 2) Genre pattern
        genre_cols = [c for c in cols if c.lower() in ("genre", "primary_genre")]
        top_genres_txt = ""
        if genre_cols:
            gcol = genre_cols[0]
            vc = pdf[gcol].value_counts().head(3)
            top_genres = [f"{g} ({cnt})" for g, cnt in vc.items()]
            top_genres_txt = ", ".join(top_genres)

        # 3) Ratings pattern
        rating_cols = [c for c in cols if "rating" in c.lower()]
        avg_rating_txt = ""
        if rating_cols:
            rcol = rating_cols[0]
            avg_r = float(pdf[rcol].mean())
            min_r = float(pdf[rcol].min())
            max_r = float(pdf[rcol].max())
            avg_rating_txt = f"average {rcol} ≈ {avg_r:.2f} (range {min_r:.2f}–{max_r:.2f})"

        # 4) Predicted score pattern (p_high, pred_views, score, etc.)
        score_cols = [c for c in cols if any(k in c.lower() for k in ["p_high", "pred_views", "score"])]
        score_txt = ""
        if score_cols:
            scol = score_cols[0]
            avg_s = float(pdf[scol].mean())
            score_txt = f"they also rank high on **{scol}** (avg ≈ {avg_s:.3f})."

        # 5) Example titles
        title_cols = [c for c in cols if c.lower() == "title"]
        example_txt = ""
        if title_cols:
            tcol = title_cols[0]
            examples = pdf[tcol].head(3).tolist()
            example_txt = ", ".join(examples)

        # Build explanation text
        lines = []
        lines.append(f"User question: **{query}**")
        lines.append(f"- I found **{n}** relevant movies for this question.")
        if top_genres_txt:
            lines.append(f"- Most of them fall into these genres: **{top_genres_txt}**.")
        if avg_rating_txt:
            lines.append(f"- The group has {avg_rating_txt}, so these are generally well-rated titles.")
        if score_txt:
            lines.append(f"- Compared to the rest of the catalog, {score_txt}")
        if example_txt:
            lines.append(f"- Example picks: **{example_txt}**.")
        lines.append("- Overall, these movies are similar based on genre, audience ratings, and model scores, so they make sense as a group for your question.")

        return "\n".join(lines)

    except Exception as e:
        return f"Error generating explanation: {str(e)}"

# COMMAND ----------

# Examples 

recommend("recommend movies like Shadow of Chronicle", top_k=5)

recommend("show me the top predicted high rating movies", top_k=10)

recommend("top predicted movies by views", top_k=10)

recommend("short movies for tonight", top_k=10)

recommend("top sci-fi movies", top_k=10)

# COMMAND ----------

from pyspark.sql import functions as F# ===========================

# Cineverse NL assistant cell
# ===========================

# 1. Widget for natural-language question (top of notebook run)
dbutils.widgets.text("user_query", "top Action movies", "Ask Cineverse")

# 2. Read the question from the widget
user_q = dbutils.widgets.get("user_query")

# 3. Show the question nicely
display(F.lit(f"🔹 You asked: {user_q}").alias(" "))

# 4. Get recommendations (recommend() returns a DataFrame)
df_result = recommend(user_q, top_k=10)

# 5. AI-style explanation (no external LLM)
explanation = explain_results(df_result, user_q)

# 6. Render the explanation nicely under the table
html = (
    "<h3>AI-style explanation</h3>"
    "<div style='font-family: system-ui, -apple-system, BlinkMacSystemFont, "
    "Segoe UI, sans-serif; line-height:1.5; font-size:13px;'>"
    + explanation.replace("\n", "<br>")
    + "</div>"
)

displayHTML(html)