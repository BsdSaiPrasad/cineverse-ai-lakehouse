# 🎬 Cineverse – AI-Powered Movie Analytics & Recommendation Platform

Cineverse is an end-to-end Lakehouse-based movie analytics and recommendation system built entirely on **Databricks Free Edition**.  
It simulates a real-world streaming service pipeline from raw data ingestion to machine learning models, AI-powered strategy decisions, dashboards, and user-facing apps.

---

## 🚀 Project Overview

This project demonstrates how to build a full production-style data + AI platform using only Databricks:

- Medallion Architecture (Bronze → Silver → Gold)
- Streaming & Batch ingestion using Auto Loader
- Delta Lake for reliable storage
- Surrogate keys & optimized transformations
- Machine Learning with MLflow tracking
- TF-IDF + Natural Language Recommender
- AI-generated strategy insights
- Unity Catalog governance
- Dash-based interactive web applications
- GenAI-powered BI assistant (Data Genie)

---

## 🏗 Architecture

![Cineverse Architecture](images/architecture.png)

---

## ⚙️ Tech Stack

| Layer | Tools Used |
|------|------------|
| Storage | Delta Lake |
| Compute | Databricks (Spark) |
| ML | MLflow + Random Forest |
| Recommender | TF-IDF + NL Query |
| Governance | Unity Catalog |
| Apps | Dash + Databricks Apps |
| AI Layer | Databricks Genie + Copilot |

---

## 🔄 Pipeline Flow

1. **Bronze Layer**
   - Batch CSV & Streaming JSON ingestion via Auto Loader
   - Raw data converted to Delta
   - Idempotent overwrite strategy

2. **Silver Layer**
   - Clean & standardized tables
   - Surrogate keys generated using MD5 hashing

3. **Gold Layer**
   - Aggregated KPIs & analytical tables
   - Movie catalog view combining ratings + views + metadata

4. **Machine Learning**
   - Views prediction model (Random Forest Regression)
   - High-rating classifier (Random Forest)
   - MLflow experiment tracking & model registry

5. **Recommendation System**
   - TF-IDF similarity recommender
   - Natural language movie search with AI explanations

6. **Strategy Lab**
   - Simulated homepage strategies (A/B/C)
   - ROI and performance comparison
   - AI-generated executive summary & decisions

7. **Dash Apps**
   - Movie Explorer
   - Strategy Decision Hub

---

## 📊 Dashboards & AI BI

- Movie analytics dashboard powered from Gold tables  
- Strategy Lab dashboard for business insights  
- Cineverse Data Genie for NL-based analytics

---

## 🎥 Demo Video

LinkedIn Walkthrough:  
👉 https://www.linkedin.com/posts/siva-buthada_databricks-hackathon-databricksfreeeditionhackathon-activity-7395083052231741441-B6mc

---

## 📁 Repository Structure

```bash
Cineverse/
│── notebooks/
│── data/
│── images/
```

---

## 💡 Key Highlights

- Built fully on Databricks Free Edition
- Production-style medallion architecture
- ML + Recommender + AI Strategy combined
- Governance via Unity Catalog
- Interactive web + AI analytics layer

---

## 👤 Author

**Sai Prasad**  
Data Engineer 
