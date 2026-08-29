# Netflix Content Visualization, EDA & AI Recommendation Suite
### Domain: Data Science & Business Intelligence

A comprehensive Python data analytics, visualization, NLP, and machine learning system for analyzing Netflix's content catalog (Movies and TV Shows). This project incorporates data ingestion, preprocessing, temporal analysis, geographical mapping, audience demographic segmentation, duration modeling, natural language keyword extraction, content-based recommendation modeling, and an interactive 6-tab web analytics dashboard.

---

## 🌟 Key Features

1. **Dual Visualization Suite**:
   - **Static Publication-Ready Visualizations**: Custom Netflix Dark-Themed Matplotlib & Seaborn figures exported at 300 DPI (9 distinct analytical figures).
   - **Interactive Web Analytics Dashboard**: Streamlit & Plotly app with real-time multi-dimensional filtering, dynamic KPI cards, choropleth maps, and an AI recommender widget.
2. **Machine Learning & NLP Module**:
   - **Content-Based Recommendation Engine**: TF-IDF feature extraction + Cosine Similarity over metadata soups (genres, cast, director, and plot synopses).
   - **NLP Sentiment & Latent Topic Modeling**: Synopsis polarity classification and Non-Negative Matrix Factorization (NMF) narrative theme discovery.
3. **End-to-End Data Science Pipeline**:
   - Ingestion and schema validation compatible with Kaggle's `netflix_titles.csv`.
   - Built-in realistic sample generator for zero-setup out-of-the-box execution.
   - Missing value imputation and multi-label feature explosion (`country`, `listed_in`, `cast`, `director`).
   - Feature engineering for date components, audience maturity tiers (`Adults`, `Teens`, `Older Kids`, `Little Kids`), content runtime, and acquisition delay.
4. **Automated Testing Suite**:
   - Unit tests covering feature transformations, data synthesis, recommendation scoring, and topic extraction.

---

## 📁 Project Structure

```
d:/project/project 4/
├── data/
│   └── netflix_titles.csv          # Netflix dataset (auto-generated or official Kaggle dataset)
├── output/                         # Exported high-resolution (300 DPI) visualization figures
│   ├── 01_executive_eda_dashboard.png
│   ├── 02_temporal_trends_seasonality.png
│   ├── 03_global_production_footprint.png
│   ├── 04_genre_landscape.png
│   ├── 05_ratings_and_maturity.png
│   ├── 06_duration_and_bingeability.png
│   ├── 07_acquisition_lag.png
│   ├── 08_description_wordcloud.png
│   └── 09_nlp_synopsis_sentiment.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Ingestion, synthetic generator, cleaning & feature engineering
│   ├── recommender.py              # TF-IDF & Cosine Similarity recommendation engine
│   ├── nlp_analysis.py             # NLP sentiment polarity & NMF topic modeling
│   ├── theme.py                    # Brand styling & palette configurations for Matplotlib/Plotly
│   └── visualizer.py               # Static visualization functions and figure generators
├── tests/
│   └── test_pipeline.py            # Automated test suite
├── dashboard_app.py                # Interactive Streamlit + Plotly 6-tab web analytics application
├── main.py                         # CLI script to execute the full EDA pipeline and export figures
├── requirements.txt                # Python package dependencies
└── README.md                       # Documentation and usage guide
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Static EDA Pipeline & Export Figures
Execute `main.py` to ingest the dataset, print summary statistics to the console, and generate all 9 visual figures in `output/`:
```bash
python main.py
```

### 3. Launch the Interactive Web Dashboard
Launch the interactive 6-tab Streamlit analytics dashboard:
```bash
streamlit run dashboard_app.py
```

### 4. Run Automated Unit Tests
```bash
python -m unittest tests/test_pipeline.py
```

---

## 📊 Dataset Schema

The pipeline works with the standard Kaggle Netflix dataset:
| Column | Description |
|---|---|
| `show_id` | Unique identifier for each Movie / TV Show |
| `type` | Identifier — `Movie` or `TV Show` |
| `title` | Title of the content |
| `director` | Director(s) of the movie / TV show |
| `cast` | Actors involved in the production |
| `country` | Country/countries where the content was produced |
| `date_added` | Date the title was added to Netflix |
| `release_year` | Original release year of the movie / TV show |
| `rating` | Content rating certificate (e.g., TV-MA, TV-14, R, PG-13) |
| `duration` | Total duration (in minutes or number of seasons) |
| `listed_in` | Genres and category tags |
| `description` | Summary plot synopsis |

> **Custom Dataset Note**: You can drop your own `netflix_titles.csv` file into the `data/` folder, and the pipeline will automatically detect and analyze it.
