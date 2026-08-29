"""
test_pipeline.py - Automated Unit & Integration Tests for Netflix Data Science Pipeline
Tests data ingestion, feature engineering, recommender, NLP, and visual rendering.
"""

import os
import unittest
import pandas as pd
from src.data_loader import load_and_preprocess_data, get_exploded_feature, generate_sample_netflix_dataset
from src.recommender import NetflixRecommender
from src.nlp_analysis import analyze_sentiment, extract_latent_topics


class TestNetflixPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.test_data_path = os.path.join(cls.project_root, "data", "test_netflix_titles.csv")
        # Generate small dataset for testing
        cls.df_raw = generate_sample_netflix_dataset(cls.test_data_path, num_records=100)
        cls.df = load_and_preprocess_data(cls.test_data_path)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_data_path):
            os.remove(cls.test_data_path)

    def test_schema_and_cleaning(self):
        """Validates that necessary columns and engineered features exist."""
        required_cols = [
            "show_id", "type", "title", "director", "cast", "country",
            "date_added", "release_year", "rating", "duration", "listed_in", "description",
            "year_added", "month_added", "month_name_added", "day_added",
            "duration_num", "target_audience", "release_to_added_delay"
        ]
        for col in required_cols:
            self.assertIn(col, self.df.columns, f"Missing required column: {col}")

        # Ensure no nulls in critical categorized features
        self.assertEqual(self.df["target_audience"].isna().sum(), 0)
        self.assertEqual(self.df["year_added"].isna().sum(), 0)

    def test_exploded_features(self):
        """Verifies multi-label feature explosion for country and genres."""
        exploded_g = get_exploded_feature(self.df, "listed_in")
        self.assertGreater(len(exploded_g), len(self.df))
        self.assertFalse((exploded_g["listed_in"] == "").any())

    def test_recommender(self):
        """Tests content-based recommendation engine."""
        recommender = NetflixRecommender(self.df)
        sample_title = self.df["title"].iloc[0]
        recs = recommender.recommend(sample_title, top_n=3)
        self.assertFalse(recs.empty)
        self.assertEqual(len(recs), 3)
        self.assertIn("similarity_score", recs.columns)

    def test_sentiment_analysis(self):
        """Tests sentiment extraction on plot descriptions."""
        res_pos = analyze_sentiment("A heartwarming and inspiring journey of love and friendship.")
        self.assertEqual(res_pos["sentiment_label"], "Positive / Uplifting")

        res_neg = analyze_sentiment("A dark conspiracy involving murder, betrayal, crime, and deadly revenge.")
        self.assertEqual(res_neg["sentiment_label"], "Dark / Suspenseful")

    def test_topic_modeling(self):
        """Tests unsupervised latent topic discovery."""
        topics = extract_latent_topics(self.df, num_topics=3, top_words_per_topic=4)
        self.assertEqual(len(topics), 3)
        self.assertIn("keywords", topics[0])


if __name__ == "__main__":
    unittest.main()
