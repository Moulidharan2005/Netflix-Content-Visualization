"""
recommender.py - Netflix Content-Based Recommendation Engine
Uses TF-IDF feature extraction and cosine similarity on metadata (plot, genres, cast, director).
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class NetflixRecommender:
    """
    Content-based recommender system using combined metadata and TF-IDF similarity.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy().reset_index(drop=True)
        self._prepare_features()
        self._build_similarity_matrix()

    def _prepare_features(self):
        """
        Creates a 'metadata_soup' string combining title, genres, director, cast, and description.
        """
        def create_soup(row):
            title = str(row.get("title", ""))
            genres = str(row.get("listed_in", "")).replace(",", " ")
            director = str(row.get("director", "")).replace("Unknown Director", "").replace(",", " ")
            cast = str(row.get("cast", "")).replace("Unknown Cast", "").replace(",", " ")
            desc = str(row.get("description", ""))
            return f"{title} {genres} {director} {cast} {desc}".lower()

        self.df["metadata_soup"] = self.df.apply(create_soup, axis=1)

    def _build_similarity_matrix(self):
        """
        Fits TF-IDF vectorizer and computes the pairwise cosine similarity matrix.
        """
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.df["metadata_soup"])
        self.sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        self.indices = pd.Series(self.df.index, index=self.df["title"].str.lower()).drop_duplicates()

    def recommend(self, title: str, top_n: int = 5) -> pd.DataFrame:
        """
        Returns top_n similar titles for a given movie or TV show.
        """
        title_lower = title.strip().lower()
        if title_lower not in self.indices:
            # Fallback search for partial match
            matches = self.df[self.df["title"].str.contains(title, case=False, na=False)]
            if matches.empty:
                return pd.DataFrame()
            idx = matches.index[0]
        else:
            idx = self.indices[title_lower]

        sim_scores = list(enumerate(self.sim_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        # Exclude self match (index 0)
        sim_scores = sim_scores[1:top_n + 1]

        item_indices = [i[0] for i in sim_scores]
        scores = [round(float(i[1]) * 100, 1) for i in sim_scores]

        results = self.df.iloc[item_indices][
            ["title", "type", "release_year", "rating", "listed_in", "duration", "description"]
        ].copy()
        results["similarity_score"] = [f"{s}%" for s in scores]
        return results
