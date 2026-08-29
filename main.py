"""
main.py - Entry Point for Netflix Content Exploratory Data Analysis & Visualizations
Runs the full data science analysis pipeline and exports high-resolution visual charts.
"""

import os
import sys
import pandas as pd
from src.data_loader import load_and_preprocess_data, get_exploded_feature
from src.visualizer import generate_all_visualizations


def print_banner():
    banner = r"""
    ========================================================================
       _   _ _____ _____ _____ _     _____ _   _ 
      | \ | | ____|_   _|  ___| |   |_   _| \ | |
      |  \| |  _|   | | | |_  | |     | | |  \| |
      | |\  | |___  | | |  _| | |___ _| |_| |\  |
      |_| \_|_____| |_| |_|   |_____|_____|_| \_|
             DATA SCIENCE VISUALIZATION & EDA SUITE
    ========================================================================
    """
    print(banner)


def display_catalog_insights(df: pd.DataFrame):
    """
    Displays detailed statistical summaries and key findings in the console.
    """
    total_titles = len(df)
    movie_count = (df["type"] == "Movie").sum()
    tv_count = (df["type"] == "TV Show").sum()

    print("\n--- 1. CATALOG OVERVIEW & SUMMARY STATISTICS ---")
    print(f"Total Titles Analyzed : {total_titles:,}")
    print(f"Total Movies          : {movie_count:,} ({movie_count / total_titles * 100:.1f}%)")
    print(f"Total TV Shows        : {tv_count:,} ({tv_count / total_titles * 100:.1f}%)")
    print(f"Year Span (Releases)  : {df['release_year'].min()} - {df['release_year'].max()}")
    print(f"Years Added to Stream : {df['year_added'].min()} - {df['year_added'].max()}")

    print("\n--- 2. AUDIENCE MATURITY BREAKDOWN ---")
    audience_dist = df["target_audience"].value_counts(normalize=True) * 100
    for aud, pct in audience_dist.items():
        print(f"  {aud:<12}: {pct:.1f}%")

    print("\n--- 3. TOP 5 CONTENT PRODUCING COUNTRIES ---")
    exploded_country = get_exploded_feature(df, "country")
    top_countries = exploded_country["country"].value_counts().head(5)
    for c, cnt in top_countries.items():
        print(f"  {c:<16}: {cnt:,} titles")

    print("\n--- 4. TOP 5 GENRES ---")
    exploded_genres = get_exploded_feature(df, "listed_in")
    top_genres = exploded_genres["listed_in"].value_counts().head(5)
    for g, cnt in top_genres.items():
        print(f"  {g:<35}: {cnt:,} titles")

    movies = df[df["type"] == "Movie"]
    tv_shows = df[df["type"] == "TV Show"]

    print("\n--- 5. DURATION METRICS ---")
    if not movies.empty:
        print(f"Movie Avg Runtime     : {movies['duration_num'].mean():.1f} minutes (Median: {movies['duration_num'].median():.0f} min)")
    if not tv_shows.empty:
        single_season_pct = (tv_shows["duration_num"] == 1).mean() * 100
        print(f"TV Shows 1 Season Only: {single_season_pct:.1f}%")

    print("\n" + "=" * 60)


def main():
    print_banner()

    # Define paths
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_root, "data", "netflix_titles.csv")
    output_dir = os.path.join(project_root, "output")

    # Step 1: Load and Preprocess Data
    print("[1/3] Ingesting and preprocessing Netflix dataset...")
    df = load_and_preprocess_data(data_path)

    # Step 2: Display Exploratory Insights
    print("[2/3] Computing statistical summaries...")
    display_catalog_insights(df)

    # Step 3: Generate High-Resolution Visualizations
    print("[3/3] Generating publication-grade visualizations...")
    generate_all_visualizations(df, output_dir=output_dir)

    print("\n Analysis & Visualization Pipeline completed successfully!")
    print(f"Visual artifacts saved to: {output_dir}")
    print("\nTo launch the interactive web dashboard, run:")
    print("  streamlit run dashboard_app.py")


if __name__ == "__main__":
    main()
