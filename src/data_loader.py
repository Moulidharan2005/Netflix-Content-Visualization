"""
data_loader.py - Netflix Dataset Ingestion, Preprocessing & Feature Engineering
Handles loading official Kaggle netflix_titles.csv or generates a high-quality realistic dataset.
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "netflix_titles.csv")

# Rating category mapping for audience maturity segmentation
RATING_MAP = {
    "TV-MA": "Adults",
    "R": "Adults",
    "NC-17": "Adults",
    "NR": "Adults",
    "UR": "Adults",
    "TV-14": "Teens",
    "PG-13": "Teens",
    "TV-PG": "Older Kids",
    "PG": "Older Kids",
    "TV-Y7": "Older Kids",
    "TV-Y7-FV": "Older Kids",
    "TV-Y": "Little Kids",
    "G": "Little Kids",
}


def generate_sample_netflix_dataset(output_path: str = DEFAULT_DATA_PATH, num_records: int = 2500) -> pd.DataFrame:
    """
    Generates a realistic synthetic Netflix dataset conforming strictly to the
    standard Kaggle netflix_titles.csv schema.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    types = ["Movie", "TV Show"]
    type_weights = [0.69, 0.31]

    movie_titles = [
        "Stranger Realities", "The Midnight Heist", "Echoes of Eternity", "Cybernetic Horizon",
        "The Velvet Crown", "Undercover Protocol", "Shadows over Mumbai", "Tokyo Driftwood",
        "Parisian Blues", "Beyond the Infinite", "The Silent Code", "Crimson Tide Rising",
        "Last Flight Home", "Secrets of the Amazon", "The AI Dilemma", "Lost in Seoul",
        "Chasing Solitude", "Broken Strings", "The Quantum Paradox", "Desert Mirage",
        "Manhattan Twilight", "Whispers in the Dark", "Neon City Lights", "The Artisan's Touch",
        "Iron Resolve", "Ocean's Whisper", "The Final Symphony", "Wilderness Survival",
        "Apex Predator", "Galactic Voyage", "A Chef's Odyssey", "Digital Fortress",
        "The Berlin Affair", "Samba & Soul", "Nordic Winter", "The Dragon's Legacy",
        "Rebel Heart", "High Seas Adventure", "The Golden Age", "Silicon Dreams",
        "Enigma Express", "Solar Flare", "Ancient Ruins", "Subway Stories", "Zero Gravity",
        "The Great Escape", "Eternal Flame", "Urban Legend", "The Lost Colony", "Mastermind"
    ]

    tv_titles = [
        "Dark Dimensions", "Crown of Thorns", "Money Masters", "The Seoul Incident",
        "Ozark Frontier", "Bridgerton Chronicles", "The Witcher's Oath", "Stranger Chronicles",
        "Black Spectrum", "Narco Syndicate", "Lupin's Gambit", "Kingdom of Shadows",
        "Mindhunter Files", "The Queen's Strategy", "Elite Academy", "Money Heist: Global",
        "Cobra Striker", "Viking Legends", "The Umbrella Syndicate", "Outer Banks Odyssey",
        "Squid Challenge", "Alice in Borderland: Zero", "Cyberpunk Runners", "Love & Robots",
        "Formula 1: Driven", "The Last Kingdom: Rise", "Bojack Reborn", "Peaky Legacy",
        "Sacred Games: Tokyo", "Dark Matter", "Sense8 Reconnected", "Altered Carbon: Neon"
    ]

    directors = [
        "Christopher Nolan", "Martin Scorsese", "Steven Spielberg", "Quentin Tarantino",
        "David Fincher", "Denis Villeneuve", "Guillermo del Toro", "Bong Joon-ho",
        "Alfonso Cuarón", "Greta Gerwig", "Taika Waititi", "Jordan Peele",
        "Anurag Kashyap", "SS Rajamouli", "Hayao Miyazaki", "Makoto Shinkai",
        "Damien Chazelle", "Ridley Scott", "Ava DuVernay", "Spike Lee",
        "Wes Anderson", "Park Chan-wook", "Pedro Almodóvar", "Luc Besson"
    ]

    actors = [
        "Leonardo DiCaprio", "Brad Pitt", "Robert De Niro", "Al Pacino", "Christian Bale",
        "Tom Hanks", "Denzel Washington", "Morgan Freeman", "Samuel L. Jackson", "Cillian Murphy",
        "Scarlett Johansson", "Emma Stone", "Margot Robbie", "Natalie Portman", "Meryl Streep",
        "Shah Rukh Khan", "Amitabh Bachchan", "Aamir Khan", "Priyanka Chopra", "Deepika Padukone",
        "Song Kang-ho", "Gong Yoo", "Lee Min-ho", "Bae Doona", "Hiroyuki Sanada",
        "Ken Watanabe", "Marion Cotillard", "Vincent Cassel", "Penelope Cruz", "Javier Bardem"
    ]

    countries = [
        "United States", "India", "United Kingdom", "Canada", "France",
        "Japan", "South Korea", "Germany", "Spain", "Australia",
        "Mexico", "Brazil", "Italy", "China", "Turkey", "Nigeria"
    ]
    country_weights = [0.38, 0.14, 0.09, 0.05, 0.04, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.01, 0.01]

    movie_genres = [
        "Dramas, International Movies", "Comedies, Dramas, International Movies",
        "Action & Adventure", "Documentaries", "Horror Movies, Thrillers",
        "Children & Family Movies", "Romantic Movies, Dramas", "Sci-Fi & Fantasy, Action & Adventure",
        "Crime Movies, Thrillers", "Stand-Up Comedy", "Independent Movies, Dramas",
        "Music & Musicals", "Classic Movies, Dramas", "Anime Features", "Sports Movies"
    ]

    tv_genres = [
        "International TV Shows, TV Dramas", "Crime TV Shows, TV Dramas, TV Mysteries",
        "TV Comedies", "Docuseries", "Anime Series, International TV Shows",
        "Kids' TV, TV Comedies", "TV Action & Adventure, Sci-Fi & Fantasy",
        "Romantic TV Shows, TV Dramas", "Reality TV", "British TV Shows, Docuseries",
        "Korean TV Shows, TV Dramas, Romantic TV Shows", "Spanish-Language TV Shows"
    ]

    ratings_movie = ["TV-MA", "TV-14", "R", "PG-13", "TV-PG", "PG", "TV-Y7", "TV-Y", "G", "NR"]
    ratings_movie_weights = [0.32, 0.22, 0.18, 0.12, 0.06, 0.04, 0.02, 0.02, 0.01, 0.01]

    ratings_tv = ["TV-MA", "TV-14", "TV-PG", "TV-Y7", "TV-Y", "TV-G", "NR"]
    ratings_tv_weights = [0.45, 0.28, 0.12, 0.08, 0.04, 0.02, 0.01]

    adjectives = ["gripping", "heartwarming", "dark and thrilling", "thought-provoking", "suspenseful", "hilarious", "inspiring", "mind-bending", "epic", "emotional"]
    themes = ["love and betrayal", "survival against all odds", "a high-stakes conspiracy", "uncovering family secrets", "a battle for justice", "the fate of humanity", "crime and redemption", "finding one's purpose"]

    rows = []
    base_date = datetime(2015, 1, 1)

    for i in range(1, num_records + 1):
        show_id = f"s{i}"
        item_type = random.choices(types, weights=type_weights)[0]

        if item_type == "Movie":
            title = f"{random.choice(movie_titles)} {random.randint(1, 99) if random.random() > 0.6 else ''}".strip()
            genre = random.choice(movie_genres)
            rating = random.choices(ratings_movie, weights=ratings_movie_weights)[0]
            duration = f"{random.randint(70, 160)} min"
        else:
            title = f"{random.choice(tv_titles)} {random.choice(['Part', 'Season', 'Vol.', ''])} {random.randint(1, 5) if random.random() > 0.5 else ''}".strip()
            genre = random.choice(tv_genres)
            rating = random.choices(ratings_tv, weights=ratings_tv_weights)[0]
            seasons = random.choices([1, 2, 3, 4, 5, 6, 8], weights=[0.60, 0.20, 0.10, 0.04, 0.03, 0.02, 0.01])[0]
            duration = f"{seasons} Season" if seasons == 1 else f"{seasons} Seasons"

        director = ", ".join(random.sample(directors, k=random.randint(1, 2))) if random.random() > 0.25 else np.nan
        cast_members = ", ".join(random.sample(actors, k=random.randint(2, 5))) if random.random() > 0.10 else np.nan

        # Pick 1-2 countries
        selected_countries = random.choices(countries, weights=country_weights, k=random.choice([1, 1, 1, 2]))
        country = ", ".join(list(dict.fromkeys(selected_countries)))

        # Dates
        added_offset_days = random.randint(0, 365 * 6)
        date_added = base_date + timedelta(days=added_offset_days)
        year_added = date_added.year

        # Release year is typically <= year_added
        delay = random.choices([0, 1, 2, 3, 5, 10, 20], weights=[0.35, 0.25, 0.15, 0.10, 0.08, 0.05, 0.02])[0]
        release_year = max(1970, year_added - delay)

        date_added_str = date_added.strftime("%B %d, %Y")

        description = f"A {random.choice(adjectives)} story following a group of characters navigating {random.choice(themes)} in modern times."

        rows.append({
            "show_id": show_id,
            "type": item_type,
            "title": title,
            "director": director,
            "cast": cast_members,
            "country": country,
            "date_added": date_added_str,
            "release_year": release_year,
            "rating": rating,
            "duration": duration,
            "listed_in": genre,
            "description": description
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Generated realistic Netflix dataset with {len(df)} records at: {output_path}")
    return df


def load_and_preprocess_data(filepath: str = None) -> pd.DataFrame:
    """
    Loads and cleans Netflix content data, performing full feature engineering.

    Parameters:
        filepath (str, optional): Path to netflix_titles.csv. If None or not found,
                                 generates and loads a realistic dataset.

    Returns:
        pd.DataFrame: Cleaned and feature-engineered Netflix dataframe.
    """
    if filepath is None or not os.path.exists(filepath):
        if filepath is None:
            filepath = DEFAULT_DATA_PATH

        if not os.path.exists(filepath):
            print(f"Dataset not found at '{filepath}'. Generating realistic Netflix dataset...")
            generate_sample_netflix_dataset(filepath)

    df = pd.read_csv(filepath)
    df_clean = df.copy()

    # 1. Handle Missing Values
    df_clean["director"] = df_clean["director"].fillna("Unknown Director")
    df_clean["cast"] = df_clean["cast"].fillna("Unknown Cast")
    df_clean["country"] = df_clean["country"].fillna("Unknown Country")
    df_clean["rating"] = df_clean["rating"].fillna(df_clean["rating"].mode()[0] if not df_clean["rating"].empty else "TV-MA")

    # 2. Date and Temporal Feature Extraction
    # Convert date_added to datetime
    df_clean["date_added"] = df_clean["date_added"].astype(str).str.strip()
    df_clean["date_added_dt"] = pd.to_datetime(df_clean["date_added"], format="mixed", errors="coerce")

    # Impute missing dates using release_year if needed
    mask_missing_date = df_clean["date_added_dt"].isna()
    df_clean.loc[mask_missing_date, "date_added_dt"] = pd.to_datetime(
        df_clean.loc[mask_missing_date, "release_year"].astype(str) + "-01-01", errors="coerce"
    )

    df_clean["year_added"] = df_clean["date_added_dt"].dt.year.fillna(df_clean["release_year"]).astype(int)
    df_clean["month_added"] = df_clean["date_added_dt"].dt.month.fillna(1).astype(int)
    df_clean["month_name_added"] = df_clean["date_added_dt"].dt.month_name().fillna("January")
    df_clean["day_added"] = df_clean["date_added_dt"].dt.day_name().fillna("Unknown")

    # 3. Content Delay / Lag
    df_clean["release_to_added_delay"] = df_clean["year_added"] - df_clean["release_year"]
    df_clean["release_to_added_delay"] = df_clean["release_to_added_delay"].apply(lambda x: max(0, x))

    # 4. Duration Parsing
    # Duration contains "90 min" for Movies or "2 Seasons" for TV Shows
    df_clean["duration_clean"] = df_clean["duration"].fillna("0 min")
    df_clean["duration_num"] = df_clean["duration_clean"].str.extract(r"(\d+)").fillna(0).astype(int)
    df_clean["duration_unit"] = df_clean["duration_clean"].apply(
        lambda x: "Season" if "season" in str(x).lower() else "min"
    )

    # 5. Rating & Target Audience Categorization
    df_clean["target_audience"] = df_clean["rating"].map(RATING_MAP).fillna("Adults")

    # 6. Primary Country & Primary Genre
    df_clean["primary_country"] = df_clean["country"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )
    df_clean["primary_genre"] = df_clean["listed_in"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )

    # 7. Word Count of Description
    df_clean["description_word_count"] = df_clean["description"].fillna("").apply(lambda x: len(str(x).split()))

    return df_clean


def get_exploded_feature(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Splits multi-value comma-separated strings in a column and returns an exploded dataframe.
    """
    temp_df = df.copy()
    temp_df[column] = temp_df[column].astype(str).str.split(",")
    exploded = temp_df.explode(column)
    exploded[column] = exploded[column].str.strip()
    exploded = exploded[~exploded[column].isin(["", "Unknown", f"Unknown {column.capitalize()}", "nan"])]
    return exploded
