"""
visualizer.py - High-Impact Static Visualizations & Publication-Ready EDA Charts
Generates rich, brand-themed Matplotlib and Seaborn visualization figures for Data Science.
"""

import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS

from src.theme import (
    apply_netflix_theme,
    NETFLIX_RED,
    NETFLIX_DARK_RED,
    NETFLIX_LIGHT_RED,
    NETFLIX_BLACK,
    NETFLIX_CARD_BG,
    NETFLIX_BORDER,
    NETFLIX_WHITE,
    NETFLIX_MUTED,
    NETFLIX_PALETTE,
    MOVIE_TV_PALETTE,
    AUDIENCE_PALETTE,
)
from src.data_loader import get_exploded_feature


def save_or_show(fig, save_path: str = None, dpi: int = 300):
    """Utility to format, save high-resolution figure, or display."""
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
        print(f" Saved figure: {save_path}")
    plt.close(fig)


def plot_executive_summary_dashboard(df: pd.DataFrame, save_path: str = None):
    """
    Creates a 4-in-1 Executive EDA Master Dashboard figure.
    """
    apply_netflix_theme()
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("NETFLIX CONTENT CATALOG - EXECUTIVE EDA DASHBOARD", fontsize=20, weight="bold", color=NETFLIX_RED, y=0.98)

    # 1. Top-Left: Content Type Donut Chart
    ax1 = axes[0, 0]
    type_counts = df["type"].value_counts()
    colors = [MOVIE_TV_PALETTE.get(t, NETFLIX_RED) for t in type_counts.index]
    wedges, texts, autotexts = ax1.pie(
        type_counts,
        labels=type_counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        wedgeprops=dict(width=0.42, edgecolor=NETFLIX_BLACK, linewidth=3),
        pctdistance=0.75,
        textprops=dict(color=NETFLIX_WHITE, weight="bold", fontsize=11),
    )
    for at in autotexts:
        at.set_color(NETFLIX_WHITE)
        at.set_fontsize(12)
    ax1.set_title("Catalog Composition: Movies vs TV Shows", pad=15)
    # Add center text
    total_titles = len(df)
    ax1.text(0, 0, f"Total\n{total_titles:,}\nTitles", ha="center", va="center", fontsize=13, weight="bold", color=NETFLIX_WHITE)

    # 2. Top-Right: Content Added Over Years (Stacked Area / Line)
    ax2 = axes[0, 1]
    df_yearly = df[df["year_added"] >= 2012].groupby(["year_added", "type"]).size().unstack(fill_value=0)
    if not df_yearly.empty:
        years = df_yearly.index
        ax2.plot(years, df_yearly.get("Movie", [0]*len(years)), color=NETFLIX_RED, marker="o", linewidth=2.5, label="Movies")
        ax2.plot(years, df_yearly.get("TV Show", [0]*len(years)), color="#3D84E6", marker="s", linewidth=2.5, label="TV Shows")
        ax2.fill_between(years, df_yearly.get("Movie", [0]*len(years)), color=NETFLIX_RED, alpha=0.25)
        ax2.fill_between(years, df_yearly.get("TV Show", [0]*len(years)), color="#3D84E6", alpha=0.25)
        ax2.set_title("Content Additions Over Time (2012 - Present)")
        ax2.set_xlabel("Year Added")
        ax2.set_ylabel("Number of Titles Added")
        ax2.legend(loc="upper left")
        ax2.set_xticks(years)
        ax2.tick_params(axis="x", rotation=45)

    # 3. Bottom-Left: Top 8 Content Producing Countries
    ax3 = axes[1, 0]
    exploded_country = get_exploded_feature(df, "country")
    top_countries = exploded_country["country"].value_counts().head(8).index
    country_type_df = exploded_country[exploded_country["country"].isin(top_countries)].groupby(["country", "type"]).size().unstack(fill_value=0)
    country_type_df = country_type_df.loc[top_countries[::-1]]  # Reverse for ascending horizontal plot

    y_pos = np.arange(len(country_type_df))
    p1 = ax3.barh(y_pos, country_type_df.get("Movie", [0]*len(y_pos)), color=NETFLIX_RED, label="Movies", edgecolor=NETFLIX_BLACK)
    p2 = ax3.barh(y_pos, country_type_df.get("TV Show", [0]*len(y_pos)), left=country_type_df.get("Movie", [0]*len(y_pos)), color="#3D84E6", label="TV Shows", edgecolor=NETFLIX_BLACK)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(country_type_df.index)
    ax3.set_title("Top 8 Content-Producing Countries")
    ax3.set_xlabel("Catalog Titles Count")
    ax3.legend(loc="lower right")

    # 4. Bottom-Right: Target Audience Distribution
    ax4 = axes[1, 1]
    audience_counts = df.groupby(["target_audience", "type"]).size().unstack(fill_value=0)
    audience_order = ["Adults", "Teens", "Older Kids", "Little Kids"]
    audience_order = [a for a in audience_order if a in audience_counts.index]
    audience_counts = audience_counts.loc[audience_order]

    x = np.arange(len(audience_order))
    width = 0.35
    ax4.bar(x - width/2, audience_counts.get("Movie", [0]*len(x)), width, label="Movies", color=NETFLIX_RED, edgecolor=NETFLIX_BLACK)
    ax4.bar(x + width/2, audience_counts.get("TV Show", [0]*len(x)), width, label="TV Shows", color="#3D84E6", edgecolor=NETFLIX_BLACK)
    ax4.set_xticks(x)
    ax4.set_xticklabels(audience_order)
    ax4.set_title("Target Audience Segmentation")
    ax4.set_xlabel("Audience Category")
    ax4.set_ylabel("Titles Count")
    ax4.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_content_growth_and_seasonality(df: pd.DataFrame, save_path: str = None):
    """
    Plots temporal addition patterns including yearly growth and month-of-year heatmap.
    """
    apply_netflix_theme()
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])

    fig.suptitle("TEMPORAL DYNAMICS & CONTENT RELEASE PATTERNS", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    # 1. Yearly Additions Cumulative & Annual
    ax1 = fig.add_subplot(gs[0, :])
    df_valid = df[df["year_added"] >= 2012].copy()
    yearly_type = df_valid.groupby(["year_added", "type"]).size().unstack(fill_value=0)

    years = yearly_type.index
    bar_width = 0.38
    x_idx = np.arange(len(years))

    ax1.bar(x_idx - bar_width/2, yearly_type.get("Movie", [0]*len(years)), width=bar_width, color=NETFLIX_RED, label="Movies Added", edgecolor=NETFLIX_BLACK)
    ax1.bar(x_idx + bar_width/2, yearly_type.get("TV Show", [0]*len(years)), width=bar_width, color="#3D84E6", label="TV Shows Added", edgecolor=NETFLIX_BLACK)

    # Annotate totals
    for i in range(len(years)):
        tot = yearly_type.iloc[i].sum()
        ax1.text(i, max(yearly_type.iloc[i]) + 8, f"{tot:,}", ha="center", va="bottom", fontsize=10, weight="bold", color=NETFLIX_WHITE)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(years)
    ax1.set_title("Annual Content Releases on Netflix by Type", pad=12)
    ax1.set_xlabel("Year Added")
    ax1.set_ylabel("Count of Titles Added")
    ax1.legend(loc="upper left")

    # 2. Seasonality - Monthly Release Volume
    ax2 = fig.add_subplot(gs[1, 0])
    month_order = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    monthly_counts = df_valid["month_name_added"].value_counts().reindex(month_order).fillna(0)

    bars = ax2.bar(range(12), monthly_counts.values, color=NETFLIX_RED, edgecolor=NETFLIX_BLACK)
    # Highlight peak month
    peak_idx = int(np.argmax(monthly_counts.values))
    bars[peak_idx].set_color("#FFC837")

    ax2.set_xticks(range(12))
    ax2.set_xticklabels([m[:3] for m in month_order], rotation=0)
    ax2.set_title("Content Additions by Month of Year", pad=12)
    ax2.set_ylabel("Total Additions")

    # 3. Year vs Month Heatmap Matrix
    ax3 = fig.add_subplot(gs[1, 1])
    recent_years = sorted(df_valid["year_added"].unique())[-6:]
    heatmap_data = df_valid[df_valid["year_added"].isin(recent_years)].pivot_table(
        index="month_name_added", columns="year_added", values="show_id", aggfunc="count", fill_value=0
    ).reindex(month_order)

    sns.heatmap(
        heatmap_data,
        cmap="Reds",
        annot=True,
        fmt="d",
        linewidths=0.8,
        linecolor=NETFLIX_BLACK,
        cbar_kws={"label": "Titles Added"},
        ax=ax3,
    )
    ax3.set_title("Monthly Additions Heatmap (Recent Years)", pad=12)
    ax3.set_ylabel("Month")
    ax3.set_xlabel("Year Added")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_geographical_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Plots the international content landscape across top producing countries.
    """
    apply_netflix_theme()
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle("GLOBAL CONTENT PRODUCTION FOOTPRINT", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    exploded_country = get_exploded_feature(df, "country")
    top_15 = exploded_country["country"].value_counts().head(15)

    # 1. Horizontal Bar Chart of Top 15 Countries
    ax1 = axes[0]
    sns.barplot(
        x=top_15.values,
        y=top_15.index,
        hue=top_15.index,
        palette="Reds_r",
        legend=False,
        ax=ax1
    )
    for i, v in enumerate(top_15.values):
        ax1.text(v + 5, i, f"{v:,} ({v/len(df)*100:.1f}%)", va="center", fontsize=9, color=NETFLIX_WHITE, weight="bold")

    ax1.set_title("Top 15 Countries by Content Count")
    ax1.set_xlabel("Number of Titles")
    ax1.set_ylabel("Country")

    # 2. Movie vs TV Ratio in Top 10 Countries
    ax2 = axes[1]
    top_10 = top_15.head(10).index
    country_ratio = exploded_country[exploded_country["country"].isin(top_10)].groupby(["country", "type"]).size().unstack(fill_value=0)
    country_ratio_pct = country_ratio.div(country_ratio.sum(axis=1), axis=0) * 100
    country_ratio_pct = country_ratio_pct.loc[top_10[::-1]]

    y_pos = np.arange(len(top_10))
    ax2.barh(y_pos, country_ratio_pct.get("Movie", 0), color=NETFLIX_RED, label="Movie %", edgecolor=NETFLIX_BLACK)
    ax2.barh(y_pos, country_ratio_pct.get("TV Show", 0), left=country_ratio_pct.get("Movie", 0), color="#3D84E6", label="TV Show %", edgecolor=NETFLIX_BLACK)

    for i in range(len(top_10)):
        m_pct = country_ratio_pct["Movie"].iloc[i] if "Movie" in country_ratio_pct else 0
        tv_pct = country_ratio_pct["TV Show"].iloc[i] if "TV Show" in country_ratio_pct else 0
        if m_pct > 15:
            ax2.text(m_pct / 2, i, f"{m_pct:.0f}%", ha="center", va="center", color=NETFLIX_WHITE, weight="bold")
        if tv_pct > 15:
            ax2.text(m_pct + tv_pct / 2, i, f"{tv_pct:.0f}%", ha="center", va="center", color=NETFLIX_WHITE, weight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(country_ratio_pct.index)
    ax2.set_title("Content Type Ratio in Top 10 Countries (%)")
    ax2.set_xlabel("Percentage (%)")
    ax2.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_genre_landscape(df: pd.DataFrame, save_path: str = None):
    """
    Plots the most popular genres for Movies and TV Shows.
    """
    apply_netflix_theme()
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle("GENRE & CONTENT CATEGORY LANDSCAPE", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    exploded_genres = get_exploded_feature(df, "listed_in")

    # Movies Top Genres
    ax1 = axes[0]
    movie_genres = exploded_genres[exploded_genres["type"] == "Movie"]["listed_in"].value_counts().head(12)
    sns.barplot(x=movie_genres.values, y=movie_genres.index, ax=ax1, color=NETFLIX_RED)
    for i, v in enumerate(movie_genres.values):
        ax1.text(v + 3, i, f"{v:,}", va="center", fontsize=9, color=NETFLIX_WHITE, weight="bold")
    ax1.set_title("Top 12 Movie Genres")
    ax1.set_xlabel("Number of Titles")

    # TV Shows Top Genres
    ax2 = axes[1]
    tv_genres = exploded_genres[exploded_genres["type"] == "TV Show"]["listed_in"].value_counts().head(12)
    sns.barplot(x=tv_genres.values, y=tv_genres.index, ax=ax2, color="#3D84E6")
    for i, v in enumerate(tv_genres.values):
        ax2.text(v + 2, i, f"{v:,}", va="center", fontsize=9, color=NETFLIX_WHITE, weight="bold")
    ax2.set_title("Top 12 TV Show Genres")
    ax2.set_xlabel("Number of Titles")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_ratings_and_maturity(df: pd.DataFrame, save_path: str = None):
    """
    Plots distribution of content ratings and audience maturity groups.
    """
    apply_netflix_theme()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("CONTENT RATINGS & AUDIENCE MATURITY ANALYSIS", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    # 1. Detailed Rating Breakdown
    ax1 = axes[0]
    rating_order = df["rating"].value_counts().index
    rating_df = df.groupby(["rating", "type"]).size().unstack(fill_value=0).reindex(rating_order)

    x = np.arange(len(rating_order))
    width = 0.4
    ax1.bar(x - width/2, rating_df.get("Movie", [0]*len(x)), width, label="Movies", color=NETFLIX_RED, edgecolor=NETFLIX_BLACK)
    ax1.bar(x + width/2, rating_df.get("TV Show", [0]*len(x)), width, label="TV Shows", color="#3D84E6", edgecolor=NETFLIX_BLACK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(rating_order, rotation=45)
    ax1.set_title("Distribution Across Specific Age Ratings")
    ax1.set_xlabel("Rating Certificate")
    ax1.set_ylabel("Count")
    ax1.legend(loc="upper right")

    # 2. Audience Segment Donut
    ax2 = axes[1]
    audience_counts = df["target_audience"].value_counts()
    aud_colors = [AUDIENCE_PALETTE.get(a, NETFLIX_MUTED) for a in audience_counts.index]

    wedges, texts, autotexts = ax2.pie(
        audience_counts,
        labels=audience_counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=aud_colors,
        wedgeprops=dict(width=0.45, edgecolor=NETFLIX_BLACK, linewidth=2),
        pctdistance=0.75,
        textprops=dict(color=NETFLIX_WHITE, weight="bold", fontsize=11),
    )
    for at in autotexts:
        at.set_color(NETFLIX_WHITE)
    ax2.set_title("Overall Catalog Target Demographic Share")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_duration_and_bingeability(df: pd.DataFrame, save_path: str = None):
    """
    Analyzes movie runtime distribution and TV show season distributions.
    """
    apply_netflix_theme()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("DURATION & BINGEABILITY METRICS", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    # 1. Movie Duration Distribution
    ax1 = axes[0]
    movies = df[df["type"] == "Movie"]
    movie_durations = movies[movies["duration_num"] > 0]["duration_num"]

    if not movie_durations.empty:
        sns.histplot(movie_durations, bins=30, kde=True, color=NETFLIX_RED, ax=ax1, edgecolor=NETFLIX_BLACK, alpha=0.6)
        mean_dur = movie_durations.mean()
        median_dur = movie_durations.median()
        ax1.axvline(mean_dur, color="#FFC837", linestyle="--", linewidth=2, label=f"Mean: {mean_dur:.1f} min")
        ax1.axvline(median_dur, color="#46D369", linestyle="-.", linewidth=2, label=f"Median: {median_dur:.1f} min")
        ax1.set_title("Movie Duration Distribution (Minutes)")
        ax1.set_xlabel("Runtime (Minutes)")
        ax1.set_ylabel("Frequency")
        ax1.legend(loc="upper right")

    # 2. TV Show Seasons Distribution
    ax2 = axes[1]
    tv_shows = df[df["type"] == "TV Show"]
    tv_seasons = tv_shows["duration_num"].value_counts().sort_index()

    if not tv_seasons.empty:
        bars = ax2.bar(tv_seasons.index.astype(str), tv_seasons.values, color="#3D84E6", edgecolor=NETFLIX_BLACK)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:,}", ha="center", va="bottom", fontsize=10, weight="bold")
        ax2.set_title("TV Show Season Span (Single vs Multi-Season)")
        ax2.set_xlabel("Number of Seasons")
        ax2.set_ylabel("Number of TV Shows")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_release_to_addition_lag(df: pd.DataFrame, save_path: str = None):
    """
    Plots the lag between original release year and addition to Netflix.
    """
    apply_netflix_theme()
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle("CONTENT ACQUISITION LAG (Release Year to Netflix Addition)", fontsize=16, weight="bold", color=NETFLIX_RED, y=0.98)

    valid_delay = df[(df["release_to_added_delay"] >= 0) & (df["release_to_added_delay"] <= 25)]

    sns.boxplot(
        x="type",
        y="release_to_added_delay",
        hue="type",
        data=valid_delay,
        palette=MOVIE_TV_PALETTE,
        legend=False,
        ax=ax,
        boxprops=dict(edgecolor=NETFLIX_WHITE),
        medianprops=dict(color="#FFC837", linewidth=2.5),
        whiskerprops=dict(color=NETFLIX_MUTED),
        capprops=dict(color=NETFLIX_MUTED)
    )

    ax.set_title("Delay (in Years) from Theatrical / Original Air Date to Netflix Streaming", pad=12)
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Delay (Years)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def plot_wordcloud_and_nlp(df: pd.DataFrame, save_path: str = None):
    """
    Generates a high-resolution WordCloud of Netflix plot descriptions.
    """
    apply_netflix_theme()
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.suptitle("PLOT DESCRIPTION KEYWORD CLOUD & THEMATIC HIGHLIGHTS", fontsize=18, weight="bold", color=NETFLIX_RED, y=0.98)

    custom_stopwords = set(STOPWORDS)
    custom_stopwords.update(["life", "one", "two", "find", "finds", "new", "world", "young", "family", "story", "man", "woman", "take", "takes"])

    text = " ".join(df["description"].dropna().tolist())

    def red_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        palette = [NETFLIX_RED, NETFLIX_LIGHT_RED, NETFLIX_WHITE, "#FFC837", "#8C8C8C", "#B81D24"]
        return np.random.choice(palette)

    wc = WordCloud(
        background_color=NETFLIX_BLACK,
        stopwords=custom_stopwords,
        max_words=180,
        width=1600,
        height=800,
        random_state=42,
        color_func=red_color_func,
    ).generate(text)

    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_or_show(fig, save_path)


def generate_all_visualizations(df: pd.DataFrame, output_dir: str = "output"):
    """
    Executes the full visualization suite and saves all figures to the output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print(f"Generating publication-ready Netflix EDA visualizations...")
    print(f"Destination folder: {os.path.abspath(output_dir)}")
    print("=" * 60)

    plot_executive_summary_dashboard(df, os.path.join(output_dir, "01_executive_eda_dashboard.png"))
    plot_content_growth_and_seasonality(df, os.path.join(output_dir, "02_temporal_trends_seasonality.png"))
    plot_geographical_distribution(df, os.path.join(output_dir, "03_global_production_footprint.png"))
    plot_genre_landscape(df, os.path.join(output_dir, "04_genre_landscape.png"))
    plot_ratings_and_maturity(df, os.path.join(output_dir, "05_ratings_and_maturity.png"))
    plot_duration_and_bingeability(df, os.path.join(output_dir, "06_duration_and_bingeability.png"))
    plot_release_to_addition_lag(df, os.path.join(output_dir, "07_acquisition_lag.png"))
    plot_wordcloud_and_nlp(df, os.path.join(output_dir, "08_description_wordcloud.png"))
    
    from src.nlp_analysis import plot_nlp_sentiment_analysis
    plot_nlp_sentiment_analysis(df, os.path.join(output_dir, "09_nlp_synopsis_sentiment.png"))

    print("\n All 9 visual analytical charts successfully generated and saved!")
