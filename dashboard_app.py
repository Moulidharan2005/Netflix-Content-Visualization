"""
dashboard_app.py - Interactive Netflix Content Analytics Dashboard
Built with Streamlit and Plotly for real-time exploratory data analysis.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import load_and_preprocess_data, get_exploded_feature
from src.recommender import NetflixRecommender
from src.nlp_analysis import analyze_sentiment, extract_latent_topics
from src.theme import (
    NETFLIX_RED,
    NETFLIX_DARK_RED,
    NETFLIX_BLACK,
    NETFLIX_CARD_BG,
    NETFLIX_BORDER,
    NETFLIX_WHITE,
    NETFLIX_MUTED,
    MOVIE_TV_PALETTE,
    AUDIENCE_PALETTE,
    get_plotly_layout,
)

# Page configuration
st.set_page_config(
    page_title="Netflix Content Analytics | Data Science EDA",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Netflix Dark Aesthetic
st.markdown(f"""
<style>
    .stApp {{
        background-color: {NETFLIX_BLACK};
        color: {NETFLIX_WHITE};
    }}
    .css-1d391kg, .css-12oz5g7 {{
        background-color: {NETFLIX_CARD_BG};
    }}
    .metric-card {{
        background: linear-gradient(135deg, #1f1f1f 0%, #141414 100%);
        border: 1px solid {NETFLIX_BORDER};
        border-left: 4px solid {NETFLIX_RED};
        padding: 18px 20px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }}
    .metric-title {{
        font-size: 0.85rem;
        color: {NETFLIX_MUTED};
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }}
    .metric-val {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {NETFLIX_WHITE};
    }}
    .metric-sub {{
        font-size: 0.8rem;
        color: #46D369;
        margin-top: 4px;
    }}
    h1, h2, h3 {{
        color: {NETFLIX_WHITE} !important;
        font-family: 'Segoe UI', sans-serif;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: #222222;
        border-radius: 4px;
        color: #8C8C8C;
        padding: 8px 16px;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {NETFLIX_RED} !important;
        color: white !important;
    }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_root, "data", "netflix_titles.csv")
    return load_and_preprocess_data(data_path)


df_raw = load_data()

# ----------------- SIDEBAR FILTERS -----------------
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg", width=180)
st.sidebar.markdown("### **Content Filters**")

# Filter: Type
type_options = ["All", "Movie", "TV Show"]
selected_type = st.sidebar.selectbox("Content Type", type_options, index=0)

# Filter: Year Added Range
min_year_added = int(df_raw["year_added"].min())
max_year_added = int(df_raw["year_added"].max())
selected_year_added = st.sidebar.slider(
    "Year Added to Netflix",
    min_value=min_year_added,
    max_value=max_year_added,
    value=(min_year_added, max_year_added),
)

# Filter: Release Year Range
min_rel = int(df_raw["release_year"].min())
max_rel = int(df_raw["release_year"].max())
selected_release_year = st.sidebar.slider(
    "Original Release Year",
    min_value=min_rel,
    max_value=max_rel,
    value=(max(1990, min_rel), max_rel),
)

# Filter: Target Audience
all_audiences = ["Adults", "Teens", "Older Kids", "Little Kids"]
selected_audiences = st.sidebar.multiselect("Audience Maturity", all_audiences, default=all_audiences)

# Filter: Top Countries
exploded_country = get_exploded_feature(df_raw, "country")
top_countries_list = exploded_country["country"].value_counts().head(20).index.tolist()
selected_countries = st.sidebar.multiselect("Country of Origin", top_countries_list, default=[])

# Apply filters
df = df_raw.copy()
if selected_type != "All":
    df = df[df["type"] == selected_type]

df = df[
    (df["year_added"] >= selected_year_added[0]) & (df["year_added"] <= selected_year_added[1]) &
    (df["release_year"] >= selected_release_year[0]) & (df["release_year"] <= selected_release_year[1]) &
    (df["target_audience"].isin(selected_audiences))
]

if selected_countries:
    df = df[df["country"].apply(lambda c: any(sc in str(c) for sc in selected_countries))]

# ----------------- MAIN DASHBOARD -----------------
st.title("🎬 Netflix Content Visualization & EDA")
st.markdown("An interactive Data Science dashboard exploring content distribution, global footprint, audience demographics, and streaming trends.")

# --- TOP METRIC CARDS ---
m1, m2, m3, m4 = st.columns(4)
total_titles = len(df)
movies_cnt = (df["type"] == "Movie").sum()
tv_cnt = (df["type"] == "TV Show").sum()
movie_share = (movies_cnt / total_titles * 100) if total_titles > 0 else 0

top_genre_s = get_exploded_feature(df, "listed_in")["listed_in"].mode()
top_genre = top_genre_s.iloc[0] if not top_genre_s.empty else "N/A"

movies_df = df[df["type"] == "Movie"]
avg_movie_len = movies_df["duration_num"].mean() if not movies_df.empty else 0

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Catalog Titles in View</div>
        <div class="metric-val">{total_titles:,}</div>
        <div class="metric-sub">{total_titles / len(df_raw) * 100:.1f}% of total catalog</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Content Composition</div>
        <div class="metric-val">{movies_cnt:,} <span style="font-size: 1rem; color: #8C8C8C;">Movies</span></div>
        <div class="metric-sub">{movie_share:.1f}% Movies | {100 - movie_share:.1f}% TV</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Leading Category</div>
        <div class="metric-val" style="font-size: 1.35rem; line-height: 1.4;">{top_genre[:22]}</div>
        <div class="metric-sub">Most frequent genre</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Avg Movie Duration</div>
        <div class="metric-val">{avg_movie_len:.0f} <span style="font-size: 1rem; color: #8C8C8C;">mins</span></div>
        <div class="metric-sub">Feature film runtime</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- TABS FOR IN-DEPTH ANALYSIS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Catalog Trends",
    "🌍 Global Footprint",
    "🎭 Genres & Ratings",
    "⏱ Runtime & Lag",
    "🔍 Catalog Explorer",
    "🎯 AI Recommender & NLP"
])

layout_theme = get_plotly_layout()

# ================= TAB 1 =================
with tab1:
    st.subheader("Temporal Dynamics & Content Growth")
    c1, c2 = st.columns([1, 1.5])

    with c1:
        # Donut Chart
        type_counts = df["type"].value_counts()
        fig_donut = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            hole=0.5,
            color=type_counts.index,
            color_discrete_map=MOVIE_TV_PALETTE,
            title="Movies vs TV Shows Share"
        )
        fig_donut.update_layout(**layout_theme)
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        # Yearly Additions
        yearly = df.groupby(["year_added", "type"]).size().reset_index(name="count")
        fig_yearly = px.line(
            yearly,
            x="year_added",
            y="count",
            color="type",
            markers=True,
            color_discrete_map=MOVIE_TV_PALETTE,
            title="Annual Content Additions to Netflix"
        )
        fig_yearly.update_layout(**layout_theme)
        st.plotly_chart(fig_yearly, use_container_width=True)

    # Seasonality Month vs Year
    st.subheader("Release Seasonality by Month")
    month_order = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    recent_years = sorted(df["year_added"].unique())[-7:]
    pivot_month = df[df["year_added"].isin(recent_years)].pivot_table(
        index="month_name_added", columns="year_added", values="show_id", aggfunc="count", fill_value=0
    ).reindex(month_order)

    fig_heat = px.imshow(
        pivot_month,
        labels=dict(x="Year Added", y="Month Added", color="Titles"),
        x=pivot_month.columns,
        y=pivot_month.index,
        color_continuous_scale="Reds",
        title="Monthly Content Release Heatmap"
    )
    fig_heat.update_layout(**layout_theme)
    st.plotly_chart(fig_heat, use_container_width=True)

# ================= TAB 2 =================
with tab2:
    st.subheader("International Production Footprint")
    exploded_c = get_exploded_feature(df, "country")
    country_counts = exploded_c["country"].value_counts().reset_index()
    country_counts.columns = ["country", "count"]

    # Choropleth Map
    fig_map = px.choropleth(
        country_counts,
        locations="country",
        locationmode="country names",
        color="count",
        hover_name="country",
        color_continuous_scale="Reds",
        title="Global Distribution of Netflix Titles"
    )
    fig_map.update_layout(**layout_theme, geo=dict(bgcolor=NETFLIX_BLACK, showframe=False, showcoastlines=True, coastlinecolor=NETFLIX_BORDER))
    st.plotly_chart(fig_map, use_container_width=True)

    # Top Countries Bar Chart
    top_10_countries = country_counts.head(12)
    fig_c_bar = px.bar(
        top_10_countries,
        x="count",
        y="country",
        orientation="h",
        color="count",
        color_continuous_scale="Reds",
        title="Top 12 Producing Countries"
    )
    fig_c_bar.update_layout(**layout_theme, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_c_bar, use_container_width=True)

# ================= TAB 3 =================
with tab3:
    st.subheader("Genre Landscape & Audience Demographics")
    g1, g2 = st.columns(2)

    with g1:
        exploded_g = get_exploded_feature(df, "listed_in")
        top_genres_df = exploded_g["listed_in"].value_counts().head(12).reset_index()
        top_genres_df.columns = ["genre", "count"]
        fig_genre = px.bar(
            top_genres_df,
            x="count",
            y="genre",
            orientation="h",
            color_discrete_sequence=[NETFLIX_RED],
            title="Top 12 Most Common Genres"
        )
        fig_genre.update_layout(**layout_theme, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_genre, use_container_width=True)

    with g2:
        # Audience Maturity
        aud_df = df.groupby(["target_audience", "type"]).size().reset_index(name="count")
        fig_aud = px.bar(
            aud_df,
            x="target_audience",
            y="count",
            color="type",
            barmode="group",
            color_discrete_map=MOVIE_TV_PALETTE,
            title="Target Audience Maturity Breakdown"
        )
        fig_aud.update_layout(**layout_theme)
        st.plotly_chart(fig_aud, use_container_width=True)

# ================= TAB 4 =================
with tab4:
    st.subheader("Duration, Bingeability & Acquisition Delay")
    d1, d2 = st.columns(2)

    with d1:
        if not movies_df.empty:
            fig_dur = px.histogram(
                movies_df[movies_df["duration_num"] > 0],
                x="duration_num",
                nbins=35,
                color_discrete_sequence=[NETFLIX_RED],
                title="Movie Runtime Distribution (Minutes)"
            )
            fig_dur.update_layout(**layout_theme, xaxis_title="Runtime (Minutes)", yaxis_title="Number of Movies")
            st.plotly_chart(fig_dur, use_container_width=True)

    with d2:
        tv_df = df[df["type"] == "TV Show"]
        if not tv_df.empty:
            seasons_df = tv_df["duration_num"].value_counts().reset_index()
            seasons_df.columns = ["seasons", "count"]
            seasons_df["seasons_label"] = seasons_df["seasons"].apply(lambda s: f"{s} Season{'s' if s > 1 else ''}")
            fig_seasons = px.bar(
                seasons_df.sort_values("seasons"),
                x="seasons_label",
                y="count",
                color_discrete_sequence=["#3D84E6"],
                title="TV Show Season Count Distribution"
            )
            fig_seasons.update_layout(**layout_theme, xaxis_title="Season Span", yaxis_title="TV Show Count")
            st.plotly_chart(fig_seasons, use_container_width=True)

    # Acquisition Lag
    st.subheader("Content Acquisition Lag (Release to Netflix Addition)")
    fig_delay = px.box(
        df[(df["release_to_added_delay"] >= 0) & (df["release_to_added_delay"] <= 30)],
        x="type",
        y="release_to_added_delay",
        color="type",
        color_discrete_map=MOVIE_TV_PALETTE,
        title="Delay (in Years) Between Original Release and Streaming Debut"
    )
    fig_delay.update_layout(**layout_theme, yaxis_title="Years to Streaming")
    st.plotly_chart(fig_delay, use_container_width=True)

# ================= TAB 5 =================
with tab5:
    st.subheader("Interactive Catalog Search & Explorer")
    search_query = st.text_input("🔍 Search by Title, Director, Cast, or Description", placeholder="e.g. Nolan, Drama, Inception...")

    search_df = df.copy()
    if search_query:
        mask = (
            search_df["title"].str.contains(search_query, case=False, na=False) |
            search_df["director"].str.contains(search_query, case=False, na=False) |
            search_df["cast"].str.contains(search_query, case=False, na=False) |
            search_df["description"].str.contains(search_query, case=False, na=False)
        )
        search_df = search_df[mask]

    st.write(f"Showing **{len(search_df):,}** matching titles:")
    display_cols = ["title", "type", "release_year", "rating", "duration", "country", "listed_in", "date_added"]
    st.dataframe(search_df[display_cols], use_container_width=True, height=400)

# ================= TAB 6 =================
with tab6:
    st.subheader("🎯 Machine Learning Content Recommender & NLP Topic Discovery")

    rec_col1, rec_col2 = st.columns([1, 1])

    with rec_col1:
        st.markdown("### **Content-Based Recommendation Engine**")
        st.caption("Powered by TF-IDF Feature Extraction & Cosine Similarity across Plot Synopses, Genres, Directors & Cast.")

        @st.cache_resource
        def get_recommender(data):
            return NetflixRecommender(data)

        recommender = get_recommender(df_raw)
        title_list = sorted(df_raw["title"].unique().tolist())
        selected_rec_title = st.selectbox("Select a Netflix Title to find similar content:", title_list, index=0)
        num_recs = st.slider("Number of Recommendations", min_value=3, max_value=10, value=5)

        if st.button("Generate Recommendations", type="primary"):
            recs = recommender.recommend(selected_rec_title, top_n=num_recs)
            if not recs.empty:
                st.success(f"Top {len(recs)} Recommendations for **{selected_rec_title}**:")
                for _, r in recs.iterrows():
                    with st.expander(f"🎬 {r['title']} ({r['release_year']}) — Similarity: {r['similarity_score']}"):
                        st.markdown(f"**Type:** {r['type']} | **Rating:** {r['rating']} | **Duration:** {r['duration']}")
                        st.markdown(f"**Genres:** {r['listed_in']}")
                        st.markdown(f"**Synopsis:** {r['description']}")
            else:
                st.warning("No close recommendations found.")

    with rec_col2:
        st.markdown("### **NLP Latent Narrative Themes (NMF)**")
        st.caption("Discovers underlying story patterns and keywords from thousands of Netflix synopses.")

        topics = extract_latent_topics(df_raw, num_topics=5, top_words_per_topic=6)
        for t in topics:
            st.markdown(f"**{t['topic_id']}**: `{t['keywords']}`")

        st.markdown("---")
        st.markdown("### **Synopsis Story Tone & Polarity**")
        sentiments = [analyze_sentiment(desc)["sentiment_label"] for desc in df_raw["description"].dropna()]
        sentiment_counts = pd.Series(sentiments).value_counts().reset_index()
        sentiment_counts.columns = ["Tone", "Count"]

        fig_sent = px.pie(
            sentiment_counts,
            values="Count",
            names="Tone",
            hole=0.4,
            color="Tone",
            color_discrete_map={
                "Dark / Suspenseful": NETFLIX_RED,
                "Positive / Uplifting": "#46D369",
                "Neutral / Balanced": "#3D84E6"
            },
            title="Narrative Polarity Distribution"
        )
        fig_sent.update_layout(**layout_theme)
        st.plotly_chart(fig_sent, use_container_width=True)

