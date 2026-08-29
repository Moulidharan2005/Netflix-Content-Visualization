"""
theme.py - Netflix Brand Visual Styling and Color Palettes
Provides consistent dark theme styling for Matplotlib, Seaborn, and Plotly.
"""

import matplotlib.pyplot as plt
import seaborn as sns

# Netflix Brand Palette Constants
NETFLIX_RED = "#E50914"
NETFLIX_DARK_RED = "#B81D24"
NETFLIX_LIGHT_RED = "#FF4D4D"
NETFLIX_BLACK = "#141414"
NETFLIX_CARD_BG = "#1F1F1F"
NETFLIX_BORDER = "#2E2E2E"
NETFLIX_WHITE = "#F5F5F1"
NETFLIX_MUTED = "#8C8C8C"
NETFLIX_GOLD = "#FFC837"
NETFLIX_CYAN = "#00C9FF"
NETFLIX_GREEN = "#46D369"
NETFLIX_PURPLE = "#9B51E0"

# Categorical Color Palettes
NETFLIX_PALETTE = [
    "#E50914",  # Netflix Red
    "#3D84E6",  # Vibrant Blue
    "#FFC837",  # Warm Gold
    "#46D369",  # Mint Green
    "#9B51E0",  # Purple
    "#FF7A00",  # Orange
    "#00C9FF",  # Cyan
    "#E5A93C",  # Amber
    "#FF4D4D",  # Coral
    "#B81D24",  # Dark Red
]

MOVIE_TV_PALETTE = {
    "Movie": "#E50914",
    "TV Show": "#3D84E6"
}

AUDIENCE_PALETTE = {
    "Adults": "#E50914",
    "Teens": "#FF7A00",
    "Older Kids": "#FFC837",
    "Little Kids": "#46D369"
}

def apply_netflix_theme():
    """
    Applies the custom Netflix dark theme to all subsequent Matplotlib and Seaborn plots.
    """
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": NETFLIX_BLACK,
        "axes.facecolor": NETFLIX_CARD_BG,
        "axes.edgecolor": NETFLIX_BORDER,
        "axes.labelcolor": NETFLIX_WHITE,
        "axes.labelsize": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.grid": True,
        "grid.color": NETFLIX_BORDER,
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "xtick.color": NETFLIX_MUTED,
        "ytick.color": NETFLIX_MUTED,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "text.color": NETFLIX_WHITE,
        "legend.facecolor": NETFLIX_CARD_BG,
        "legend.edgecolor": NETFLIX_BORDER,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica Neue", "Arial", "sans-serif"],
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
        "figure.autolayout": False,
        "savefig.facecolor": NETFLIX_BLACK,
        "savefig.edgecolor": NETFLIX_BLACK,
    })
    sns.set_theme(style="darkgrid", rc=plt.rcParams)


def get_plotly_layout():
    """
    Returns a dictionary of Plotly layout configurations matching the Netflix dark theme.
    """
    return {
        "paper_bgcolor": NETFLIX_BLACK,
        "plot_bgcolor": NETFLIX_CARD_BG,
        "font": {
            "family": "Segoe UI, DejaVu Sans, Helvetica, Arial, sans-serif",
            "color": NETFLIX_WHITE,
            "size": 12,
        },
        "xaxis": {
            "gridcolor": NETFLIX_BORDER,
            "linecolor": NETFLIX_BORDER,
            "zerolinecolor": NETFLIX_BORDER,
            "tickfont": {"color": NETFLIX_MUTED},
            "titlefont": {"color": NETFLIX_WHITE},
        },
        "yaxis": {
            "gridcolor": NETFLIX_BORDER,
            "linecolor": NETFLIX_BORDER,
            "zerolinecolor": NETFLIX_BORDER,
            "tickfont": {"color": NETFLIX_MUTED},
            "titlefont": {"color": NETFLIX_WHITE},
        },
        "legend": {
            "bgcolor": "rgba(31, 31, 31, 0.8)",
            "bordercolor": NETFLIX_BORDER,
            "borderwidth": 1,
            "font": {"color": NETFLIX_WHITE},
        },
        "hoverlabel": {
            "bgcolor": NETFLIX_BLACK,
            "bordercolor": NETFLIX_RED,
            "font": {"color": NETFLIX_WHITE},
        },
    }
