import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(__file__))

from src.recommender import load_data, build_content_model, train_svd, get_hybrid_recs
from src.utils import fetch_poster, get_all_genres, filter_by_genre

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
    <style>
    .movie-title {
        font-size: 13px;
        font-weight: 600;
        text-align: center;
        margin-top: 6px;
        line-height: 1.3;
    }
    .genre-tag {
        font-size: 11px;
        color: gray;
        text-align: center;
    }
    .score-tag {
        font-size: 11px;
        color: #4CAF50;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_all():
    ratings, movies = load_data("data/ml-100k/")
    sim, idx_map = build_content_model(movies)
    model = train_svd(ratings)
    return ratings, movies, sim, idx_map, model


st.sidebar.title("🎬 Movie Discovery")
st.sidebar.markdown("Hybrid Recommendation System")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Recommendation type",
    ["By Movie Title", "By User ID"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Filter by genre**")

try:
    ratings, movies, sim, idx_map, model = load_all()
    all_genres = ["All"] + get_all_genres(movies)
    data_loaded = True
except Exception as e:
    st.error(f"Could not load data. Make sure ml-100k is in data/ folder.\n\nError: {e}")
    st.stop()
    data_loaded = False

genre_filter = st.sidebar.selectbox("Genre", all_genres)

n_recs = st.sidebar.slider("Number of recommendations", 5, 20, 10)

alpha = st.sidebar.slider(
    "CF weight (alpha)",
    0.0, 1.0, 0.7, 0.1,
    help="Higher = more collaborative filtering. Lower = more content based."
)

show_posters = st.sidebar.checkbox("Show movie posters (needs TMDB API key)", value=False)

st.sidebar.markdown("---")


st.title("🎬 Hybrid Movie Discovery Engine")

st.write(
    "Built to understand how recommendation systems work using collaborative filtering and content-based filtering."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Movies", len(movies))

with col2:
    st.metric("Users", ratings["userId"].nunique())

with col3:
    st.metric("Ratings", f"{len(ratings):,}")

with st.expander("Project Overview"):
    st.write(
        """
        This project combines multiple recommendation approaches:

        • Collaborative Filtering (SVD) to learn user preferences from rating history

        • Content-Based Filtering using TF-IDF and cosine similarity on movie metadata

        • Hybrid Ranking to balance user behaviour and movie similarity

        The goal was to understand how recommendation systems generate personalized suggestions using both user interactions and movie features.
        """
    )

st.markdown("---")

if mode == "By Movie Title":
    st.subheader("Find movies similar to one you like")

    all_titles = sorted(movies["title"].tolist())
    selected_title = st.selectbox("Pick a movie", all_titles)

    if st.button("Generate Recommendations", type="primary"):
        with st.spinner("Generating recommendations..."):
            # get recs using content based for title mode
            from src.recommender import get_content_recs
            recs = get_content_recs(selected_title, movies, sim, idx_map, n=n_recs * 2)

            if recs.empty:
                st.warning("no recommendations found for this movie")
            else:
                if genre_filter != "All":
                    recs = filter_by_genre(recs, genre_filter)

                recs = recs.head(n_recs)

                if recs.empty:
                    st.warning(f"no {genre_filter} movies found in recommendations. try a different genre filter.")
                else:
                    st.success(f"Generated {len(recs)} recommendations based on **{selected_title}**")

                    if show_posters:
                        cols_per_row = 5
                        for row_start in range(0, len(recs), cols_per_row):
                            row_movies = recs.iloc[row_start:row_start + cols_per_row]
                            cols = st.columns(len(row_movies))
                            for col, (_, movie) in zip(cols, row_movies.iterrows()):
                                with col:
                                    poster_url = fetch_poster(movie["title"])
                                    st.image(poster_url, use_column_width=True)
                                    st.markdown(f'<p class="movie-title">{movie["title"]}</p>', unsafe_allow_html=True)
                                    genres_short = " | ".join(movie["genres"].split("|")[:2])
                                    st.markdown(f'<p class="genre-tag">{genres_short}</p>', unsafe_allow_html=True)
                                    st.markdown(f'<p class="score-tag">score: {movie["score"]}</p>', unsafe_allow_html=True)
                    else:
                        # table view without posters
                        display_df = recs.copy()
                        display_df.index = display_df.index + 1
                        st.dataframe(
                            display_df,
                            use_container_width=True,
                            hide_index=False
                        )

else:
    st.subheader("Get personalized recommendations for a user")

    user_ids = sorted(ratings["userId"].unique().tolist())
    user_id = st.selectbox("Select User ID", user_ids)

    with st.expander("See this user's rating history"):
        user_hist = ratings[ratings["userId"] == user_id].merge(
            movies[["movieId", "title", "genres"]], on="movieId"
        ).sort_values("rating", ascending=False)
        st.dataframe(
            user_hist[["title", "genres", "rating"]].head(10).reset_index(drop=True),
            use_container_width=True
        )

    if st.button("Generate Recommendations", type="primary"):
        with st.spinner("Running hybrid recommendation model..."):
            recs = get_hybrid_recs(
                user_id, model, movies, ratings,
                sim, idx_map, alpha=alpha, n=n_recs * 2
            )

            if genre_filter != "All":
                recs = filter_by_genre(recs, genre_filter)

            recs = recs.head(n_recs)

            if recs.empty:
                st.warning("no recommendations found. try changing the genre filter.")
            else:
                st.success(f"Generated {len(recs)} personalized recommendations for User {user_id}")

                if show_posters:
                    cols_per_row = 5
                    for row_start in range(0, len(recs), cols_per_row):
                        row_movies = recs.iloc[row_start:row_start + cols_per_row]
                        cols = st.columns(len(row_movies))
                        for col, (_, movie) in zip(cols, row_movies.iterrows()):
                            with col:
                                poster_url = fetch_poster(movie["title"])
                                st.image(poster_url, use_column_width=True)
                                st.markdown(f'<p class="movie-title">{movie["title"]}</p>', unsafe_allow_html=True)
                                genres_short = " | ".join(movie["genres"].split("|")[:2])
                                st.markdown(f'<p class="genre-tag">{genres_short}</p>', unsafe_allow_html=True)
                                st.markdown(f'<p class="score-tag">score: {movie["score"]}</p>', unsafe_allow_html=True)
                else:
                    display_df = recs.copy()
                    display_df.index = display_df.index + 1
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=False
                    )


st.markdown("---")
st.info(
    "Built using the MovieLens 100K dataset to explore collaborative filtering, content-based filtering, and hybrid recommendation strategies."
)