import requests

TMDB_API_KEY = None

PLACEHOLDER_IMG = "https://via.placeholder.com/300x450?text=No+Poster"


def fetch_poster(movie_title):
   
    try:
        # clean up title a bit - remove year at end like "(1995)"
        clean_title = movie_title.split("(")[0].strip()

        url = f"https://api.themoviedb.org/3/search/movie"
        params = {
            "api_key": TMDB_API_KEY,
            "query": clean_title,
            "language": "en-US",
            "page": 1
        }
        res = requests.get(url, params=params, timeout=5)
        data = res.json()

        if data.get("results") and data["results"][0].get("poster_path"):
            poster_path = data["results"][0]["poster_path"]
            return f"https://image.tmdb.org/t/p/w300{poster_path}"

    except Exception as e:
        print(f"poster fetch failed for {movie_title}: {e}")

    return PLACEHOLDER_IMG


def get_all_genres(movies_df):
    genres = set()
    for g in movies_df["genres"].dropna():
        for genre in g.split("|"):
            if genre and genre != "unknown":
                genres.add(genre)
    return sorted(list(genres))


def filter_by_genre(movies_df, genre):
    if not genre or genre == "All":
        return movies_df
    mask = movies_df["genres"].str.contains(genre, na=False)
    return movies_df[mask].reset_index(drop=True)
