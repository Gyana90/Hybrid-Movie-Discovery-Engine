import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


GENRE_NAMES = [
    "unknown", "Action", "Adventure", "Animation", "Children",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western"
]


def load_data(path="data/ml-100k/"):
    ratings = pd.read_csv(
        path + "u.data",
        sep="\t",
        names=["userId", "movieId", "rating", "timestamp"]
    )

    cols = ["movieId", "title", "release_date", "video_release", "imdb_url"] + \
           [f"g{i}" for i in range(19)]
    raw = pd.read_csv(path + "u.item", sep="|", encoding="latin-1", names=cols)

    def parse_genres(row):
        return "|".join([GENRE_NAMES[i] for i in range(19) if row[f"g{i}"] == 1])

    raw["genres"] = raw.apply(parse_genres, axis=1)
    movies = raw[["movieId", "title", "genres"]].copy()

    return ratings, movies


def build_content_model(movies):
    tfidf = TfidfVectorizer(stop_words="english", token_pattern=r"[A-Za-z\-]+")
    soup = movies["genres"].str.replace("|", " ", regex=False).fillna("")
    matrix = tfidf.fit_transform(soup)
    sim = cosine_similarity(matrix, matrix)
    idx_map = pd.Series(movies.index, index=movies["title"])
    return sim, idx_map


def get_content_recs(title, movies, sim, idx_map, n=10):
    if title not in idx_map:
        return pd.DataFrame()
    i = idx_map[title]
    scores = list(enumerate(sim[i]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
    idxs = [s[0] for s in scores]
    res = movies.iloc[idxs][["title", "genres"]].copy()
    res["score"] = [round(s[1], 3) for s in scores]
    return res.reset_index(drop=True)



def train_svd(ratings, n_factors=50, n_epochs=20):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
    trainset = data.build_full_trainset()
    model = SVD(n_factors=n_factors, n_epochs=n_epochs,
                lr_all=0.005, reg_all=0.02, random_state=42)
    model.fit(trainset)
    return model


def evaluate_svd(ratings):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    model = SVD(n_factors=50, n_epochs=20, random_state=42)
    model.fit(train)
    preds = model.test(test)
    rmse = accuracy.rmse(preds, verbose=False)
    mae = accuracy.mae(preds, verbose=False)
    return rmse, mae, preds


def get_cf_recs(user_id, model, movies, ratings, n=10):
    seen = set(ratings[ratings["userId"] == user_id]["movieId"])
    unseen = list(set(movies["movieId"]) - seen)
    preds = [(mid, model.predict(user_id, mid).est) for mid in unseen]
    preds.sort(key=lambda x: x[1], reverse=True)
    top = pd.DataFrame(preds[:n], columns=["movieId", "predicted_rating"])
    top = top.merge(movies[["movieId", "title", "genres"]], on="movieId")
    return top[["title", "genres", "predicted_rating"]].reset_index(drop=True)


def get_hybrid_recs(user_id, model, movies, ratings, sim, idx_map, alpha=0.7, n=10):
    seen = set(ratings[ratings["userId"] == user_id]["movieId"])
    unseen = list(set(movies["movieId"]) - seen)

    cf_raw = {mid: model.predict(user_id, mid).est for mid in unseen}

    # use user's fav movie as content seed
    user_hist = ratings[ratings["userId"] == user_id]
    cb_raw = {}
    if not user_hist.empty:
        best_id = user_hist.loc[user_hist["rating"].idxmax(), "movieId"]
        seed_rows = movies[movies["movieId"] == best_id]
        if not seed_rows.empty:
            seed_title = seed_rows.iloc[0]["title"]
            if seed_title in idx_map:
                idx = idx_map[seed_title]
                for i, score in enumerate(sim[idx]):
                    mid = movies.iloc[i]["movieId"]
                    cb_raw[mid] = float(score)

    def minmax(d):
        if not d:
            return d
        lo, hi = min(d.values()), max(d.values())
        if hi == lo:
            return {k: 0.5 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}

    cf_norm = minmax(cf_raw)
    cb_norm = minmax(cb_raw)

    scores = {}
    for mid in unseen:
        scores[mid] = alpha * cf_norm.get(mid, 0) + (1 - alpha) * cb_norm.get(mid, 0)

    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    res = pd.DataFrame(top, columns=["movieId", "score"])
    res = res.merge(movies[["movieId", "title", "genres"]], on="movieId")
    res["score"] = res["score"].round(4)
    return res[["title", "genres", "score"]].reset_index(drop=True)
