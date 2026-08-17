import pandas as pd
import numpy as np
import tensorflow as tf


# ==========================================
# 1. LOAD DATA
# ==========================================

movies = pd.read_csv("dataset/movies.csv")
ratings = pd.read_csv("dataset/ratings.csv")

print("Datasets loaded successfully!")


# ==========================================
# 2. CREATE USER AND MOVIE MAPPINGS
# ==========================================

user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()

user_map = {
    user_id: index
    for index, user_id in enumerate(user_ids)
}

movie_map = {
    movie_id: index
    for index, movie_id in enumerate(movie_ids)
}

reverse_movie_map = {
    index: movie_id
    for movie_id, index in movie_map.items()
}


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model(
    "model/recommendation_model.keras"
)

print("Recommendation model loaded!")


# ==========================================
# 4. SELECT USER
# ==========================================

user_id = 1

print("\nGenerating recommendations for User:", user_id)


# ==========================================
# 5. GET MOVIES ALREADY RATED BY USER
# ==========================================

rated_movies = ratings[
    ratings["userId"] == user_id
]["movieId"].tolist()


# ==========================================
# 6. GET MOVIES NOT YET RATED
# ==========================================

unrated_movies = [
    movie_id
    for movie_id in movie_ids
    if movie_id not in rated_movies
]


# ==========================================
# 7. CONVERT USER AND MOVIE IDs
# ==========================================

user_index = user_map[user_id]

movie_indexes = [
    movie_map[movie_id]
    for movie_id in unrated_movies
]


# ==========================================
# 8. PREDICT RATINGS
# ==========================================

user_array = np.full(
    len(movie_indexes),
    user_index
)

movie_array = np.array(movie_indexes)

predicted_ratings = model.predict(
    [user_array, movie_array],
    verbose=0
).flatten()


# ==========================================
# 9. CREATE RECOMMENDATION TABLE
# ==========================================

recommendations = pd.DataFrame({
    "movieId": unrated_movies,
    "predicted_rating": predicted_ratings
})


# ==========================================
# 10. SORT BY PREDICTED RATING
# ==========================================

recommendations = recommendations.sort_values(
    by="predicted_rating",
    ascending=False
)


# ==========================================
# 11. GET TOP 10 MOVIES
# ==========================================

top_movies = recommendations.head(10)

top_movies = top_movies.merge(
    movies,
    on="movieId"
)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("TOP 10 RECOMMENDED MOVIES")
print("==========================================")

for i, row in enumerate(top_movies.itertuples(), start=1):

    print(
        f"{i}. {row.title} "
        f"-> Predicted Rating: {row.predicted_rating:.2f}"
    )