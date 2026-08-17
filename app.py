from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import tensorflow as tf


# ==========================================
# CREATE FLASK APP
# ==========================================

app = Flask(__name__)


# ==========================================
# LOAD DATASETS
# ==========================================

print("Loading datasets...")

movies = pd.read_csv("dataset/movies.csv")

ratings = pd.read_csv("dataset/ratings.csv")

print("Datasets loaded successfully!")


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model(
    "model/recommendation_model.keras"
)

print("Recommendation model loaded successfully!")


# ==========================================
# CREATE USER AND MOVIE MAPPINGS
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


# ==========================================
# RECOMMENDATION FUNCTION
# ==========================================

def get_recommendations(user_id, number_of_movies=10):

    # Check whether user exists

    if user_id not in user_map:

        return []


    # Get user index

    user_index = user_map[user_id]


    # Get movies already rated by user

    watched_movies = ratings[
        ratings["userId"] == user_id
    ]["movieId"].values


    # Select movies that user has not rated

    available_movies = movies[
        ~movies["movieId"].isin(watched_movies)
    ].copy()


    # Keep only movies available in model

    available_movies = available_movies[
        available_movies["movieId"].isin(movie_map)
    ].copy()


    if len(available_movies) == 0:

        return []


    # Create model inputs

    movie_indexes = np.array(
        [
            movie_map[movie_id]
            for movie_id in available_movies["movieId"]
        ],
        dtype=np.int32
    )


    user_indexes = np.full(
        len(movie_indexes),
        user_index,
        dtype=np.int32
    )


    # ==========================================
    # PREDICT RATINGS
    # ==========================================

    predictions = model.predict(
        [user_indexes, movie_indexes],
        verbose=0
    ).flatten()


    # Model was trained using rating / 5

    predicted_ratings = predictions * 5.0


    # Keep ratings between 0.5 and 5.0

    predicted_ratings = np.clip(
        predicted_ratings,
        0.5,
        5.0
    )


    # Add predictions to dataframe

    available_movies["predicted_rating"] = predicted_ratings


    # Sort by highest predicted rating

    recommendations = available_movies.sort_values(
        by="predicted_rating",
        ascending=False
    ).head(number_of_movies)


    # Convert dataframe to list of dictionaries

    result = []

    for _, movie in recommendations.iterrows():

        result.append({
            "title": movie["title"],
            "genres": movie["genres"],
            "rating": round(
                float(movie["predicted_rating"]),
                2
            )
        })


    return result


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    recommendations = []

    user_id = ""

    error = ""


    if request.method == "POST":

        user_id = request.form.get("user_id", "").strip()


        # Check empty input

        if user_id == "":

            error = "Please enter a User ID."


        else:

            try:

                user_id = int(user_id)


                # Check whether user exists

                if user_id not in user_map:

                    error = (
                        "User ID not found. "
                        "Please enter a User ID between 1 and 610."
                    )

                else:

                    print(
                        f"\nGenerating recommendations for User: {user_id}"
                    )


                    recommendations = get_recommendations(
                        user_id,
                        10
                    )


                    if not recommendations:

                        error = "No recommendations available."


            except ValueError:

                error = "Please enter a valid numeric User ID."


    return render_template(
        "index.html",
        recommendations=recommendations,
        user_id=user_id,
        error=error
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )