import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

print("Loading dataset...")

# Load ratings
ratings = pd.read_csv("dataset/ratings.csv")

print("Dataset loaded!")
print("Total ratings:", len(ratings))

# Create user ID mapping
user_ids = ratings["userId"].unique()
user_map = {user_id: index for index, user_id in enumerate(user_ids)}

# Create movie ID mapping
movie_ids = ratings["movieId"].unique()
movie_map = {movie_id: index for index, movie_id in enumerate(movie_ids)}

# Convert IDs to indexes
ratings["user_index"] = ratings["userId"].map(user_map)
ratings["movie_index"] = ratings["movieId"].map(movie_map)

# Input data
users = ratings["user_index"].values
movies = ratings["movie_index"].values
ratings_values = ratings["rating"].values

# Split data
(
    user_train,
    user_test,
    movie_train,
    movie_test,
    rating_train,
    rating_test
) = train_test_split(
    users,
    movies,
    ratings_values,
    test_size=0.2,
    random_state=42
)

print("\nPreprocessing completed!")

print("Number of users:", len(user_ids))
print("Number of movies:", len(movie_ids))

print("Training samples:", len(user_train))
print("Testing samples:", len(user_test))

print("\nExample:")
print("User index:", user_train[0])
print("Movie index:", movie_train[0])
print("Rating:", rating_train[0])