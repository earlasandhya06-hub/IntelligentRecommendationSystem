import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Flatten,
    Concatenate,
    Dense
)

from sklearn.model_selection import train_test_split


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading ratings dataset...")

ratings = pd.read_csv("dataset/ratings.csv")

print("Total ratings:", len(ratings))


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
# CONVERT IDs TO INDEXES
# ==========================================

ratings["user_index"] = ratings["userId"].map(user_map)
ratings["movie_index"] = ratings["movieId"].map(movie_map)


# ==========================================
# PREPARE INPUT DATA
# ==========================================

X_user = ratings["user_index"].values
X_movie = ratings["movie_index"].values

y = ratings["rating"].values.astype(np.float32)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

(
    X_user_train,
    X_user_test,
    X_movie_train,
    X_movie_test,
    y_train,
    y_test
) = train_test_split(
    X_user,
    X_movie,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(y_train))
print("Testing samples:", len(y_test))


# ==========================================
# NUMBER OF USERS AND MOVIES
# ==========================================

num_users = len(user_ids)
num_movies = len(movie_ids)

print("Number of users:", num_users)
print("Number of movies:", num_movies)


# ==========================================
# USER INPUT
# ==========================================

user_input = Input(
    shape=(1,),
    name="user_input"
)


# ==========================================
# MOVIE INPUT
# ==========================================

movie_input = Input(
    shape=(1,),
    name="movie_input"
)


# ==========================================
# USER EMBEDDING
# ==========================================

user_embedding = Embedding(
    input_dim=num_users,
    output_dim=50,
    name="user_embedding"
)(user_input)


# ==========================================
# MOVIE EMBEDDING
# ==========================================

movie_embedding = Embedding(
    input_dim=num_movies,
    output_dim=50,
    name="movie_embedding"
)(movie_input)


# ==========================================
# FLATTEN
# ==========================================

user_vector = Flatten()(user_embedding)

movie_vector = Flatten()(movie_embedding)


# ==========================================
# COMBINE USER + MOVIE
# ==========================================

combined = Concatenate()([
    user_vector,
    movie_vector
])


# ==========================================
# DEEP LEARNING LAYERS
# ==========================================

hidden = Dense(
    128,
    activation="relu"
)(combined)

hidden = Dense(
    64,
    activation="relu"
)(hidden)

hidden = Dense(
    32,
    activation="relu"
)(hidden)


# ==========================================
# OUTPUT LAYER
# ==========================================

# Sigmoid output gives values between 0 and 1.
# We train using ratings divided by 5.

output = Dense(
    1,
    activation="sigmoid",
    name="rating_output"
)(hidden)


# ==========================================
# CREATE MODEL
# ==========================================

model = Model(
    inputs=[user_input, movie_input],
    outputs=output
)


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


print()
print("Model created successfully!")

model.summary()


# ==========================================
# TRAIN MODEL
# ==========================================

print()
print("Starting model training...")


# Convert ratings from 0.5-5.0 to approximately 0-1
y_train_scaled = y_train / 5.0
y_test_scaled = y_test / 5.0


history = model.fit(
    [X_user_train, X_movie_train],
    y_train_scaled,
    validation_data=(
        [X_user_test, X_movie_test],
        y_test_scaled
    ),
    epochs=10,
    batch_size=64,
    verbose=1
)


# ==========================================
# EVALUATE MODEL
# ==========================================

print()
print("======================================")
print("MODEL EVALUATION")
print("======================================")


test_loss, test_mae = model.evaluate(
    [X_user_test, X_movie_test],
    y_test_scaled,
    verbose=0
)

print("Test Loss:", test_loss)
print("Test MAE:", test_mae)


# ==========================================
# CREATE MODEL FOLDER
# ==========================================

os.makedirs(
    "model",
    exist_ok=True
)


# ==========================================
# SAVE MODEL
# ==========================================

model_path = "model/recommendation_model.keras"

model.save(model_path)


# ==========================================
# FINAL MESSAGE
# ==========================================

print()
print("======================================")
print("MODEL TRAINING COMPLETED!")
print("======================================")

print("Model saved as:")
print(model_path)