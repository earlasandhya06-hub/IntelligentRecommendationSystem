import pandas as pd

# Load the datasets
movies = pd.read_csv("dataset/movies.csv")
ratings = pd.read_csv("dataset/ratings.csv")

print("=" * 50)
print("MOVIE DATASET")
print("=" * 50)

print(movies.head())

print("\nNumber of movies:", len(movies))

print("\nMovie columns:")
print(movies.columns.tolist())

print("\n" + "=" * 50)
print("RATINGS DATASET")
print("=" * 50)

print(ratings.head())

print("\nNumber of ratings:", len(ratings))

print("\nNumber of users:", ratings["userId"].nunique())

print("\nNumber of rated movies:", ratings["movieId"].nunique())

print("\nRating columns:")
print(ratings.columns.tolist())

print("\nDataset loaded successfully!")