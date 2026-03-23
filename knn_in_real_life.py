"""
KNN in Real Life
Assignment Date: 07-03-2026
Description: Explain Netflix-like recommendations using KNN
and create a small similarity example.
"""

import numpy as np
from collections import Counter


def euclidean_distance(point1, point2):
    """Calculate Euclidean distance between two points."""
    return np.sqrt(np.sum((np.array(point1) - np.array(point2)) ** 2))


def knn_predict(data, labels, new_point, k=3):
    """Predict label for a new point using KNN."""
    distances = []
    for i, point in enumerate(data):
        dist = euclidean_distance(point, new_point)
        distances.append((dist, labels[i], i))

    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    # Vote
    votes = [neighbor[1] for neighbor in k_nearest]
    prediction = Counter(votes).most_common(1)[0][0]

    return prediction, k_nearest


def netflix_example():
    """Demonstrate Netflix-like recommendations using KNN concept."""
    print(f"\n{'=' * 70}")
    print("   🎬  NETFLIX-LIKE RECOMMENDATION USING KNN  🎬")
    print(f"{'=' * 70}")

    print("""
   HOW NETFLIX USES KNN (K-Nearest Neighbors):
   ─────────────────────────────────────────────
   Netflix recommends movies by finding users who are SIMILAR to you
   (your "nearest neighbors") and suggesting what THEY liked.

   The process:
   1. Represent each user as a vector of movie ratings
   2. Calculate DISTANCE between your rating vector and every other user
   3. Find the K most similar users (nearest neighbors)
   4. Recommend movies that your neighbors liked but you haven't seen

   Example: If you love Action & Sci-Fi, KNN finds other users with
   similar tastes and recommends what they watched next!
    """)

    # User-Movie Rating Matrix (1-5 scale, 0 = not watched)
    users = {
        "Alice":   [5, 4, 1, 2, 5, 0, 3],
        "Bob":     [4, 5, 2, 1, 4, 0, 2],
        "Charlie": [1, 2, 5, 5, 1, 4, 0],
        "Diana":   [2, 1, 4, 5, 2, 5, 0],
        "Eve":     [5, 5, 1, 1, 5, 0, 0],
        "Frank":   [1, 1, 5, 4, 2, 4, 5],
    }
    movies = ["Action Hero", "Star Wars", "Romantic Days", "Love Story",
              "Dark Knight", "The Notebook", "Comedy Night"]

    new_user = [4, 5, 2, 1, 0, 0, 0]  # New user ratings
    new_user_name = "YOU"

    print(f"   📊 User-Movie Rating Matrix (1-5, 0=Not Watched):")
    print(f"   {'User':<10}", end="")
    for movie in movies:
        print(f" {movie[:8]:>9}", end="")
    print()
    print(f"   {'─' * 75}")

    for user, ratings in users.items():
        print(f"   {user:<10}", end="")
        for r in ratings:
            display = str(r) if r > 0 else "  -"
            print(f" {display:>9}", end="")
        print()

    print(f"   {'─' * 75}")
    print(f"   {new_user_name:<10}", end="")
    for r in new_user:
        display = str(r) if r > 0 else "  ?"
        print(f" {display:>9}", end="")
    print("\n")

    # Calculate distances
    print(f"   🔍 Finding Your Nearest Neighbors (K=3):")
    print(f"   {'─' * 50}")

    distances = []
    for user, ratings in users.items():
        # Only compare on movies both have rated
        common = [(new_user[i], ratings[i]) for i in range(len(movies))
                  if new_user[i] > 0 and ratings[i] > 0]
        if common:
            dist = np.sqrt(sum((a - b) ** 2 for a, b in common))
            distances.append((user, dist))

    distances.sort(key=lambda x: x[1])

    for i, (user, dist) in enumerate(distances):
        marker = "⭐" if i < 3 else "  "
        print(f"   {marker} {user:<10} → Distance: {dist:.2f}")

    # Get recommendations from top 3
    k = 3
    neighbors = [d[0] for d in distances[:k]]
    print(f"\n   ✅ Your {k} Nearest Neighbors: {', '.join(neighbors)}")

    # Find unwatched movies and recommend
    print(f"\n   🎯 Recommendations for you:")
    unwatched = [i for i, r in enumerate(new_user) if r == 0]
    recommendations = []

    for movie_idx in unwatched:
        neighbor_ratings = []
        for neighbor in neighbors:
            rating = users[neighbor][movie_idx]
            if rating > 0:
                neighbor_ratings.append(rating)

        if neighbor_ratings:
            avg_rating = np.mean(neighbor_ratings)
            recommendations.append((movies[movie_idx], avg_rating))

    recommendations.sort(key=lambda x: x[1], reverse=True)

    for movie, score in recommendations:
        stars = "⭐" * int(round(score))
        print(f"     📽️ {movie:<20} Predicted Rating: {score:.1f} {stars}")


def similarity_example():
    """Create a small similarity classification example."""
    print(f"\n\n{'=' * 70}")
    print("   📐  KNN SIMILARITY EXAMPLE - Fruit Classification  📐")
    print(f"{'=' * 70}")

    print("""
   Classify a fruit based on its Weight (grams) and Sweetness (1-10).
   Categories: 🍎 Apple, 🍊 Orange, 🍋 Lemon
    """)

    # Training data: [weight, sweetness]
    data = [
        [150, 7], [160, 8], [140, 6],  # Apples
        [170, 6], [180, 7], [175, 5],  # Oranges
        [100, 2], [110, 3], [105, 2],  # Lemons
    ]
    labels = ["🍎 Apple", "🍎 Apple", "🍎 Apple",
              "🍊 Orange", "🍊 Orange", "🍊 Orange",
              "🍋 Lemon", "🍋 Lemon", "🍋 Lemon"]

    print(f"   Training Data:")
    print(f"   {'Fruit':<12} {'Weight(g)':>10} {'Sweetness':>10}")
    print(f"   {'─' * 34}")
    for point, label in zip(data, labels):
        print(f"   {label:<12} {point[0]:>10} {point[1]:>10}")

    # Test with new fruits
    test_fruits = [
        ([155, 7], "Mystery Fruit 1"),
        ([108, 2], "Mystery Fruit 2"),
        ([172, 6], "Mystery Fruit 3"),
    ]

    print(f"\n   🔮 Predictions (K=3):")
    print(f"   {'─' * 50}")

    for new_point, name in test_fruits:
        prediction, k_nearest = knn_predict(data, labels, new_point, k=3)
        print(f"\n   {name}: Weight={new_point[0]}g, Sweetness={new_point[1]}")
        print(f"   3 Nearest Neighbors:")
        for dist, label, idx in k_nearest:
            print(f"     → {label} (distance: {dist:.2f})")
        print(f"   ✅ Prediction: {prediction}")

    print(f"""
{'=' * 70}
  📋 KNN SUMMARY
{'=' * 70}

  • KNN is a simple, intuitive algorithm: "Tell me who your
    neighbors are, and I'll tell you who you are"

  • It works by finding the K closest data points and voting

  • Distance metric (usually Euclidean) determines "closeness"

  • K value matters: too small = noisy, too large = blurry boundaries

  • Used in: Recommendations, classification, anomaly detection

  • Pros: Simple, no training needed, works with any data type
  • Cons: Slow on large datasets, sensitive to irrelevant features

{'=' * 70}
    """)


def main():
    netflix_example()
    similarity_example()


if __name__ == "__main__":
    main()
