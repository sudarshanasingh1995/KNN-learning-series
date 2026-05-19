import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from collections import Counter

print("--- KNN: Check Prediction Manually ---")
print("Using Iris Dataset with K=3\n")

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Pick one test point
test_point = X_test[0]
true_label = y_test[0]

print(f"Test Point Features: {test_point}")
print(f"True Label: {true_label} ({iris.target_names[true_label]})\n")

# 1. Manual Calculation
distances = []
for i, train_point in enumerate(X_train):
    # Euclidean distance
    dist = np.sqrt(np.sum((test_point - train_point)**2))
    distances.append((dist, y_train[i]))

# Sort by distance
distances.sort(key=lambda x: x[0])

# Get top K=3
k = 3
neighbors = distances[:k]
print(f"Top {k} Nearest Neighbors (Manual):")
neighbor_classes = []
for d, cls in neighbors:
    print(f" - Distance: {d:.4f}, Class: {cls}")
    neighbor_classes.append(cls)

# Majority vote
vote_result = Counter(neighbor_classes).most_common(1)[0][0]
print(f"\nManual Prediction: {vote_result}")

# 2. Sklearn Calculation
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
sklearn_pred = knn.predict([test_point])[0]

print(f"Sklearn Prediction: {sklearn_pred}")
print("Matches?", vote_result == sklearn_pred)
