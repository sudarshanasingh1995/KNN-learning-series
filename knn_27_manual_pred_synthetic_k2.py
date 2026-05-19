import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from collections import Counter

print("--- KNN: Check Prediction Manually ---")
print("Using Synthetic Data with K=2\n")

# Very simple dataset
X_train = np.array([[1, 1], [1, 1.5], [2, 2], [2.5, 2]])
y_train = np.array([0, 0, 1, 1]) # 0 is Class A, 1 is Class B

test_point = np.array([1.5, 1.5])
print(f"Train Points: \n{X_train}")
print(f"Test Point: {test_point}\n")

# Manual Calc
distances = []
for i in range(len(X_train)):
    dist = np.linalg.norm(test_point - X_train[i])
    distances.append((dist, y_train[i]))

distances.sort(key=lambda x: x[0])
neighbors = distances[:2]
print(f"Distances and Classes for top 2: {neighbors}")

# With K=2, if there is a tie, sklearn picks the one that appears first in the training set
classes = [cls for _, cls in neighbors]
print(f"Neighbor Classes: {classes}")

# Sklearn
knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(X_train, y_train)
sk_pred = knn.predict([test_point])[0]

print(f"Sklearn prediction handles ties internally. Pred: {sk_pred}")
