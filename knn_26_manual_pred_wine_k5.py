import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from collections import Counter

print("--- KNN: Check Prediction Manually ---")
print("Using Wine Dataset with K=5\n")

wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=10)

test_idx = 5
test_point = X_test[test_idx]

# Manual calculation (Manhattan distance for variety)
distances = []
for i in range(len(X_train)):
    dist = np.sum(np.abs(test_point - X_train[i])) # Manhattan
    distances.append((dist, y_train[i]))

distances.sort(key=lambda x: x[0])
neighbors = distances[:5]
classes = [cls for _, cls in neighbors]
manual_pred = Counter(classes).most_common(1)[0][0]

print(f"Top 5 neighbors classes: {classes}")
print(f"Manual Prediction (Manhattan): {manual_pred}")

# Sklearn calculation
knn = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
knn.fit(X_train, y_train)
sk_pred = knn.predict([test_point])[0]

print(f"Sklearn Prediction (Manhattan): {sk_pred}")
print("Matches?", manual_pred == sk_pred)
