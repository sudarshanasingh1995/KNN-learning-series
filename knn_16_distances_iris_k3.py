from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("--- KNN: Use Distance Methods ---")
print("Using Iris Dataset with K=3, comparing metrics\n")

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

metrics = ['euclidean', 'manhattan', 'minkowski', 'chebyshev']

for m in metrics:
    # Note: p=2 for minkowski is equivalent to euclidean, but we can set p=3 for a different minkowski
    p_val = 3 if m == 'minkowski' else 2
    knn = KNeighborsClassifier(n_neighbors=3, metric=m, p=p_val)
    knn.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, knn.predict(X_test))
    print(f"Metric: {m.ljust(10)} | Accuracy: {acc:.4f}")
