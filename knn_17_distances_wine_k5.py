from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

print("--- KNN: Use Distance Methods ---")
print("Using Wine Dataset with K=5, comparing metrics\n")

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

metrics = ['euclidean', 'manhattan', 'cosine']

for m in metrics:
    knn = KNeighborsClassifier(n_neighbors=5, metric=m)
    knn.fit(X_train, y_train)
    
    score = knn.score(X_test, y_test)
    print(f"Distance Metric: {m.ljust(10)} | Test Accuracy: {score:.4f}")

print("\nNote: Cosine distance often works differently than Euclidean/Manhattan, measuring angle rather than magnitude.")
