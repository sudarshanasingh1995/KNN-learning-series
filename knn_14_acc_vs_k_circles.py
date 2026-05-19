from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("--- KNN: Compare Accuracy with K Values ---")
print("Using make_circles dataset, K from 1 to 15\n")

# Make non-linear separable data
X, y = make_circles(n_samples=400, noise=0.2, factor=0.5, random_state=0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

best_k = 1
best_acc = 0

for k in range(1, 16):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test))
    
    print(f"K={k:2d} | Accuracy = {acc:.4f}")
    
    if acc > best_acc:
        best_acc = acc
        best_k = k

print(f"\nBest K for this dataset is {best_k} with accuracy {best_acc:.4f}")
