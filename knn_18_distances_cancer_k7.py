from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("--- KNN: Use Distance Methods ---")
print("Using Breast Cancer Dataset with K=7, Custom Minkowski p values\n")

cancer = load_breast_cancer()
X, y = cancer.data, cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

# Minkowski distance generalization:
# p=1 -> Manhattan
# p=2 -> Euclidean
# p > 2 -> other Minkowski
p_values = [1, 2, 3, 4]

for p in p_values:
    knn = KNeighborsClassifier(n_neighbors=7, metric='minkowski', p=p)
    knn.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, knn.predict(X_test))
    name = "Manhattan" if p==1 else "Euclidean" if p==2 else f"Minkowski (p={p})"
    print(f"Distance: {name.ljust(15)} | Accuracy: {acc:.4f}")
