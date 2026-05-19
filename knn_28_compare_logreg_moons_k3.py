from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("--- KNN vs Logistic Regression ---")
print("Dataset: make_moons (Non-linear), K=3\n")

X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn.predict(X_test))

# Logistic Regression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
logreg_acc = accuracy_score(y_test, logreg.predict(X_test))

print(f"KNN (K=3) Accuracy:          {knn_acc:.4f}")
print(f"Logistic Regression Accuracy: {logreg_acc:.4f}")
print("\nConclusion: KNN often outperforms Logistic Regression on non-linear datasets like 'moons'.")
