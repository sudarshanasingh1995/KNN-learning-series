from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore') # Ignore Logistic Regression convergence warnings for simplicity

print("--- KNN vs Logistic Regression ---")
print("Dataset: Digits (Multi-class Image data), K=7\n")

digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)

# KNN
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn.predict(X_test))

# Logistic Regression
logreg = LogisticRegression(max_iter=100)
logreg.fit(X_train, y_train)
logreg_acc = accuracy_score(y_test, logreg.predict(X_test))

print(f"KNN (K=7) Accuracy:          {knn_acc:.4f}")
print(f"Logistic Regression Accuracy: {logreg_acc:.4f}")
print("\nConclusion: KNN is very strong on image data like digits, sometimes beating simpler linear models.")
