from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np

print("--- KNN: Use Different Datasets ---")
print("Using make_friedman1 (Synthetic regression binned for classification) with K=3\n")

# Generate data
X, y_reg = make_friedman1(n_samples=500, n_features=5, noise=1.0, random_state=0)

# Convert to 3 classes based on percentiles
p33 = np.percentile(y_reg, 33.33)
p66 = np.percentile(y_reg, 66.67)

y_class = np.zeros_like(y_reg)
y_class[y_reg > p33] = 1
y_class[y_reg > p66] = 2

X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.25, random_state=0)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

acc = accuracy_score(y_test, knn.predict(X_test))
print(f"Accuracy on 3-class Friedman dataset: {acc:.4f}")
