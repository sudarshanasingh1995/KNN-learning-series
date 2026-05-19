import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

print("--- KNN: Image Classification (Basic) ---")
print("Using subset of Digits Dataset (classes 0-4) with K=5\n")

# Load digits
digits = datasets.load_digits()

# Filter only classes 0, 1, 2, 3, 4
mask = digits.target < 5
X = digits.images[mask]
y = digits.target[mask]

# Flatten
X = X.reshape((len(X), -1))

print(f"Subset Dataset shape: {X.shape}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=10)

# Initialize KNN with K=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Evaluate
acc = accuracy_score(y_test, y_pred)
print("Accuracy on subset:", acc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nNote: You can use seaborn to visualize this matrix if you run it in a notebook.")
