from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

print("--- KNN: Use Different Datasets ---")
print("Using Diabetes Dataset (Binned for Classification) with K=7\n")

# Load regression dataset
diabetes = load_diabetes()
X = diabetes.data
y_reg = diabetes.target

# Binarize target: Progression above median = 1, below = 0
y_class = (y_reg > np.median(y_reg)).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)

acc = accuracy_score(y_test, knn.predict(X_test))
print(f"Accuracy on Diabetes progression classification: {acc:.4f}")
