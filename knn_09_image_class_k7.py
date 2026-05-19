from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, recall_score, accuracy_score

print("--- KNN: Image Classification (Basic) ---")
print("Binary Classification (0 vs 1) using Digits Dataset with K=7\n")

digits = datasets.load_digits()

# Filter for only 0 and 1
mask = (digits.target == 0) | (digits.target == 1)
X = digits.images[mask]
y = digits.target[mask]

# Flatten
X = X.reshape((len(X), -1))

print(f"Binary Dataset shape: {X.shape}")
print(f"Class distribution: {list(y).count(0)} Zeros, {list(y).count(1)} Ones\n")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=99)

# KNN with K=7
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
