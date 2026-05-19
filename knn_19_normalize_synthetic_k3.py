import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("--- KNN: Normalize Data ---")
print("Using Synthetic Data with vastly different scales, K=3\n")

# Feature 1 range: [0, 1]
# Feature 2 range: [0, 1000]
np.random.seed(0)
f1 = np.random.uniform(0, 1, 300)
f2 = np.random.uniform(0, 1000, 300)
y = (f1 > 0.5) & (f2 > 500) # Simple rule for classes

X = np.column_stack((f1, f2))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Unnormalized KNN
knn_unscaled = KNeighborsClassifier(n_neighbors=3)
knn_unscaled.fit(X_train, y_train)
acc_unscaled = accuracy_score(y_test, knn_unscaled.predict(X_test))

# Normalized KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=3)
knn_scaled.fit(X_train_scaled, y_train)
acc_scaled = accuracy_score(y_test, knn_scaled.predict(X_test_scaled))

print(f"Accuracy without Normalization: {acc_unscaled:.4f}")
print(f"Accuracy with Normalization:    {acc_scaled:.4f}")
print("Conclusion: Features with larger scales dominate distance calculation if not normalized.")
