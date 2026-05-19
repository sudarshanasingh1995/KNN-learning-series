from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("--- KNN: Normalize Data ---")
print("Using Wine Dataset, StandardScaler with K=5\n")

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Unscaled
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print(f"Unscaled Accuracy: {accuracy_score(y_test, knn.predict(X_test)):.4f}")

# Scaled
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn.fit(X_train_scaled, y_train)
print(f"Scaled Accuracy:   {accuracy_score(y_test, knn.predict(X_test_scaled)):.4f}")
