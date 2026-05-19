from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

print("--- KNN: Normalize Data ---")
print("Using Breast Cancer Dataset, MinMaxScaler with K=7\n")

cancer = load_breast_cancer()
X, y = cancer.data, cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Unscaled
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)
print(f"Unscaled Accuracy: {accuracy_score(y_test, knn.predict(X_test)):.4f}")

# Scaled (MinMaxScaler scales features to [0, 1])
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn.fit(X_train_scaled, y_train)
print(f"Scaled Accuracy:   {accuracy_score(y_test, knn.predict(X_test_scaled)):.4f}")
