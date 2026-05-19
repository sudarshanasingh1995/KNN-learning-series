from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

print("--- KNN: Use Different Datasets ---")
print("Using California Housing (Binned for Classification) with K=5\n")

# Load regression dataset
cali = fetch_california_housing()
X = cali.data
y_reg = cali.target

# Convert to classification task by binning prices: Low (0) vs High (1)
median_price = np.median(y_reg)
y_class = (y_reg > median_price).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

acc = accuracy_score(y_test, knn.predict(X_test))
print(f"Accuracy classifying High vs Low House Prices: {acc:.4f}")
