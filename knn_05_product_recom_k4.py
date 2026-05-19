import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("--- KNN: Product Recommendation (Classification) ---")
print("Using purchase history with K=4\n")

# Synthetic data: User features and whether they bought the 'Premium Plan' (Target)
# Features: Age, Login_Frequency, Support_Tickets_Opened, Average_Session_Length
data = {
    'Age': [25, 45, 30, 22, 50, 35, 40, 28, 55, 32, 26, 48],
    'Login_Freq': [5, 2, 6, 7, 1, 4, 3, 5, 2, 6, 4, 1],
    'Support_Tickets': [0, 2, 1, 0, 3, 1, 2, 0, 1, 0, 1, 4],
    'Session_Length': [15, 30, 20, 10, 45, 25, 35, 15, 40, 20, 18, 50],
    'Bought_Premium': [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1]
}

df = pd.DataFrame(data)

print("Sample User Data:")
print(df.head())
print()

# Split Data
X = df.drop('Bought_Premium', axis=1)
y = df['Bought_Premium']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize KNN with K=4
knn = KNeighborsClassifier(n_neighbors=4)

# Train
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

print("Accuracy of Premium Plan Prediction:", accuracy_score(y_test, y_pred))

# Recommend to a new user
new_user = [[29, 4, 0, 25]]
pred = knn.predict(new_user)
if pred[0] == 1:
    print(f"\nRecommendation: User {new_user[0]} is highly likely to buy Premium. Target with Premium Ad.")
else:
    print(f"\nRecommendation: User {new_user[0]} is unlikely to buy Premium. Target with Basic Ad.")
