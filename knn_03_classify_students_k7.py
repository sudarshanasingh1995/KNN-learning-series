import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("--- KNN: Classify Students (Pass/Fail) ---")
print("Using make_blobs with K=7\n")

# Generate synthetic clusters representing Pass (1) and Fail (0) students
X, y = make_blobs(n_samples=300, centers=2, cluster_std=2.5, random_state=1)

# Features: e.g., Midterm Score, Final Project Score
df = pd.DataFrame(X, columns=['Midterm_Score', 'Final_Project_Score'])
df['Pass'] = y

print("Sample Student Data:")
print(df.head())
print()

# Split data
X_train, X_test, y_train, y_test = train_test_split(df.drop('Pass', axis=1), df['Pass'], test_size=0.3, random_state=1)

# Initialize KNN with K=7
knn = KNeighborsClassifier(n_neighbors=7)

# Train the model
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate
print("Accuracy with K=7:", accuracy_score(y_test, y_pred))

# Test on a new hypothetical student
new_student = [[5.0, 6.0]] # Midterm, Final
prediction = knn.predict(new_student)
print(f"\nPrediction for new student (Midterm: 5.0, Final: 6.0): {'Pass' if prediction[0] == 1 else 'Fail'}")
