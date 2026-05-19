import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

print("--- KNN: Classify Students (Pass/Fail) ---")
print("Using make_classification with K=3\n")

# Generate synthetic data for students: Features could represent hours studied, attendance, past scores, etc.
X, y = make_classification(n_samples=200, n_features=4, n_informative=3, n_redundant=0, 
                           n_classes=2, random_state=42)

# Features: Study Hours, Attendance, Past Score, Assignments Completed
df = pd.DataFrame(X, columns=['Study_Hours', 'Attendance', 'Past_Score', 'Assignments'])
df['Pass'] = y

print("Sample Student Data:")
print(df.head())
print()

# Split data
X_train, X_test, y_train, y_test = train_test_split(df.drop('Pass', axis=1), df['Pass'], test_size=0.2, random_state=42)

# Initialize KNN with K=3
knn = KNeighborsClassifier(n_neighbors=3)

# Train the model
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
