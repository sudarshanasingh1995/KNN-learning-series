import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("--- KNN: Classify Students (Pass/Fail) ---")
print("Using custom DataFrame with K=5\n")

# Create custom student data
np.random.seed(0)
study_hours = np.random.uniform(0, 10, 150)
attendance_pct = np.random.uniform(50, 100, 150)

# Pass if a combination of study hours and attendance is high enough, with some noise
pass_fail = (study_hours * 10 + attendance_pct > 120).astype(int) 

# Flip some labels to add noise
noise_indices = np.random.choice(150, size=15, replace=False)
pass_fail[noise_indices] = 1 - pass_fail[noise_indices]

df = pd.DataFrame({'Study_Hours': study_hours, 'Attendance_Pct': attendance_pct, 'Pass': pass_fail})

print("Sample Student Data:")
print(df.head())
print("\nValue Counts for Pass/Fail:\n", df['Pass'].value_counts())
print()

# Split data
X = df[['Study_Hours', 'Attendance_Pct']]
y = df['Pass']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Initialize KNN with K=5
knn = KNeighborsClassifier(n_neighbors=5)

# Train the model
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
