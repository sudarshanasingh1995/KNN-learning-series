from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

print("--- KNN: Compare Accuracy with K Values ---")
print("Using Digits Dataset, comparing train vs test accuracy for K 1 to 10\n")

digits = load_digits()
X, y = digits.data, digits.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2023)

train_acc = []
test_acc = []

for k in range(1, 11):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    tr_acc = knn.score(X_train, y_train)
    ts_acc = knn.score(X_test, y_test)
    
    train_acc.append(tr_acc)
    test_acc.append(ts_acc)
    
    print(f"K={k:2d} | Train Acc: {tr_acc:.4f} | Test Acc: {ts_acc:.4f}")

print("\nNotice how training accuracy is 1.0 when K=1, which can indicate overfitting if test accuracy is low.")
