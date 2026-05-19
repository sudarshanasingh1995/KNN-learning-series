import pandas as pd
from sklearn.neighbors import NearestNeighbors
import numpy as np

print("--- KNN: Product Recommendation ---")
print("Using NearestNeighbors (unsupervised) with K=2\n")

# Synthetic data: Customers and their spending in different categories
# Categories: Electronics, Clothing, Groceries, Books
data = {
    'Customer_ID': [1, 2, 3, 4, 5, 6],
    'Electronics': [200, 10, 250, 15, 180, 5],
    'Clothing': [50, 150, 60, 120, 40, 180],
    'Groceries': [300, 400, 250, 350, 300, 420],
    'Books': [20, 10, 30, 5, 40, 15]
}

df = pd.DataFrame(data).set_index('Customer_ID')

print("Customer Spending Data:")
print(df)
print()

# We want to find similar customers to recommend products. 
# We use NearestNeighbors instead of KNeighborsClassifier because we want to find neighbors, not predict a class.
# We set n_neighbors=2 (1 for the customer itself, 1 for the nearest neighbor)
nn = NearestNeighbors(n_neighbors=2, metric='euclidean')
nn.fit(df)

# Let's find the nearest neighbor for Customer 1
customer_1_data = df.loc[[1]]
distances, indices = nn.kneighbors(customer_1_data)

# indices[0][0] is the customer itself, indices[0][1] is the nearest neighbor
similar_customer_index = indices[0][1]
similar_customer_id = df.index[similar_customer_index]
distance = distances[0][1]

print(f"The nearest neighbor to Customer 1 is Customer {similar_customer_id} (Distance: {distance:.2f})")
print("\nRecommendation Logic: If Customer 1 hasn't bought an item that Customer", similar_customer_id, "bought heavily, recommend it.")
