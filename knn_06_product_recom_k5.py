import pandas as pd
from sklearn.neighbors import NearestNeighbors

print("--- KNN: Product Recommendation (Item-Based) ---")
print("Using product attributes with K=5\n")

# Synthetic data: Products and their features
# Features could be Weight, Size, Price, Rating
data = {
    'Product_ID': ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8'],
    'Weight': [1.2, 1.3, 5.0, 5.1, 0.5, 0.4, 2.5, 2.4],
    'Size': [10, 11, 50, 48, 5, 6, 25, 26],
    'Price': [20, 22, 100, 95, 10, 12, 50, 48],
    'Rating': [4.5, 4.2, 3.8, 4.0, 4.8, 4.9, 3.5, 3.6]
}

df = pd.DataFrame(data).set_index('Product_ID')

print("Product Database:")
print(df)
print()

# Find 5 nearest neighbors (1 item itself + 4 similar items)
nn = NearestNeighbors(n_neighbors=5, metric='minkowski')
nn.fit(df)

target_product = 'P1'
target_data = df.loc[[target_product]]
distances, indices = nn.kneighbors(target_data)

print(f"Products similar to {target_product}:")
for i in range(1, len(indices[0])): # Skip the first one as it's the product itself
    sim_prod_idx = indices[0][i]
    sim_prod_id = df.index[sim_prod_idx]
    dist = distances[0][i]
    print(f"- {sim_prod_id} (Distance: {dist:.2f})")
