# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm:

1. Import the required Python libraries.
2. Create a customer dataset with annual income and spending score.
3. Select the number of clusters as K = 2.
4. Apply the K-Means algorithm to group customers.
5. Display the clusters and visualize them using a scatter plot.

## Program:
```
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by:212225040280 
Register Number: nikkilvarshan 
*/
```
```
# Importing required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Creating customer dataset
data = {
    'Annual_Income': [15, 16, 17, 18, 19, 80, 85, 90, 95, 100],
    'Spending_Score': [39, 40, 42, 45, 43, 80, 85, 88, 90, 95]
}

df = pd.DataFrame(data)

# Display dataset
print("Customer Dataset:")
print(df)

# Selecting features
X = df[['Annual_Income', 'Spending_Score']]

# Applying K-Means Clustering
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# Display cluster results
print("\nCustomer Segmentation:")
print(df)

# Display cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Visualizing clusters
plt.scatter(X['Annual_Income'], X['Spending_Score'],
            c=df['Cluster'], cmap='rainbow')

plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            color='black', marker='X', s=200,
            label='Centroids')

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('K-Means Customer Segmentation')
plt.legend()
plt.show()
```

## Output:

<img width="942" height="562" alt="image" src="https://github.com/user-attachments/assets/7a536f1d-abaa-44fe-b2bc-d56622ad5acc" />

<img width="562" height="428" alt="image" src="https://github.com/user-attachments/assets/34ec927a-5d10-4356-953a-7c66da443e79" />




## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
