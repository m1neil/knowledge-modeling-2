import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix


iris = load_iris()
X = iris["data"]
y_true = iris["target"]

kmeans = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)

kmeans.fit(X)

y_kmeans = kmeans.predict(X)

print("Confusion matrix (кластер vs клас):")
print(confusion_matrix(y_true, y_kmeans))

plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50)
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c="black", s=200, alpha=0.6)
plt.title("KMeans clustering for Iris (2D projection)")
plt.xlabel("sepal length")
plt.ylabel("sepal width")
plt.show()