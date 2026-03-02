import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = np.loadtxt("data_clustering.txt", delimiter=",")

plt.figure()
plt.scatter(X[:, 0], X[:, 1], marker="o", facecolors="none", edgecolors="black", s=80)
plt.title("Вхідні дані")
plt.xticks(())
plt.yticks(())
plt.show()

num_clusters = 5
kmeans = KMeans(init="k-means++", n_clusters=num_clusters, n_init=10, random_state=42)
kmeans.fit(X)

step_size = 0.01

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

x_vals, y_vals = np.meshgrid(
    np.arange(x_min, x_max, step_size),
    np.arange(y_min, y_max, step_size),
)

grid_points = np.c_[x_vals.ravel(), y_vals.ravel()]
output = kmeans.predict(grid_points)
output = output.reshape(x_vals.shape)

plt.figure()
plt.imshow(
    output,
    interpolation="nearest",
    extent=(x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()),
    aspect="auto",
    origin="lower",
    cmap=plt.cm.Paired,
)
plt.scatter(X[:, 0], X[:, 1], marker="o", facecolors="none", edgecolors="black", s=80)
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], marker="o", facecolors="black", edgecolors="black", s=210)
plt.title("KMeans: області кластерів та центри")
plt.xticks(())
plt.yticks(())
plt.show()