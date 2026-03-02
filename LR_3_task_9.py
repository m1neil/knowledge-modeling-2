import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
from itertools import cycle

X = np.loadtxt("data_clustering.txt", delimiter=",")

bandwidth_X = estimate_bandwidth(X, quantile=0.1, n_samples=len(X))

meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)

cluster_centers = meanshift_model.cluster_centers_
print("Centers of clusters:\n", cluster_centers)

labels = meanshift_model.labels_

num_clusters = len(np.unique(labels))
print("\nNumber of clusters in input data =", num_clusters)

plt.figure()
markers = cycle("o^s*xdv")

for cluster_id, marker in zip(range(num_clusters), markers):
    cluster_points = X[labels == cluster_id]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], marker=marker, s=80, linewidths=1)

plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], marker="o", s=200, c="black")

plt.title("MeanShift clustering")
plt.xticks(())
plt.yticks(())
plt.show()
