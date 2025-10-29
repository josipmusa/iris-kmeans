import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def main():
    data = pd.read_csv('data/iris.csv')
    num_of_clusters = data["Species"].nunique()
    x = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]

    kmeans = KMeans(n_clusters=num_of_clusters)
    kmeans.fit(x)
    clusters = kmeans.labels_

    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x)

    plt.scatter(x_pca[:, 0], x_pca[:, 1], c=clusters)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("K-Means Clusters on Iris Dataset (PCA 2D)")
    plt.show()

if __name__ == '__main__':
    main()