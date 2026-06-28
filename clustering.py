# ===============================
# DOCUMENT CLUSTERING PROJECT (FINAL FIXED VERSION)
# TF-IDF + KMeans + Elbow + Silhouette + Keywords + PCA (Optional)
# ===============================

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ===============================
# 1. READ TEXT FILES FROM FOLDER
# ===============================

def load_documents(folder_path):
    documents = []
    filenames = []

    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            with open(os.path.join(folder_path, file), 'r', encoding='utf-8') as f:
                text = f.read().strip()
                if text:  # avoid empty files
                    documents.append(text)
                    filenames.append(file)

    return documents, filenames

# 👉 USE FULL PATH (RECOMMENDED)
folder_path = "./documents"

documents, filenames = load_documents(folder_path)

# Debug prints (VERY IMPORTANT)
print("Documents Loaded:", len(documents))
print("Files:", filenames)

if len(documents) == 0:
    raise ValueError("No documents found. Check folder path or files.")

# ===============================
# 2. TF-IDF VECTORIZATION
# ===============================

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(documents)

# ===============================
# 3. ELBOW METHOD
# ===============================

inertia = []
K_range = range(2, len(documents))  # FIXED

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(list(K_range), inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()

# ===============================
# 4. SILHOUETTE SCORE
# ===============================

print("\nSilhouette Scores:")

valid_k = []
valid_scores = []

for k in K_range:
    if k < len(documents):  # safety check
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        print(f"K = {k}, Score = {score:.4f}")
        valid_k.append(k)
        valid_scores.append(score)

# ===============================
# 5. FINAL MODEL (AUTO BEST K)
# ===============================

# Choose K with highest silhouette score
best_k = valid_k[np.argmax(valid_scores)]
print(f"\nBest K selected: {best_k}")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

# ===============================
# 6. SHOW DOCUMENT CLUSTERS
# ===============================

print("\nDocument Clusters:")
for i in range(best_k):
    print(f"\nCluster {i}:")
    for j in range(len(labels)):
        if labels[j] == i:
            print(" -", filenames[j])

# ===============================
# 7. TOP KEYWORDS PER CLUSTER
# ===============================

print("\nTop Keywords per Cluster:")
terms = vectorizer.get_feature_names_out()

for i in range(best_k):
    center = kmeans.cluster_centers_[i]
    top_indices = center.argsort()[-5:][::-1]
    top_words = [terms[ind] for ind in top_indices]
    print(f"Cluster {i}: {top_words}")

# ===============================
# 8. PCA VISUALIZATION (OPTIONAL)
# ===============================

use_pca = True  # change to False if not needed

if use_pca:
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X.toarray())

    plt.figure()
    for i in range(best_k):
        points = X_reduced[labels == i]
        plt.scatter(points[:, 0], points[:, 1], label=f"Cluster {i}")

    plt.title("PCA Visualization of Clusters")
    plt.legend()
    plt.show()