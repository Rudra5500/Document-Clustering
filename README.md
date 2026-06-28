# Document Clustering using TF-IDF and K-Means

## Overview

This project demonstrates document clustering using Machine Learning techniques in Python. It groups similar text documents into clusters based on their content using TF-IDF vectorization and the K-Means clustering algorithm.

## Features

* Reads multiple text documents from a folder.
* Converts text into numerical vectors using TF-IDF.
* Determines the optimal number of clusters using the Elbow Method and Silhouette Score.
* Groups similar documents automatically.
* Displays the top keywords for each cluster.
* Visualizes the clusters using PCA.

## Technologies Used

* Python
* Scikit-learn
* NumPy
* Matplotlib

## Project Structure

```
Document-Clustering/
│── clustering.py
│── documents/
│   ├── document1.txt
│   ├── ...
│── README.md
```

## How to Run

1. Install the required Python libraries.
2. Place the text files inside the `documents` folder.
3. Run `clustering.py`.
4. View the generated clusters, keywords, and visualizations.

## Future Improvements

* Interactive user interface.
* Support for PDF and Word documents.
* Additional clustering algorithms.
* Automatic document preprocessing.

## Author

Rudra Prasad Biswal
