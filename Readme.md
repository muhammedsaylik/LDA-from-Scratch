<p align="center">
  <h1 align="center">Linear Discriminant Analysis from Scratch</h1>
</p>

## Overview
This repository contains a production-ready, object-oriented implementation of Fisher's Linear Discriminant Analysis (LDA) from scratch using only `numpy`. The mathematical engine is encapsulated within a custom Python class, which is then imported and validated inside a Jupyter Notebook environment. 

The primary objective of this project is to model a robust classification pipeline that projects multi-dimensional data onto an optimal one-dimensional subspace. This allows the system to determine the exact class assignment (Class 0 or Class 1) of any newly introduced out-of-sample data point based on its features.

---

## Mathematical Foundation

Fisher's LDA seeks to find a projection vector $w$ that maximizes the distance between the means of the classes while minimizing the variance within each class. 



### 1. Within-Class Scatter Matrix ($S_w$)
The within-class scatter matrix measures the amount of spread (variance) inside each individual class. It is computed as the sum of the covariance matrices of Class 0 ($S_1$) and Class 1 ($S_2$):

$$S_w = S_1 + S_2$$

Where for each class $k \in \{0, 1\}$:

$$S_k = \sum_{x \in X_k} (x - \mu_k)(x - \mu_k)^T$$

Here, $\mu_k$ represents the mean vector of class $k$, and $x$ represents the individual feature vectors within that class.

### 2. Between-Class Scatter Matrix ($S_b$)
The between-class scatter matrix measures the distance between the mean vectors of the different classes. For a binary classification problem, it is formalized as:

$$S_b = (\mu_0 - \mu_1)(\mu_0 - \mu_1)^T$$

### 3. Optimization & Generalized Eigenvalue Problem
To find the optimal direction vector $w$, we maximize Fisher's criterion, which is the ratio of the between-class scatter to the within-class scatter:

$$J(w) = \frac{w^T S_b w}{w^T S_w w}$$

Maximizing this Rayleigh quotient leads directly to solving the **Generalized Eigenvalue Problem**:

$$S_w^{-1} S_b w = \lambda w$$

The eigenvector $w$ corresponding to the largest eigenvalue $\lambda$ yields the optimal linear discriminant axis.

### 4. Projection and Decision Boundary
Once the projection vector $w$ is determined, any multi-dimensional sample $x$ is transformed into a 1D latent coordinate via the scalar projection:

$$y = w^T x$$

The classification threshold is defined as the exact midpoint between the two projected class centroids:

$$\text{Threshold} = \frac{(w^T \mu_0) + (w^T \mu_1)}{2}$$

---
## Analysis & Results

The custom `FisherLDA` library was validated using a synthetic two-dimensional dataset. The model successfully condensed the feature space and established a clear decision boundary.

### Performance Dashboard

Below is the visual analytical report showing both the spatial hyperplane separation in the 2D feature space and the efficiency of the variance compression on the 1D Fisher projection axis.

![Fisher LDA Module Performance](lda.png)

### Diagnostics Summary

Based on the quantitative results from the dashboard:
* **Class 0 Project Centroid Range:** Evaluated tightly between the latent space region of $+2.0$ and $+5.0$.
* **Class 1 Project Centroid Range:** Compressed efficiently within the negative region of $-2.0$ and $-6.0$.
* **Calculated Efficacy Boundary (Threshold):** Established near the optimal projection center of $0.15$.
* **Out-of-Sample Test Instance Inference:** The unseen test coordinate $(X_1 = 7.0, X_2 = 4.0)$ was successfully transformed into a 1D projection score of approximately $+1.70$. Since it sits safely above the decision threshold, the model robustly assigned it to **Class 0**, confirming maximum margin separation.

---

## Conclusion
This implementation demonstrates that Fisher's geometric approach to Linear Discriminant Analysis provides a highly effective, mathematically rigorous method for binary classification and dimensionality reduction without relying on heavy external machine learning libraries.

Thank you for reviewing this work.