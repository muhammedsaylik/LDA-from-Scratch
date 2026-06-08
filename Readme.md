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

To test our custom `FisherLDA` library, we generated two distinct dataset groups from multivariate normal distributions (Class 0 and Class 1) and introduced an unseen test sample into the system.

### Performance Dashboard

The dashboard below illustrates how the model handles the data in both 2D space and after projecting it down to 1D:

![Fisher LDA Module Performance](lda.png)

### Quick Diagnostics

* **Training Groups:** Class 0 (represented in grey) and Class 1 (represented in green) are successfully separated by the linear decision boundary line.
* **Test Sample Evaluation:** We introduced a new out-of-sample data point at coordinates $(X_1 = 7.0, X_2 = 4.0)$ (marked with the orange plus sign). 
* **Classification Decision:** When projected onto the 1D Fisher axis, the test sample clearly falls into the positive territory belonging to Class 0. As a result, the model correctly and cleanly assigns this new data point to **Class 0**.

---

## Conclusion
This project successfully shows that we can build a lightweight and highly efficient classification pipeline using only raw mathematics and `numpy`. The model smoothly reduces dimensions while preserving the exact layout needed to make accurate decisions for any newly added data group.

Thank you for reviewing this work!

---

