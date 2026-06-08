


"""
Linear Discriminant Analysis (LDA) from Scratch using Fisher's Approach
Designed as a production-ready, object-oriented custom library module.
"""

import numpy as np

class FisherLDA:
    def __init__(self):
        self.w = None # ağırlıklar
        self.threshold = None # karar eşiği 
        self.mu1 = None # ortalama vektörü
        self.mu2 = None # ""
        self.p1_proj = None # sınıf1 'in izdüşüm merkezi
        self.p2_proj = None # sınıf2 'nin izdüşüm merkezi


    def fit(self, X, y):
        """
        Model Fisher LDA
        İkili sınıflandırma (0 ve 1)
        """
        # Sınıf ayırma

        X1 = X[y == 0]
        X2 = X[y == 1]

        # ortalama vektörüleri

        self.mu1 = np.mean(X1, axis=0).reshape(-1, 1)
        self.mu2 = np.mean(X2, axis=0).reshape(-1, 1)

        # Sw

        P = X.shape[1]
        S_w = np.zeros((P, P))

        for x in X1:
            x = x.reshape(-1, 1)
            S_w += (x - self.mu1) @ (x - self.mu1).T


        for x in X2:
            x = x.reshape(-1, 1)
            S_w += (x - self.mu2) @ (x - self.mu2).T

        
        # Sb

        mean_diff = self.mu1 - self.mu2
        S_b = mean_diff @ mean_diff.T

        # (Sw^-1 @ Sb) w = lambda w

        try:
            inv_S_w = np.linalg.inv(S_w)
        except np.linalg.LinAlgError:
            inv_S_w = np.linalg.inv(S_w + 1e-5 * np.eye(P))

        

        A = inv_S_w @ S_b
        eigenvalues, eigenvectors = np.linalg.eig(A)
        
        # En büyük özdeğere karşılık gelen özvektörü (w) seçme
        self.w = eigenvectors[:, np.argmax(eigenvalues)].reshape(-1, 1)
        self.w = np.real(self.w) 
        
        # Karar eşiği
        self.p1_proj = float(self.w.T @ self.mu1)
        self.p2_proj = float(self.w.T @ self.mu2)
        self.threshold = (self.p1_proj + self.p2_proj) / 2.0

    def transform(self, X):
        """ (N, P) -> (N, 1) """
        if self.w is None:
            raise ValueError("Modeli önce fit etmelisiniz.")
        return X @ self.w

    def predict(self, X):
        """Yeni gelen matris verilerini eşik değerine göre 0 veya 1 sınıfına atama"""
        X_proj = self.transform(X).flatten()
        predictions = np.zeros(X_proj.shape[0], dtype=int)
        
        
        if self.p1_proj < self.p2_proj:
            predictions[X_proj >= self.threshold] = 1
        else:
            predictions[X_proj <= self.threshold] = 1
            
        return predictions

     