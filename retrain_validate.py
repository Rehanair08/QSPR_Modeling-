import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

# Custom ADMM Ridge Estimator
class ADMMRidge(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=2.0, rho=2.0, max_iter=100, tol=1e-4):
        self.alpha = alpha
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.coef_ = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        z = np.zeros(n_features)
        u = np.zeros(n_features)
        
        XTX = X.T @ X
        XTy = X.T @ y
        
        for _ in range(self.max_iter):
            w_new = np.linalg.solve(XTX + (self.alpha + self.rho) * np.eye(n_features), XTy + self.rho * (z - u))
            z_new = (w_new + u) / (1.0 + self.alpha / self.rho)
            u_new = u + w_new - z_new
            
            if np.all(np.abs(w_new - w) < self.tol) and np.all(np.abs(z_new - z) < self.tol):
                break
                
            w, z, u = w_new, z_new, u_new
        
        self.coef_ = w_new
        return self

    def predict(self, X):
        return X @ self.coef_

# Load the enhanced DataFrame
df = pd.read_csv('delaney_with_features_enhanced.csv')
print(f"Loaded data: {df.shape}")

# Features (X) and target (y)
X = df[['MolWt', 'LogP', 'HDonors', 'HAcceptors', 'TPSA', 'NumRings']].values
y = df['logS'].values

# Split into 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train ADMM model
model = ADMMRidge(alpha=2.0, rho=2.0, max_iter=100, tol=1e-4)
model.fit(X_train, y_train)

# Predict
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Evaluate on train/test
train_mse = mean_squared_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

# Cross-validation (5-fold)
cv_mse_scores = -cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
cv_r2_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
cv_mse_mean, cv_mse_std = np.mean(cv_mse_scores), np.std(cv_mse_scores)
cv_r2_mean, cv_r2_std = np.mean(cv_r2_scores), np.std(cv_r2_scores)

# Print results
print(f"Cross-validation MSE: {cv_mse_mean:.4f} ± {cv_mse_std:.4f}")
print(f"Cross-validation R²: {cv_r2_mean:.4f} ± {cv_r2_std:.4f}")
print(f"Retrained ADMM Ridge model with alpha=2.0, rho=2.0.")
print(f"Training MSE: {train_mse:.4f}, Training R²: {train_r2:.4f}")
print(f"Test MSE: {test_mse:.4f}, Test R²: {test_r2:.4f}")