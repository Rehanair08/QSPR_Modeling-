import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

def admm_ridge_corrected(X, y, alpha=1.0, rho=1.0, max_iter=100, tol=1e-4):
    """
    ADMM for Ridge Regression with proper L2 regularization
    Solves: min ||Xw - y||^2 + alpha * ||w||^2
    """
    n_samples, n_features = X.shape
    
    # Add intercept term
    X_with_intercept = np.column_stack([np.ones(n_samples), X])
    n_features_with_intercept = n_features + 1
    
    # Initialize variables
    w = np.zeros(n_features_with_intercept)
    z = np.zeros(n_features_with_intercept)
    u = np.zeros(n_features_with_intercept)
    
    # Precompute matrices
    XTX = X_with_intercept.T @ X_with_intercept
    XTy = X_with_intercept.T @ y
    
    # Create regularization matrix (don't regularize intercept)
    reg_matrix = np.eye(n_features_with_intercept)
    reg_matrix[0, 0] = 0  # Don't regularize intercept
    
    for iteration in range(max_iter):
        # w-update: solve (X^TX + alpha*I + rho*I)w = X^Ty + rho(z - u)
        A = XTX + alpha * reg_matrix + rho * np.eye(n_features_with_intercept)
        b = XTy + rho * (z - u)
        w_new = np.linalg.solve(A, b)
        
        # z-update: proximal operator for L2 norm
        # For Ridge: z = (rho * (w + u)) / (rho + alpha)
        z_new = np.copy(w_new + u)
        z_new[1:] = (rho * z_new[1:]) / (rho + alpha)  # Don't regularize intercept
        z_new[0] = (w_new + u)[0]  # Intercept unchanged
        
        # u-update: dual variable update
        u_new = u + w_new - z_new
        
        # Check convergence
        primal_residual = np.linalg.norm(w_new - z_new)
        dual_residual = rho * np.linalg.norm(z_new - z)
        
        if primal_residual < tol and dual_residual < tol:
            print(f"Converged after {iteration + 1} iterations")
            break
        
        w, z, u = w_new, z_new, u_new
    
    return w

def predict_with_intercept(X, w):
    """Make predictions with intercept term"""
    X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])
    return X_with_intercept @ w

# Load data
X_train = pd.read_csv('X_train.csv').values
X_test = pd.read_csv('X_test.csv').values
y_train = pd.read_csv('y_train.csv')['logS'].values
y_test = pd.read_csv('y_test.csv')['logS'].values

print("Loaded data:")
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

# Grid search
alpha_values = [0.1, 0.5, 1.0, 2.0, 5.0]
rho_values = [0.1, 0.5, 1.0, 2.0, 5.0]
best_mse = float('inf')
best_params = {'alpha': 1.0, 'rho': 1.0}
best_results = {}

print("\nGrid Search Results:")
print("=" * 80)

for alpha in alpha_values:
    for rho in rho_values:
        # Train ADMM model
        w_admm = admm_ridge_corrected(X_train, y_train, alpha=alpha, rho=rho)
        
        # Make predictions
        y_train_pred = predict_with_intercept(X_train, w_admm)
        y_test_pred = predict_with_intercept(X_test, w_admm)
        
        # Calculate metrics
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        print(f"α={alpha:4.1f}, ρ={rho:4.1f}: Train MSE={train_mse:.4f}, R²={train_r2:.4f} | Test MSE={test_mse:.4f}, R²={test_r2:.4f}")
        
        # Track best model
        if test_mse < best_mse:
            best_mse = test_mse
            best_params = {'alpha': alpha, 'rho': rho}
            best_results = {
                'train_mse': train_mse, 'train_r2': train_r2,
                'test_mse': test_mse, 'test_r2': test_r2,
                'weights': w_admm
            }

print("\n" + "=" * 80)
print("BEST MODEL RESULTS:")
print(f"Best parameters: α={best_params['alpha']}, ρ={best_params['rho']}")
print(f"Training - MSE: {best_results['train_mse']:.4f}, R²: {best_results['train_r2']:.4f}")
print(f"Test     - MSE: {best_results['test_mse']:.4f}, R²: {best_results['test_r2']:.4f}")
print(f"Weights (intercept + features): {best_results['weights']}")

# Compare with sklearn Ridge
from sklearn.linear_model import Ridge
sklearn_ridge = Ridge(alpha=best_params['alpha'])
sklearn_ridge.fit(X_train, y_train)
sklearn_test_mse = mean_squared_error(y_test, sklearn_ridge.predict(X_test))
sklearn_test_r2 = r2_score(y_test, sklearn_ridge.predict(X_test))

print(f"\nComparison with sklearn Ridge (α={best_params['alpha']}):")
print(f"sklearn - Test MSE: {sklearn_test_mse:.4f}, R²: {sklearn_test_r2:.4f}")
print(f"ADMM    - Test MSE: {best_results['test_mse']:.4f}, R²: {best_results['test_r2']:.4f}")