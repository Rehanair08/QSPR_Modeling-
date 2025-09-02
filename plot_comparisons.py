import matplotlib.pyplot as plt
import numpy as np

# Data for comparison
models = ['Baseline Ridge', 'ADMM Ridge (Initial)', 'ADMM Ridge (Tuned)']

# MSE values (Training, Test)
mse_train = [0.7627, 0.7759, 0.7759]
mse_test = [0.7708, 0.7852, 0.7852]

# R² values (Training, Test)
r2_train = [0.6818, 0.6763, 0.6763]
r2_test = [0.6816, 0.6756, 0.6757]

# Set up the figure for MSE
plt.figure(figsize=(10, 6))

# Bar widths and positions
bar_width = 0.35
index = np.arange(len(models))

# Plot bars for MSE
plt.bar(index, mse_train, bar_width, label='Training MSE', color='#FF6B6B', alpha=0.8)
plt.bar(index + bar_width, mse_test, bar_width, label='Test MSE', color='#4ECDC4', alpha=0.8)

# Customize the plot
plt.xlabel('Models')
plt.ylabel('MSE')
plt.title('Comparison of MSE Across Models')
plt.xticks(index + bar_width / 2, models, rotation=45)
plt.legend()
plt.tight_layout()

# Save the MSE plot
plt.savefig('mse_comparison.png')
plt.close()

# Set up the figure for R²
plt.figure(figsize=(10, 6))

# Plot bars for R²
plt.bar(index, r2_train, bar_width, label='Training R²', color='#FF9F55', alpha=0.8)
plt.bar(index + bar_width, r2_test, bar_width, label='Test R²', color='#45B7D1', alpha=0.8)

# Customize the plot
plt.xlabel('Models')
plt.ylabel('R²')
plt.title('Comparison of R² Across Models')
plt.xticks(index + bar_width / 2, models, rotation=45)
plt.legend()
plt.tight_layout()

# Save the R² plot
plt.savefig('r2_comparison.png')
plt.close()

print("Plots saved as 'mse_comparison.png' and 'r2_comparison.png' in the project folder.")