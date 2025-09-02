import pandas as pd
from sklearn.model_selection import train_test_split

# Load the DataFrame with features
df = pd.read_csv('delaney_with_features.csv')
print("Data loaded successfully.")

# Features (X) and target (y)
X = df[['MolWt', 'LogP', 'HDonors', 'HAcceptors']]
y = df['logS']

# Split into 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Print shapes to verify
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Save train/test sets for the next step
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
print("Saved train/test split files: X_train.csv, X_test.csv, y_train.csv, y_test.csv")