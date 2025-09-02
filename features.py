import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# Load the cleaned DataFrame from preprocessing
df = pd.read_csv('delaney_cleaned.csv')

# Function to compute descriptors from a SMILES string
def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None  # Skip invalid SMILES (unlikely in Delaney)
    return {
        'MolWt': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'HDonors': Descriptors.NumHDonors(mol),
        'HAcceptors': Descriptors.NumHAcceptors(mol),
        'TPSA': Descriptors.TPSA(mol),  # Topological Polar Surface Area
        'NumRings': rdMolDescriptors.CalcNumRings(mol)  # Number of rings
    }

# Apply the function to each SMILES and create a new DataFrame with descriptors
descriptors = df['SMILES'].apply(compute_descriptors)
descriptors_df = pd.DataFrame(descriptors.tolist())  # Convert list of dicts to DataFrame

# Combine the original DataFrame with the new descriptors
df_features = pd.concat([df, descriptors_df], axis=1)

# Drop any rows where descriptors couldn't be computed (e.g., invalid mol)
df_features = df_features.dropna()

# Print results to verify
print("Features computed successfully.")
print(df_features.head())
print("\nDescriptor statistics:")
print(df_features[['MolWt', 'LogP', 'HDonors', 'HAcceptors', 'TPSA', 'NumRings']].describe())

# Save the updated DataFrame for the next steps
df_features.to_csv('delaney_with_features_enhanced.csv', index=False)
print("\nSaved 'delaney_with_features_enhanced.csv' for model development.")