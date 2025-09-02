import pandas as pd

def load_and_preprocess_data(url="https://raw.githubusercontent.com/PatWalters/solubility/master/delaney.csv", filter_logS=False):
    """
    Load and preprocess the Delaney dataset.
    
    Args:
        url (str): URL or local path to the Delaney CSV file.
        filter_logS (bool): If True, filter logS to expected range (-6.98 to -0.43).
    
    Returns:
        pd.DataFrame: Cleaned DataFrame with columns 'Compound ID', 'SMILES', 'logS'.
    
    Raises:
        Exception: If data loading fails or critical issues are encountered.
    """
    try:
        # Load the dataset
        df = pd.read_csv(url)
        print("Dataset loaded successfully.")
        
        # Display basic info and column names
        print("\nDataset Info:")
        print(df.info())
        print("\nColumn Names:")
        print(df.columns.tolist())
        print("\nFirst 5 rows:")
        print(df.head())
        
        # Check for missing values
        print("\nMissing values before cleaning:")
        print(df.isnull().sum())
        
        # Handle missing values (impute numerical columns with mean)
        df.fillna(df.mean(numeric_only=True), inplace=True)
        
        # Verify no missing values remain
        print("\nMissing values after imputation:")
        print(df.isnull().sum())
        
        # Select relevant columns and rename
        solubility_column = 'measured log(solubility:mol/L)'
        cleaned_data = df[['Compound ID', 'SMILES', solubility_column]].copy()
        cleaned_data.rename(columns={solubility_column: 'logS'}, inplace=True)
        
        # Optional filtering of logS range
        if filter_logS:
            original_count = len(cleaned_data)
            cleaned_data = cleaned_data[(cleaned_data['logS'] >= -6.98) & (cleaned_data['logS'] <= -0.43)]
            filtered_count = len(cleaned_data)
            print(f"\nFiltered {original_count - filtered_count} rows outside logS range (-6.98 to -0.43).")
        
        # Verify logS range
        logS_min, logS_max = cleaned_data['logS'].min(), cleaned_data['logS'].max()
        print(f"\nlogS range: {logS_min:.2f} to {logS_max:.2f}")
        if not (-7.0 <= logS_min <= -0.1 and -7.0 <= logS_max <= -0.1):
            print("Warning: logS values outside expected range (-6.98 to -0.43).")
        
        return cleaned_data
    
    except Exception as e:
        print(f"Error during preprocessing: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the preprocessing function with filtering
    data = load_and_preprocess_data(filter_logS=True)
    print("\nCleaned DataFrame (first 5 rows):")
    print(data.head())
    
    # Save the cleaned DataFrame to CSV
    data.to_csv('delaney_cleaned.csv', index=False)
    print("\nSaved 'delaney_cleaned.csv' in project folder.")