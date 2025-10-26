import pandas as pd
import numpy as np


def load_data():
    """Load all experimental datasets."""
    return {
        'biomass': pd.read_csv('biomass_gDW_L.csv'),
        'glucose': pd.read_csv('glucose_mM.csv'),
        'ethanol': pd.read_csv('ethanol_mM.csv'),
        'glycerol': pd.read_csv('glycerol_mM.csv')
    }


def get_strain_groups():
    """Define strain groupings with biological replicates."""
    return {
        'Dom90': ['Dom90 1', 'Dom90 2'],
        'NDE1': ['NDE1 3', 'NDE1 4'],
        'NDE2': ['NDE2 3', 'NDE2 5'],
        'GPD1': ['GPD1 7', 'GPD1 8'],
        'GPD2': ['GPD2 1', 'GPD2 2']
    }


def verify_data(data, strain_groups):
    """Perform data quality checks."""
    biomass = data['biomass']
    glucose = data['glucose']
    ethanol = data['ethanol']
    glycerol = data['glycerol']
    
    print("Data Loading and Verification")
    print("=" * 60)
    
    # Check dimensions
    print(f"\nDatasets loaded:")
    for name, df in data.items():
        print(f"  {name}: {df.shape[0]} timepoints, {df.shape[1]-1} strains")
    
    # Check missing values
    missing_total = sum(df.isna().sum().sum() for df in data.values())
    if missing_total > 0:
        print(f"  Warning: {missing_total} missing values detected")
    
    # Verify strain columns
    missing_strains = []
    for strain_name, replicates in strain_groups.items():
        missing = [col for col in replicates if col not in biomass.columns]
        if missing:
            missing_strains.append(f"{strain_name}: {missing}")
    
    if missing_strains:
        print(f"  Error: Missing columns - {', '.join(missing_strains)}")
        return False
    
    print("  All quality checks passed\n")
    return True


def main():
    data = load_data()
    strain_groups = get_strain_groups()
    
    if verify_data(data, strain_groups):
        print("Step 1 complete. Ready for rate calculation.\n")
        return 0
    else:
        print("Step 1 failed. Please check input data.\n")
        return 1


if __name__ == '__main__':
    exit(main())