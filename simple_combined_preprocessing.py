import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set display options for better output readability
pd.set_option('display.max_columns', None)

print("Starting simplified preprocessing...")

# Step 1: Load the dataset
print("Loading the SBA loan dataset...")
df = pd.read_csv("Project2.csv", low_memory=False)
print(f"Dataset loaded with shape: {df.shape}")

# Helper function to clean currency values
def clean_currency(x):
    """Convert currency strings to float by removing $ and commas"""
    if pd.isna(x):
        return np.nan
    elif isinstance(x, (int, float)):
        return float(x)
    else:
        # Remove $ signs, commas, and convert to float
        return float(re.sub(r'[^\d.]', '', str(x)))

# Step 2: Create target variable
print("\nCreating binary target variable for loan default...")
# Create target variable (Default: 1 for CHGOFF, 0 for P I F)
df['Default'] = df['MIS_Status'].map({'CHGOFF': 1, 'P I F': 0})
# Drop rows with missing target values
df = df.dropna(subset=['Default'])
print(f"Default rate: {df['Default'].mean()*100:.2f}%")
print(f"Dataset shape after keeping only resolved loans: {df.shape}")

# Step 3: Clean financial features
print("\nCleaning financial features...")
# Clean currency columns
for col in ['GrAppv', 'SBA_Appv', 'DisbursementGross']:
    df[col] = df[col].apply(clean_currency)

# Create SBA percentage of total loan
df['SBA_Percent'] = df['SBA_Appv'] / df['GrAppv'] * 100
# Fix any invalid values
df.loc[~df['SBA_Percent'].between(0, 100), 'SBA_Percent'] = np.nan
df['SBA_Percent'].fillna(df['SBA_Percent'].median(), inplace=True)

# Step 4: Process temporal features
print("\nProcessing temporal features...")
# Convert date columns to datetime
date_columns = ['ApprovalDate', 'DisbursementDate']
for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors='coerce')

# Calculate time between approval and disbursement
df['ProcessingTime'] = (df['DisbursementDate'] - df['ApprovalDate']).dt.days
# Handle negative or unreasonable processing times
df.loc[df['ProcessingTime'] < 0, 'ProcessingTime'] = np.nan
df.loc[df['ProcessingTime'] > 365, 'ProcessingTime'] = np.nan
df['ProcessingTime'].fillna(df['ProcessingTime'].median(), inplace=True)

# Clean up Term feature (loan length in months)
df['Term'] = pd.to_numeric(df['Term'], errors='coerce')
# Reasonable term limits (between 1 and 360 months)
df.loc[df['Term'] <= 0, 'Term'] = np.nan
df.loc[df['Term'] > 360, 'Term'] = np.nan
df['Term'].fillna(df['Term'].median(), inplace=True)

# Step 5: Process industry features
print("\nProcessing industry features...")
# Create industry sector from NAICS code
df['NAICS'] = df['NAICS'].astype(str)
df['Industry_Sector'] = df['NAICS'].str[:2]

# Map NAICS codes to industry categories
industry_map = {
    '11': 'Agriculture',
    '21': 'Mining',
    '22': 'Utilities',
    '23': 'Construction',
    '31': 'Manufacturing',
    '32': 'Manufacturing',
    '33': 'Manufacturing',
    '42': 'Wholesale',
    '44': 'Retail',
    '45': 'Retail',
    '48': 'Transportation',
    '49': 'Transportation',
    '51': 'Information',
    '52': 'Finance',
    '53': 'Real Estate',
    '54': 'Professional Services',
    '55': 'Management',
    '56': 'Administrative',
    '61': 'Education',
    '62': 'Healthcare',
    '71': 'Arts',
    '72': 'Accommodation',
    '81': 'Other Services',
    '92': 'Public Admin'
}
df['Industry_Category'] = df['Industry_Sector'].map(industry_map)
df['Industry_Category'].fillna('Unknown', inplace=True)

# Step 6: Handle missing values
print("\nHandling missing values...")

# Fix LowDoc column
lowdoc_map = {
    'Y': 'Y',  # Keep as is
    'N': 'N',  # Keep as is
    '1': 'Y',  # Map '1' to 'Y'
    '0': 'N',  # Map '0' to 'N'
    'C': 'N',  # 'C' likely means 'Complete documentation'
    'S': 'Y',  # Based on domain knowledge
    'R': 'N',  # Based on domain knowledge
    'A': 'N'   # Based on domain knowledge
}

# Apply mapping and handle any remaining values as the mode
df['LowDoc'] = df['LowDoc'].map(lambda x: lowdoc_map.get(x, None))
df['LowDoc'] = df['LowDoc'].fillna(df['LowDoc'].mode()[0])

# For other categorical columns, fill with mode
for col in ['RevLineCr', 'NewExist', 'UrbanRural']:
    df[col] = df[col].fillna(df[col].mode()[0])

# For numeric columns, fill with median
for col in ['NoEmp', 'CreateJob', 'RetainedJob']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

# Step 7: Add geographic feature
print("\nAdding geographic feature...")
# Create state match indicator (1 if business state matches bank state)
df['SameState'] = (df['State'] == df['BankState']).astype(int)

# Step 8: Create a few simple derived features
print("\nCreating derived features...")
# Loan amount per employee (with +1 to avoid division by zero)
df['LoanPerEmployee'] = df['GrAppv'] / (df['NoEmp'] + 1)

# Step 9: Handle outliers for key numeric features
print("\nHandling outliers...")
numeric_cols = ['GrAppv', 'SBA_Appv', 'Term', 'NoEmp', 'CreateJob', 'RetainedJob', 'ProcessingTime']

# Cap values at 1st and 99th percentiles
for col in numeric_cols:
    p01 = np.nanpercentile(df[col], 1)
    p99 = np.nanpercentile(df[col], 99)
    df[col] = df[col].clip(lower=p01, upper=p99)

# Step 10: Select final features for the clean dataset
print("\nSelecting final features...")
selected_features = [
    # Loan characteristics
    'Term', 'GrAppv', 'SBA_Appv', 'SBA_Percent', 'Default',
    # Business characteristics
    'NoEmp', 'NewExist', 'UrbanRural', 'RevLineCr', 'LowDoc', 
    'CreateJob', 'RetainedJob', 'LoanPerEmployee',
    # Temporal feature
    'ProcessingTime',
    # Geographic features
    'State', 'BankState', 'SameState',
    # Industry feature
    'Industry_Category'
]

# Create clean dataset with selected features
df_clean = df[selected_features].copy()

# Fill any remaining missing values
for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        if df_clean[col].dtype in ['int64', 'float64']:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
        else:
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

# Step 11: Save the preprocessed data
print("\nSaving preprocessed dataset...")
df_clean.to_csv("sba_loans_preprocessed.csv", index=False)
print(f"Preprocessed dataset saved with shape: {df_clean.shape}")

# Step 12: Create basic visualizations
print("\nCreating basic visualizations...")
viz_dir = "visualizations"
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)

# Default rate pie chart
plt.figure(figsize=(8, 6))
df_clean['Default'].value_counts().plot(kind='pie', autopct='%1.1f%%', 
                                      colors=['lightgreen', 'salmon'], 
                                      labels=['Paid in Full', 'Default'])
plt.title('SBA Loan Default Rate')
plt.ylabel('')
plt.savefig(f"{viz_dir}/default_rate_pie.png")
plt.close()

# Loan amount by default status
plt.figure(figsize=(10, 6))
df_clean.boxplot(column='GrAppv', by='Default')
plt.title('Loan Amount by Default Status')
plt.suptitle('')  # Remove the automatic title
plt.xlabel('Default Status (0=Paid, 1=Default)')
plt.ylabel('Loan Amount ($)')
plt.savefig(f"{viz_dir}/loan_amount_by_default.png")
plt.close()

# Term vs Default rate
plt.figure(figsize=(12, 6))
term_groups = pd.cut(df_clean['Term'], bins=[0, 60, 120, 180, 240, 360], 
                   labels=['0-60', '61-120', '121-180', '181-240', '241-360'])
term_default = df_clean.groupby(term_groups)['Default'].mean() * 100
term_default.plot(kind='bar', color='skyblue')
plt.title('Default Rate (%) by Loan Term')
plt.ylabel('Default Rate (%)')
plt.xlabel('Loan Term (months)')
plt.savefig(f"{viz_dir}/term_default_rate.png")
plt.close()

# Industry category default rates
plt.figure(figsize=(14, 8))
industry_default = df_clean.groupby('Industry_Category')['Default'].mean().sort_values(ascending=False) * 100
industry_default.plot(kind='bar', color='lightblue')
plt.title('Default Rate (%) by Industry Category')
plt.ylabel('Default Rate (%)')
plt.xlabel('Industry Category')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f"{viz_dir}/industry_default_rate.png")
plt.close()

print(f"\nPreprocessing complete! Dataset saved as sba_loans_preprocessed.csv")
print(f"Visualizations saved to {viz_dir}/ directory") 