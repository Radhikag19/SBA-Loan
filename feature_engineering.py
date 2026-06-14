import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set a random seed for reproducibility
np.random.seed(42)

print("Starting feature engineering process...")

# Step 1: Load the preprocessed data
print("Loading the preprocessed dataset...")
df = pd.read_csv("sba_loans_preprocessed.csv")
print(f"Dataset loaded with shape: {df.shape}")

# Make a copy to avoid changing the original data
df_fe = df.copy()

# Step 2: Identify the types of features
print("\nIdentifying feature types...")

# Numeric features suitable for scaling
numeric_features = ['Term', 'GrAppv', 'SBA_Appv', 'SBA_Percent', 'NoEmp', 
                    'CreateJob', 'RetainedJob', 'ProcessingTime', 'LoanPerEmployee']

# Categorical features for encoding
# Features suitable for ordinal encoding (have a clear order)
ordinal_features = ['NewExist']  # 1=Existing, 2=New, 0=Unknown

# Features suitable for one-hot encoding (no inherent order)
onehot_features = ['LowDoc', 'UrbanRural', 'RevLineCr', 'State', 'Industry_Category']

print(f"Numeric features: {len(numeric_features)}")
print(f"Ordinal features: {len(ordinal_features)}")
print(f"One-hot features: {len(onehot_features)}")

# Step 3: Feature Scaling - Standardization (z-score normalization)
print("\nPerforming Standardization (z-score)...")
std_scaler = StandardScaler()
# Fix: Use a list comprehension to create the standardized column names
std_scaled = std_scaler.fit_transform(df_fe[numeric_features])
std_feature_names = [f + '_std' for f in numeric_features]
df_fe[std_feature_names] = std_scaled

# Check the results of standardization
print("After standardization, features have mean ≈ 0 and std ≈ 1:")
print(df_fe[std_feature_names].describe().loc[['mean', 'std']].round(2))

# Step 4: Feature Scaling - Normalization (Min-Max scaling to [0,1])
print("\nPerforming Normalization (min-max scaling)...")
minmax_scaler = MinMaxScaler()
# Fix: Use a list comprehension to create the normalized column names
norm_scaled = minmax_scaler.fit_transform(df_fe[numeric_features])
norm_feature_names = [f + '_norm' for f in numeric_features]
df_fe[norm_feature_names] = norm_scaled

# Check the results of normalization
print("After normalization, features are bounded between 0 and 1:")
print(df_fe[norm_feature_names].describe().loc[['min', 'max']].round(2))

# Step 5: Ordinal Encoding for features with inherent order
print("\nPerforming Ordinal Encoding...")
# Define categories for ordinal features
ordinal_categories = [
    # Categories for NewExist: Unknown, Existing, New
    [0, 1, 2]
]

# Create and fit the ordinal encoder
ordinal_encoder = OrdinalEncoder(categories=ordinal_categories)
df_fe['NewExist_ord'] = ordinal_encoder.fit_transform(df_fe[['NewExist']])

# Step 6: One-Hot Encoding for nominal categorical features
print("\nPerforming One-Hot Encoding...")
# We'll do one-hot encoding for a subset of features to keep the example manageable
# For a real project, you might need to consider dimensionality reduction techniques

# One-hot encode a subset of categorical features
onehot_subset = ['LowDoc', 'UrbanRural', 'RevLineCr']

# Create and fit the one-hot encoder (drop first category to avoid collinearity)
# Fix for older scikit-learn versions
try:
    # Try the newer parameter name first (for scikit-learn >= 1.2)
    onehot_encoder = OneHotEncoder(sparse_output=False, drop='first')
    onehot_encoded = onehot_encoder.fit_transform(df_fe[onehot_subset])
except TypeError:
    try:
        # Try the older parameter name (for scikit-learn >= 0.23, < 1.2)
        onehot_encoder = OneHotEncoder(sparse=False, drop='first')
        onehot_encoded = onehot_encoder.fit_transform(df_fe[onehot_subset])
    except TypeError:
        # For very old scikit-learn versions (< 0.23)
        onehot_encoder = OneHotEncoder(drop='first')
        onehot_encoded = onehot_encoder.fit_transform(df_fe[onehot_subset]).toarray()

# Get feature names
onehot_cols = []
for i, feature in enumerate(onehot_subset):
    cats = list(onehot_encoder.categories_[i])[1:]  # Skip the first category (dropped)
    for cat in cats:
        onehot_cols.append(f"{feature}_{cat}")

# Add the one-hot encoded features to the dataframe
df_fe[onehot_cols] = onehot_encoded

# Step 7: Handle high-cardinality features using frequency encoding
print("\nPerforming Frequency Encoding for high-cardinality features...")
# State has many categories, so we'll use frequency encoding
state_freq = df_fe['State'].value_counts(normalize=True)
df_fe['State_freq'] = df_fe['State'].map(state_freq)

# Step 8: Create interaction features for potentially meaningful combinations
print("\nCreating interaction features...")
# Loan amount per term (loan size per month)
df_fe['LoanPerMonth'] = df_fe['GrAppv'] / df_fe['Term']

# Loan-to-job ratio (cost per job created/retained)
df_fe['LoanPerJobCreated'] = df_fe['GrAppv'] / (df_fe['CreateJob'] + 1)  # +1 to avoid division by zero
df_fe['LoanPerTotalJobs'] = df_fe['GrAppv'] / (df_fe['CreateJob'] + df_fe['RetainedJob'] + 1)

# Step 9: Calculate additional ratio features
print("\nCreating ratio features...")
# SBA approval ratio
df_fe['SBA_Approval_Ratio'] = df_fe['SBA_Appv'] / df_fe['GrAppv']

# Jobs created to retained ratio
df_fe['Created_to_Retained_Ratio'] = df_fe['CreateJob'] / (df_fe['RetainedJob'] + 1)  # +1 to avoid division by zero

# Step 10: Create a few selected polynomial features
print("\nCreating polynomial features...")
# Square root of loan amount (for potentially better linear relationships)
df_fe['GrAppv_sqrt'] = np.sqrt(df_fe['GrAppv'])

# Square of number of employees (quadratic relationship)
df_fe['NoEmp_squared'] = df_fe['NoEmp'] ** 2

# Step 11: Save the feature-engineered dataset
print("\nSaving the feature-engineered dataset...")
df_fe.to_csv("sba_loans_feature_engineered.csv", index=False)
print(f"Feature-engineered dataset saved with shape: {df_fe.shape}")

# Step 12: Visualize some of the new features
print("\nCreating visualizations for new features...")
viz_dir = "feature_engineering_viz"
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)

# Plot standardized vs. normalized features
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.histplot(df_fe['GrAppv_std'], kde=True, color='blue')
plt.title('Standardized Loan Amount')
plt.xlabel('Value (z-score)')

plt.subplot(1, 2, 2)
sns.histplot(df_fe['GrAppv_norm'], kde=True, color='green')
plt.title('Normalized Loan Amount')
plt.xlabel('Value (0-1 scale)')

plt.tight_layout()
plt.savefig(f"{viz_dir}/scaled_features_comparison.png")
plt.close()

# Plot some interaction features
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x='LoanPerMonth', y='Default', data=df_fe, alpha=0.5)
plt.title('Loan Amount per Month vs. Default')
plt.xlabel('Loan Amount per Month ($)')
plt.ylabel('Default Status')

plt.subplot(1, 2, 2)
sns.boxplot(x='Default', y='LoanPerTotalJobs', data=df_fe)
plt.title('Loan per Total Jobs Created/Retained by Default Status')
plt.xlabel('Default Status')
plt.ylabel('Loan Amount per Job ($)')
plt.yscale('log')  # Use log scale for better visualization

plt.tight_layout()
plt.savefig(f"{viz_dir}/interaction_features.png")
plt.close()

# Plot the frequency encoding
plt.figure(figsize=(10, 6))
df_fe.sort_values('State_freq', ascending=False).drop_duplicates('State')[['State', 'State_freq']].head(20).plot(
    kind='bar', x='State', y='State_freq', color='purple')
plt.title('Top 20 States by Frequency')
plt.xlabel('State')
plt.ylabel('Frequency')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{viz_dir}/state_frequency_encoding.png")
plt.close()

print(f"\nFeature engineering complete! Results saved to: sba_loans_feature_engineered.csv")
print(f"Visualizations saved to {viz_dir}/ directory")

# Print a summary of the added features
print("\nSummary of feature engineering:")
print(f"Original features: {df.shape[1]}")
print(f"Features after engineering: {df_fe.shape[1]}")
print(f"New features added: {df_fe.shape[1] - df.shape[1]}")
print("\nFeature categories created:")
print(f"- Standardized features ({len(numeric_features)})")
print(f"- Normalized features ({len(numeric_features)})")
print(f"- Ordinal encoded features ({len(ordinal_features)})")
print(f"- One-hot encoded features ({len(onehot_cols)})")
print(f"- Frequency encoded features (1)")
print(f"- Interaction features (3)")
print(f"- Ratio features (2)")
print(f"- Polynomial features (2)") 