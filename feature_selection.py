import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif, chi2, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os

# Create directory for visualizations if it doesn't exist
viz_dir = "feature_selection_viz"
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)

print("Starting feature selection process...")

# Step 1: Load the preprocessed data
print("Loading the preprocessed dataset...")
df = pd.read_csv("sba_loans_preprocessed.csv")
print(f"Dataset loaded with shape: {df.shape}")

# Step 2: Separate features and target
print("\nSeparating features and target...")
X = df.drop('Default', axis=1)
y = df['Default']

# Remove non-numeric columns temporarily for initial feature selection
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
X_numeric = X[numeric_cols]

print(f"Number of features: {X.shape[1]}")
print(f"Number of numeric features: {X_numeric.shape[1]}")

# Step 3: Scale numeric features for statistical methods
print("\nScaling numeric features...")
scaler = StandardScaler()
X_numeric_scaled = scaler.fit_transform(X_numeric)
X_numeric_scaled = pd.DataFrame(X_numeric_scaled, columns=numeric_cols)

# Step 4: Feature Selection Method 1 - ANOVA F-value (for classification)
print("\nMethod 1: Univariate Feature Selection using ANOVA F-test...")
k_features = min(10, len(numeric_cols))  # Select top 10 features or all if less than 10
selector_f = SelectKBest(f_classif, k=k_features)
selector_f.fit(X_numeric_scaled, y)

# Get feature scores and p-values
f_scores = pd.DataFrame({
    'Feature': numeric_cols,
    'F_Score': selector_f.scores_,
    'P_Value': selector_f.pvalues_
})
f_scores = f_scores.sort_values('F_Score', ascending=False)

print("Top features based on ANOVA F-test:")
print(f_scores.head(10))

# Visualize F-scores
plt.figure(figsize=(12, 8))
sns.barplot(x='F_Score', y='Feature', data=f_scores.head(10), palette='viridis')
plt.title('Top 10 Features by ANOVA F-test', fontsize=14)
plt.xlabel('F Score (Higher = More Important)', fontsize=12)
plt.tight_layout()
plt.savefig(f"{viz_dir}/anova_feature_importance.png")
plt.close()

# Step 5: Feature Selection Method 2 - Mutual Information (for classification)
print("\nMethod 2: Mutual Information Feature Selection...")
selector_mi = SelectKBest(mutual_info_classif, k=k_features)
selector_mi.fit(X_numeric_scaled, y)

# Get feature scores
mi_scores = pd.DataFrame({
    'Feature': numeric_cols,
    'MI_Score': selector_mi.scores_
})
mi_scores = mi_scores.sort_values('MI_Score', ascending=False)

print("Top features based on Mutual Information:")
print(mi_scores.head(10))

# Visualize MI scores
plt.figure(figsize=(12, 8))
sns.barplot(x='MI_Score', y='Feature', data=mi_scores.head(10), palette='plasma')
plt.title('Top 10 Features by Mutual Information', fontsize=14)
plt.xlabel('Mutual Information Score (Higher = More Important)', fontsize=12)
plt.tight_layout()
plt.savefig(f"{viz_dir}/mutual_info_feature_importance.png")
plt.close()

# Step 6: Feature Selection Method 3 - Random Forest Feature Importance
print("\nMethod 3: Random Forest Feature Importance...")
# Train a Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_numeric_scaled, y)

# Get feature importances
rf_importances = pd.DataFrame({
    'Feature': numeric_cols,
    'Importance': rf.feature_importances_
})
rf_importances = rf_importances.sort_values('Importance', ascending=False)

print("Top features based on Random Forest importance:")
print(rf_importances.head(10))

# Visualize Random Forest importances
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=rf_importances.head(10), palette='magma')
plt.title('Top 10 Features by Random Forest Importance', fontsize=14)
plt.xlabel('Feature Importance (Higher = More Important)', fontsize=12)
plt.tight_layout()
plt.savefig(f"{viz_dir}/random_forest_feature_importance.png")
plt.close()

# Step 7: Feature Selection Method 4 - Logistic Regression with L1 (Lasso) regularization
print("\nMethod 4: Logistic Regression with L1 Regularization...")
# Train a Logistic Regression model with L1 regularization
lr = LogisticRegression(penalty='l1', solver='liblinear', random_state=42, max_iter=1000)
lr.fit(X_numeric_scaled, y)

# Get feature coefficients
lr_coefficients = pd.DataFrame({
    'Feature': numeric_cols,
    'Coefficient': np.abs(lr.coef_[0])  # Take absolute value
})
lr_coefficients = lr_coefficients.sort_values('Coefficient', ascending=False)

print("Top features based on Logistic Regression with L1 regularization:")
print(lr_coefficients.head(10))

# Visualize Logistic Regression coefficients
plt.figure(figsize=(12, 8))
sns.barplot(x='Coefficient', y='Feature', data=lr_coefficients.head(10), palette='rocket')
plt.title('Top 10 Features by Logistic Regression (L1) Coefficient Magnitude', fontsize=14)
plt.xlabel('Coefficient Magnitude (Higher = More Important)', fontsize=12)
plt.tight_layout()
plt.savefig(f"{viz_dir}/logistic_regression_feature_importance.png")
plt.close()

# Step 8: Combine all methods to get a consensus ranking
print("\nCombining all methods to get consensus feature ranking...")

# Create a DataFrame to store all rankings
all_rankings = pd.DataFrame({'Feature': numeric_cols})

# Add rankings from each method
all_rankings['ANOVA_Rank'] = all_rankings['Feature'].map(
    {feature: i+1 for i, feature in enumerate(f_scores['Feature'])})
all_rankings['MI_Rank'] = all_rankings['Feature'].map(
    {feature: i+1 for i, feature in enumerate(mi_scores['Feature'])})
all_rankings['RF_Rank'] = all_rankings['Feature'].map(
    {feature: i+1 for i, feature in enumerate(rf_importances['Feature'])})
all_rankings['LR_Rank'] = all_rankings['Feature'].map(
    {feature: i+1 for i, feature in enumerate(lr_coefficients['Feature'])})

# Calculate average rank
all_rankings['Avg_Rank'] = all_rankings[['ANOVA_Rank', 'MI_Rank', 'RF_Rank', 'LR_Rank']].mean(axis=1)
all_rankings = all_rankings.sort_values('Avg_Rank')

print("Consensus feature ranking:")
print(all_rankings.head(10))

# Visualize consensus rankings
plt.figure(figsize=(12, 8))
consensus_top10 = all_rankings.head(10)
sns.heatmap(
    consensus_top10[['ANOVA_Rank', 'MI_Rank', 'RF_Rank', 'LR_Rank']].T,
    annot=True, 
    cmap='YlGnBu', 
    fmt='.0f',
    xticklabels=consensus_top10['Feature'],
    yticklabels=['ANOVA', 'Mutual Info', 'Random Forest', 'Logistic Reg']
)
plt.title('Feature Ranking Consensus (Lower Rank = More Important)', fontsize=14)
plt.tight_layout()
plt.savefig(f"{viz_dir}/consensus_feature_ranking.png")
plt.close()

# Step 9: Create and save the final selected feature set
print("\nCreating final selected feature set...")
# Select top features from consensus ranking
top_n_features = 10  # You can change this number
selected_features = all_rankings['Feature'].head(top_n_features).tolist()

# Create a dataset with only the selected features plus the target
df_selected = df[selected_features + ['Default']]

# Save the selected feature dataset
df_selected.to_csv("sba_loans_selected_features.csv", index=False)
print(f"Selected feature dataset saved with {len(selected_features)} features to: sba_loans_selected_features.csv")

# Create a correlation heatmap of the selected features
plt.figure(figsize=(12, 10))
correlation = df_selected.corr()
mask = np.triu(np.ones_like(correlation, dtype=bool))
sns.heatmap(
    correlation, 
    mask=mask, 
    annot=True, 
    cmap='coolwarm', 
    fmt='.2f',
    linewidths=0.5
)
plt.title('Correlation Heatmap of Selected Features', fontsize=14)
plt.tight_layout()
plt.savefig(f"{viz_dir}/selected_features_correlation.png")
plt.close()

# Print summary of selected features and their importance
print("\nSummary of Selected Features:")
summary = pd.DataFrame({
    'Feature': selected_features,
    'ANOVA_Score': all_rankings.set_index('Feature').loc[selected_features, 'ANOVA_Rank'],
    'MI_Score': all_rankings.set_index('Feature').loc[selected_features, 'MI_Rank'],
    'RF_Importance': all_rankings.set_index('Feature').loc[selected_features, 'RF_Rank'],
    'LR_Coefficient': all_rankings.set_index('Feature').loc[selected_features, 'LR_Rank'],
    'Consensus_Rank': all_rankings.set_index('Feature').loc[selected_features, 'Avg_Rank']
})
print(summary.sort_values('Consensus_Rank'))

print("\nFeature selection complete!")
print(f"Visualizations saved to {viz_dir}/ directory") 