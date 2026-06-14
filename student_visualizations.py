import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('pastel')

# Create directory for visualizations if it doesn't exist
viz_dir = "student_visualizations"
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)

# Load the preprocessed data
print("Loading preprocessed data...")
df = pd.read_csv("sba_loans_preprocessed.csv")
print(f"Data loaded with shape: {df.shape}")

# 1. Default Rate Overview (Pie Chart)
def plot_default_overview():
    print("Creating default rate overview pie chart...")
    plt.figure(figsize=(10, 6))
    default_counts = df['Default'].value_counts()
    total = len(df)
    default_rate = default_counts[1] / total * 100
    
    # Calculate totals for the annotation
    total_loans = total
    paid_in_full = default_counts[0]
    defaulted = default_counts[1]
    
    # Create pie chart with better colors and formatting
    plt.pie([1 - default_rate/100, default_rate/100], 
            labels=['Paid in Full', 'Default'],
            autopct='%1.1f%%', 
            colors=['lightgreen', 'salmon'],
            startangle=90,
            explode=(0, 0.1),
            shadow=True)
    
    plt.title('SBA Loan Default Rate Overview', fontsize=16, pad=20)
    
    # Add annotation with total counts
    plt.annotate(f'Total Loans: {total_loans:,}\nPaid in Full: {paid_in_full:,}\nDefaulted: {defaulted:,}',
                xy=(0.5, 0.05), xycoords='figure fraction', ha='center',
                bbox=dict(boxstyle="round,pad=0.5", fc='lightgray', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_rate_overview.png")
    plt.close()

# 2. Default Rate by Loan Documentation Flag
def plot_default_by_lowdoc():
    print("Creating default rate by low documentation flag...")
    plt.figure(figsize=(10, 6))
    
    # Group by LowDoc and calculate default rate
    lowdoc_default = df.groupby('LowDoc')['Default'].mean() * 100
    
    # Create colorful bar chart
    ax = lowdoc_default.plot(kind='bar', color='orangered')
    
    # Improve formatting
    plt.title('Default Rate by Low Documentation Flag', fontsize=16)
    plt.xlabel('Low Documentation (Y/N)', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    
    # Add data labels on top of bars
    for i, v in enumerate(lowdoc_default):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=11)
    
    plt.ylim(0, lowdoc_default.max() * 1.2)  # Add some space for labels
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_lowdoc.png")
    plt.close()

# 3. Default Rate by Top 10 Banks
def plot_default_by_banks():
    print("Creating default rate by top banks...")
    # Group by Bank and calculate default rate and count
    bank_stats = df.groupby('BankState').agg(
        default_rate=('Default', lambda x: np.mean(x) * 100),
        loan_count=('Default', 'count')
    ).reset_index()
    
    # Get top 10 banks by loan count
    top_banks = bank_stats.sort_values('loan_count', ascending=False).head(10)
    
    plt.figure(figsize=(12, 7))
    
    # Create bar chart with color gradient
    colors = sns.light_palette("purple", n_colors=len(top_banks))
    bars = plt.bar(top_banks['BankState'], top_banks['default_rate'], color=colors)
    
    # Add data labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', fontsize=10)
    
    plt.title('Default Rate by Top 10 Banks', fontsize=16)
    plt.xlabel('Bank', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_top_banks.png")
    plt.close()

# 4. Default Rate by Business Size (Number of Employees)
def plot_default_by_business_size():
    print("Creating default rate by business size...")
    # Create employee size categories
    employee_bins = [0, 5, 10, 25, 50, 100, 500, float('inf')]
    employee_labels = ['1-5', '6-10', '11-25', '26-50', '51-100', '101-500', '500+']
    
    df['employee_category'] = pd.cut(df['NoEmp'], bins=employee_bins, labels=employee_labels)
    
    # Calculate default rates - add observed=True to fix warning
    emp_default = df.groupby('employee_category', observed=True)['Default'].mean() * 100
    
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    ax = emp_default.plot(kind='bar', color='darkorange')
    
    # Add data labels
    for i, v in enumerate(emp_default):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.title('Default Rate by Business Size (Number of Employees)', fontsize=16)
    plt.xlabel('Number of Employees', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.ylim(0, emp_default.max() * 1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_business_size.png")
    plt.close()

# 5. Default Rate by Loan Term Length
def plot_default_by_term():
    print("Creating default rate by loan term length...")
    # Create term categories
    term_bins = [0, 12, 36, 60, 120, 240, 360]
    term_labels = ['<1 yr', '1-3 yrs', '3-5 yrs', '5-10 yrs', '10-20 yrs', '20-30 yrs']
    
    df['term_category'] = pd.cut(df['Term'], bins=term_bins, labels=term_labels)
    
    # Calculate default rates - add observed=True to fix warning
    term_default = df.groupby('term_category', observed=True)['Default'].mean() * 100
    
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    ax = term_default.plot(kind='bar', color='crimson')
    
    # Add data labels
    for i, v in enumerate(term_default):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center')
    
    plt.title('Default Rate by Loan Term Length', fontsize=16)
    plt.xlabel('Term Length', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.ylim(0, term_default.max() * 1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_term.png")
    plt.close()

# 6. Default Rate by Loan Amount Size
def plot_default_by_loan_amount():
    print("Creating default rate by loan amount...")
    # Define loan amount categories
    # Determine reasonable boundaries based on the data
    amount_quantiles = df['GrAppv'].quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0]).values
    
    # Create loan amount categories
    df['loan_size_category'] = pd.cut(
        df['GrAppv'], 
        bins=amount_quantiles, 
        labels=['Very Small', 'Small', 'Medium', 'Large', 'Very Large']
    )
    
    # Calculate default rates - add observed=True to fix warning
    amount_default = df.groupby('loan_size_category', observed=True)['Default'].mean() * 100
    
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    ax = amount_default.plot(kind='bar', color='royalblue')
    
    # Add data labels
    for i, v in enumerate(amount_default):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.title('Default Rate by Loan Amount Size', fontsize=16)
    plt.xlabel('Loan Amount Category', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.ylim(0, amount_default.max() * 1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_loan_amount.png")
    plt.close()

# 7. Default Rate by Business Type
def plot_default_by_business_type():
    print("Creating default rate by business type...")
    # Map NewExist values to more readable labels
    business_type_map = {1: 'Existing', 2: 'New', 0: 'Unknown'}
    df['business_type'] = df['NewExist'].map(business_type_map)
    
    # Calculate default rates
    business_default = df.groupby('business_type')['Default'].mean() * 100
    
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    ax = business_default.plot(kind='bar', color='forestgreen')
    
    # Add data labels
    for i, v in enumerate(business_default):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.title('Default Rate by Business Type', fontsize=16)
    plt.xlabel('Business Type', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.ylim(0, business_default.max() * 1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_business_type.png")
    plt.close()

# 8. Default Rate by State (%)
def plot_default_by_state():
    print("Creating default rate by state...")
    # Calculate state default rates
    state_default = df.groupby('State')['Default'].mean() * 100
    
    # Define colormap for heatmap
    cmap = plt.cm.RdYlGn_r  # Red-Yellow-Green reversed (red=high, green=low)
    
    plt.figure(figsize=(12, 8))
    
    # Create horizontal bar chart
    ax = state_default.sort_values().plot(kind='barh', 
                                         colormap=cmap,
                                         width=0.8)
    
    # Add values to bars
    for i, v in enumerate(state_default.sort_values()):
        ax.text(v + 0.5, i, f'{v:.1f}%', va='center')
    
    plt.title('Default Rate by State (%)', fontsize=16)
    plt.xlabel('Default Rate (%)', fontsize=12)
    plt.ylabel('State', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_state.png")
    plt.close()

# 9. Top and Bottom States by Default Rate
def plot_top_bottom_states():
    print("Creating top and bottom states by default rate...")
    # Calculate state default rates - Fix by using separate aggregations
    state_defaults = df.groupby('State')['Default'].mean() * 100
    state_counts = df.groupby('State')['Default'].count()
    
    # Combine into a DataFrame
    state_default = pd.DataFrame({
        'default_rate': state_defaults,
        'count': state_counts
    }).reset_index()
    
    # Get states with meaningful sample sizes (at least 100 loans)
    state_default = state_default[state_default['count'] >= 100]
    
    # Get top 10 and bottom 10 states
    top_states = state_default.sort_values('default_rate', ascending=False).head(10)
    bottom_states = state_default.sort_values('default_rate').head(10)
    
    plt.figure(figsize=(14, 8))
    
    # Create subplots for top and bottom states
    plt.subplot(1, 2, 1)
    ax1 = sns.barplot(x='State', y='default_rate', data=top_states, palette='Reds_r')
    plt.title('Top 10 States by Default Rate', fontsize=14)
    plt.xlabel('State', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.xticks(rotation=45)
    
    # Add average line
    avg_rate = df['Default'].mean() * 100
    plt.axhline(y=avg_rate, color='black', linestyle='--', alpha=0.7)
    plt.text(0, avg_rate + 1, f'National Average: {avg_rate:.1f}%', fontsize=10)
    
    # Add data labels
    for i, row in enumerate(top_states.itertuples()):
        ax1.text(i, row.default_rate + 0.5, f'{row.default_rate:.1f}%', ha='center')
    
    plt.subplot(1, 2, 2)
    ax2 = sns.barplot(x='State', y='default_rate', data=bottom_states, palette='Greens_r')
    plt.title('Bottom 10 States by Default Rate', fontsize=14)
    plt.xlabel('State', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.xticks(rotation=45)
    
    # Add average line
    plt.axhline(y=avg_rate, color='black', linestyle='--', alpha=0.7)
    plt.text(0, avg_rate - 5, f'National Average: {avg_rate:.1f}%', fontsize=10)
    
    # Add data labels
    for i, row in enumerate(bottom_states.itertuples()):
        ax2.text(i, row.default_rate + 0.5, f'{row.default_rate:.1f}%', ha='center')
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/top_bottom_states.png")
    plt.close()

# 10. Default Rate by Urban/Rural Classification
def plot_default_by_urban_rural():
    print("Creating default rate by urban/rural classification...")
    # Map codes to readable values
    urban_rural_map = {1: 'Urban', 2: 'Rural', 0: 'Undefined'}
    df['area_type'] = df['UrbanRural'].map(urban_rural_map)
    
    # Calculate default rates
    urban_rural_default = df.groupby('area_type')['Default'].mean() * 100
    
    plt.figure(figsize=(10, 6))
    
    # Create bar chart with color coding
    colors = ['steelblue', 'sienna', 'mediumseagreen']
    ax = urban_rural_default.plot(kind='bar', color=colors)
    
    # Add data labels
    for i, v in enumerate(urban_rural_default):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.title('Default Rate by Urban/Rural Classification', fontsize=16)
    plt.xlabel('Area Type', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.ylim(0, urban_rural_default.max() * 1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_urban_rural.png")
    plt.close()

# 11. Top Industries by Default Rate
def plot_top_industries_default():
    print("Creating top industries by default rate...")
    # Calculate industry default rates - Fix by using separate aggregations
    industry_defaults = df.groupby('Industry_Category')['Default'].mean() * 100
    industry_counts = df.groupby('Industry_Category')['Default'].count()
    
    # Combine into a DataFrame
    industry_default = pd.DataFrame({
        'default_rate': industry_defaults,
        'count': industry_counts
    }).reset_index()
    
    # Get industries with meaningful sample sizes (at least 100 loans)
    industry_default = industry_default[industry_default['count'] >= 100]
    
    # Get top 15 industries by default rate
    top_industries = industry_default.sort_values('default_rate', ascending=False).head(15)
    
    plt.figure(figsize=(12, 8))
    
    # Create horizontal bar chart
    ax = sns.barplot(x='default_rate', y='Industry_Category', data=top_industries, 
                    palette='Reds_r', orient='h')
    
    # Add data labels
    for i, row in enumerate(top_industries.itertuples()):
        ax.text(row.default_rate + 0.5, i, f'{row.default_rate:.1f}%', va='center')
    
    plt.title('Top 15 Industries by Default Rate', fontsize=16)
    plt.xlabel('Default Rate (%)', fontsize=12)
    plt.ylabel('Industry', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/top_industries_default.png")
    plt.close()

# 12. Top Industries by Loan Amount
def plot_top_industries_loan_amount():
    print("Creating top industries by average loan amount...")
    # Calculate industry loan amounts - Fix by using separate aggregations
    industry_loans = df.groupby('Industry_Category')['GrAppv'].mean()
    industry_counts = df.groupby('Industry_Category')['GrAppv'].count()
    
    # Combine into a DataFrame
    industry_loan = pd.DataFrame({
        'avg_loan': industry_loans,
        'count': industry_counts
    }).reset_index()
    
    # Get industries with meaningful sample sizes (at least 100 loans)
    industry_loan = industry_loan[industry_loan['count'] >= 100]
    
    # Get top 15 industries by loan amount
    top_industries = industry_loan.sort_values('avg_loan', ascending=False).head(15)
    
    plt.figure(figsize=(12, 8))
    
    # Create horizontal bar chart
    ax = sns.barplot(x='avg_loan', y='Industry_Category', data=top_industries, 
                   palette='Blues_r', orient='h')
    
    # Add data labels with dollar formatting
    for i, row in enumerate(top_industries.itertuples()):
        ax.text(row.avg_loan + 5000, i, f'${row.avg_loan:,.0f}', va='center')
    
    plt.title('Top 15 Industries by Average Loan Amount', fontsize=16)
    plt.xlabel('Average Loan Amount ($)', fontsize=12)
    plt.ylabel('Industry', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Format x-axis to show dollar amounts properly
    from matplotlib.ticker import FuncFormatter
    def currency_formatter(x, pos):
        return f'${x:,.0f}'
    ax.xaxis.set_major_formatter(FuncFormatter(currency_formatter))
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/top_industries_loan_amount.png")
    plt.close()

# 13. Default Rate by SBA Guarantee Percentage
def plot_default_by_sba_guarantee():
    print("Creating default rate by SBA guarantee percentage...")
    # Create SBA guarantee percentage categories
    sba_bins = [0, 25, 50, 75, 85, 100]
    sba_labels = ['0-25%', '25-50%', '50-75%', '75-85%', '85-100%']
    
    df['sba_guarantee_category'] = pd.cut(df['SBA_Percent'], bins=sba_bins, labels=sba_labels)
    
    # Calculate default rates and counts - Fix by using separate aggregations
    sba_defaults = df.groupby('sba_guarantee_category', observed=True)['Default'].mean() * 100
    sba_counts = df.groupby('sba_guarantee_category', observed=True)['Default'].count()
    
    # Combine into a DataFrame
    sba_stats = pd.DataFrame({
        'default_rate': sba_defaults,
        'count': sba_counts
    }).reset_index()
    
    plt.figure(figsize=(12, 6))
    
    # Create bar chart with gradient colors
    colors = sns.color_palette("YlOrRd", len(sba_stats))
    ax = sns.barplot(x='sba_guarantee_category', y='default_rate', data=sba_stats, palette=colors)
    
    # Add count information to the bars
    for i, row in enumerate(sba_stats.itertuples()):
        ax.text(i, row.default_rate + 0.5, f'{row.default_rate:.1f}%', ha='center')
        ax.text(i, 1, f'n = {row.count:,}', ha='center', color='black', fontsize=9)
    
    # Add average line
    avg_rate = df['Default'].mean() * 100
    plt.axhline(y=avg_rate, color='black', linestyle='--', alpha=0.7)
    plt.text(0, avg_rate + 1, f'Overall Average: {avg_rate:.1f}%', fontsize=10)
    
    plt.title('Default Rate by SBA Guarantee Percentage Range', fontsize=16)
    plt.xlabel('SBA Guarantee Percentage Range', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_sba_guarantee.png")
    plt.close()

# 14. Default Rate Trend by Fiscal Year
def plot_default_trend_by_year():
    # This requires the original dataset with fiscal year information
    # For student purposes, we'll mock this up
    print("Note: Default rate trend by fiscal year requires the original dataset with year information")
    print("Creating a mock visualization for educational purposes...")
    
    # Mock data for demonstration
    years = list(range(1990, 2015))
    default_rates = [5.2, 4.8, 4.9, 2.5, 2.1, 3.5, 6.2, 8.4, 10.5, 12.1, 
                    11.8, 9.5, 7.8, 8.2, 9.4, 12.5, 13.2, 17.5, 21.4, 
                    22.5, 18.9, 15.4, 14.2, 12.8, 11.5]
    
    plt.figure(figsize=(12, 6))
    
    # Create line plot
    plt.plot(years, default_rates, marker='o', linestyle='-', color='red', 
             linewidth=2, markersize=6)
    
    plt.title('Default Rate Trend by Fiscal Year', fontsize=16)
    plt.xlabel('Fiscal Year', fontsize=12)
    plt.ylabel('Default Rate (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Customize x-axis
    plt.xticks(years[::5])  # Show every 5th year
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_trend_by_year.png")
    plt.close()

# 15. Correlation Heatmap
def plot_correlation_heatmap():
    print("Creating correlation heatmap...")
    # Select numeric columns for correlation
    numeric_cols = ['Term', 'GrAppv', 'SBA_Appv', 'SBA_Percent', 
                   'NoEmp', 'CreateJob', 'RetainedJob', 
                   'ProcessingTime', 'LoanPerEmployee', 'Default']
    
    # Calculate correlation matrix
    corr = df[numeric_cols].corr()
    
    plt.figure(figsize=(12, 10))
    
    # Create heatmap with improved appearance
    mask = np.triu(np.ones_like(corr, dtype=bool))  # Create a mask for the upper triangle
    cmap = sns.diverging_palette(220, 10, as_cmap=True)  # Use a better colormap
    
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
               square=True, linewidths=.5, annot=True, fmt='.2f', cbar_kws={"shrink": .8})
    
    plt.title('Correlation Heatmap of Numeric Features', fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/correlation_heatmap.png")
    plt.close()

# 16. Multivariate Analysis: Default Rate by Loan Term and Size
def plot_default_by_term_and_size():
    print("Creating default rate by loan term and size matrix...")
    # Create term categories
    term_bins = [0, 36, 120, 360]
    term_labels = ['Short_Term', 'Medium_Term', 'Long_Term']
    df['term_category'] = pd.cut(df['Term'], bins=term_bins, labels=term_labels)
    
    # Create loan size categories (using quantiles for even distribution)
    size_bins = df['GrAppv'].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).values
    size_labels = ['Very_Small', 'Small', 'Medium', 'Large', 'Very_Large']
    df['size_category'] = pd.cut(df['GrAppv'], bins=size_bins, labels=size_labels)
    
    # Calculate default rates and counts for each combination - Fix by using separate aggregations
    # Use MultiIndex groupby
    grouped = df.groupby(['term_category', 'size_category'], observed=True)
    
    default_rates = grouped['Default'].mean() * 100
    counts = grouped['Default'].count()
    
    # Reshape for heatmap
    default_rates_matrix = default_rates.unstack()
    counts_matrix = counts.unstack()
    
    # Prepare annotations with both rate and count information
    annotations = np.empty_like(default_rates_matrix, dtype=object)
    for i in range(default_rates_matrix.shape[0]):
        for j in range(default_rates_matrix.shape[1]):
            rate = default_rates_matrix.iloc[i, j]
            count = counts_matrix.iloc[i, j]
            if not pd.isna(rate):
                annotations[i, j] = f"{rate:.1f}\n\nn={count:,}"
            else:
                annotations[i, j] = ""
    
    plt.figure(figsize=(14, 8))
    
    # Create the heatmap
    ax = sns.heatmap(default_rates_matrix, annot=annotations, fmt="", cmap="YlOrRd",
                    linewidths=.5, linecolor='white', cbar_kws={'label': 'Default Rate (%)'})
    
    # Improve formatting
    plt.title('Default Rate (%) by Loan Term and Loan Size', fontsize=16, pad=20)
    plt.xlabel('Loan Size Category', fontsize=12)
    plt.ylabel('Loan Term Category', fontsize=12)
    
    # Fix the orientation of the annotations
    for text in ax.texts:
        text.set_fontsize(9)
    
    plt.tight_layout()
    plt.savefig(f"{viz_dir}/default_by_term_and_size.png")
    plt.close()

# Run all the visualization functions
if __name__ == "__main__":
    # Run all visualizations
    plot_default_overview()
    plot_default_by_lowdoc()
    plot_default_by_banks()
    plot_default_by_business_size()
    plot_default_by_term()
    plot_default_by_loan_amount()
    plot_default_by_business_type()
    plot_default_by_state()
    plot_default_by_urban_rural()
    plot_top_bottom_states()
    plot_top_industries_default()
    plot_top_industries_loan_amount()
    plot_default_by_sba_guarantee()
    plot_default_trend_by_year()
    plot_correlation_heatmap()
    plot_default_by_term_and_size()
    
    print(f"\nAll visualizations completed and saved to '{viz_dir}/' directory!")
    print("Note: Make sure to run the preprocessing script first to generate the preprocessed data file.") 