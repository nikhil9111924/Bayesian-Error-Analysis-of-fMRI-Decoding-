import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

print("Loading and Validating Final Analysis Data...")
# 1. Load the master dataset
try:
    df = pd.read_pickle('final_analysis_data.pkl')
except Exception as e:
    print(f"❌ Error loading pickle file: {e}")
    exit()

# ==========================================
# PART 0: RIGOROUS DATA AUDIT
# ==========================================
print("\n--- DATA INTEGRITY CHECK ---")
print(f"Total Sentences Recovered: {len(df)}")
if len(df) < 500:
    print("⚠️ WARNING: A large number of sentences were lost during alignment. Check the text formatting.")

# Check for NaNs
nan_counts = df.isna().sum()
if nan_counts.any():
    print(f"⚠️ WARNING: Found Missing Values in columns:\n{nan_counts[nan_counts > 0]}")
else:
    print("✅ No missing values found.")

# Ensure the Decoding Error makes mathematical sense (Should be a positive float)
if df['fMRI_Decoding_Error'].min() < 0:
    print("❌ ERROR: Decoding error is negative. This is mathematically impossible for an absolute residual.")
    exit()
elif df['fMRI_Decoding_Error'].mean() == 0:
    print("❌ ERROR: Mean decoding error is exactly 0. The model failed to train.")
    exit()
else:
    print(f"✅ Decoding Errors validated. Mean Error: {df['fMRI_Decoding_Error'].mean():.4f}")

# Drop any accidental NaNs to ensure clean math
df_clean = df.dropna(subset=['Ambiguity_Score', 'fMRI_Decoding_Error'])

# ==========================================
# PART 1: STATISTICAL TESTING
# ==========================================
print("\n--- HYPOTHESIS TESTING RESULTS ---")

# A. Correlation Analysis
# We use Spearman correlation because ambiguity scores are highly skewed (many 0s for literal sentences)
spearman_corr, p_s = stats.spearmanr(df_clean['Ambiguity_Score'], df_clean['fMRI_Decoding_Error'])
pearson_corr, p_p = stats.pearsonr(df_clean['Ambiguity_Score'], df_clean['fMRI_Decoding_Error'])

print(f"Spearman Correlation (rho): {spearman_corr:.4f} (p-value: {p_s:.4e})")
print(f"Pearson Correlation (r):    {pearson_corr:.4f} (p-value: {p_p:.4e})")

# B. T-Test (Literal vs. Non-Literal)
literal_errors = df_clean[df_clean['Pragmatic_Category'] == 'Literal']['fMRI_Decoding_Error']
non_literal_errors = df_clean[df_clean['Pragmatic_Category'] != 'Literal']['fMRI_Decoding_Error']

# Welch's t-test (equal_var=False) is safer since our class sizes are imbalanced
t_stat, p_t = stats.ttest_ind(literal_errors, non_literal_errors, equal_var=False)

print(f"\nMean Decoding Error (Literal):     {literal_errors.mean():.6f}")
print(f"Mean Decoding Error (Non-Literal): {non_literal_errors.mean():.6f}")
print(f"Welch's T-Test: t-statistic = {t_stat:.4f}, p-value = {p_t:.4e}")

if p_t < 0.05 and non_literal_errors.mean() > literal_errors.mean():
    print("\n✅ HYPOTHESIS CONFIRMED: BERT struggles significantly more to predict brain activity for sentences requiring pragmatic inference!")
elif p_t < 0.05 and non_literal_errors.mean() < literal_errors.mean():
    print("\n❌ HYPOTHESIS REJECTED: BERT is actually BETTER at predicting non-literal sentences. We need to investigate why.")
else:
    print("\n❌ NULL HYPOTHESIS: No statistically significant difference. The decoding error is the same regardless of pragmatics.")


# ==========================================
# PART 2: VISUALIZATIONS
# ==========================================
print("\nGenerating scientific plots...")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Plot 1: Scatter plot with regression line
plt.figure(figsize=(9, 6))
# Add a slight jitter to the x-axis so the literal '0.0' scores don't form a single dense black block
sns.regplot(
    x='Ambiguity_Score', 
    y='fMRI_Decoding_Error', 
    data=df_clean, 
    x_jitter=0.02,
    scatter_kws={'alpha': 0.4, 'color': 'steelblue', 's': 30}, 
    line_kws={'color': 'darkred', 'linewidth': 2}
)
plt.title('Pragmatic Ambiguity vs. BERT fMRI Decoding Error', fontsize=14, pad=15)
plt.xlabel('RSA Ambiguity Score (0.0 = Literal, 1.0 = Highly Ambiguous)', fontsize=12)
plt.ylabel('Mean Voxel Decoding Residual (Error)', fontsize=12)
plt.savefig('phase4_correlation_scatter.png', bbox_inches='tight', dpi=300)
plt.close()

# Plot 2: Boxplot comparing Categories
plt.figure(figsize=(10, 6))
order = ['Literal', 'Scalar Implicature', 'Metaphor', 'Irony']
sns.boxplot(
    x='Pragmatic_Category', 
    y='fMRI_Decoding_Error', 
    data=df_clean, 
    palette="Set2", 
    order=order,
    showfliers=False # Hide extreme outliers for a cleaner view of the interquartile range
)
# Add individual points on top
sns.stripplot(
    x='Pragmatic_Category', 
    y='fMRI_Decoding_Error', 
    data=df_clean, 
    color=".25", 
    size=4, 
    alpha=0.5, 
    order=order, 
    jitter=True
)
plt.title('Brain Decoding Errors Across Linguistic Phenomena', fontsize=14, pad=15)
plt.xlabel('Pragmatic Category', fontsize=12)
plt.ylabel('Decoding Residual (Error)', fontsize=12)
plt.savefig('phase4_category_boxplot.png', bbox_inches='tight', dpi=300)
plt.close()

print("Saved 'phase4_correlation_scatter.png' and 'phase4_category_boxplot.png'.")