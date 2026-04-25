import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data generated in Phase 1
df = pd.read_csv('results/annotated_fmri_stimuli.csv')

# Set visual style
sns.set_theme(style="whitegrid")

# --- Plot 1: Bar Chart of Pragmatic Categories ---
plt.figure(figsize=(10, 6))
category_counts = df['Pragmatic_Category'].value_counts()
sns.barplot(x=category_counts.index, y=category_counts.values, palette="viridis")
plt.title('Distribution of Pragmatic Categories in fMRI Stimuli', fontsize=14, pad=15)
plt.ylabel('Number of Sentences', fontsize=12)
plt.xlabel('Pragmatic Category', fontsize=12)

# Add value labels on top of bars
for i, v in enumerate(category_counts.values):
    plt.text(i, v + 5, str(v), ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.savefig('phase1_category_distribution.png', bbox_inches='tight', dpi=300)
plt.close()

# --- Plot 2: Box & Strip Plot of Ambiguity Scores ---
plt.figure(figsize=(10, 6))
order = ['Literal', 'Scalar Implicature', 'Metaphor', 'Irony']
sns.boxplot(x='Pragmatic_Category', y='Ambiguity_Score', data=df, palette="Set2", order=order, showfliers=False)
# Add individual data points on top of the box plot
sns.stripplot(x='Pragmatic_Category', y='Ambiguity_Score', data=df, color=".25", size=5, alpha=0.5, order=order, jitter=True)
plt.title('Variance of Ambiguity Scores across Categories', fontsize=14, pad=15)
plt.ylabel('RSA Ambiguity Score (0.0 - 1.0)', fontsize=12)
plt.xlabel('Pragmatic Category', fontsize=12)
plt.savefig('phase1_ambiguity_variance.png', bbox_inches='tight', dpi=300)
plt.close()

# --- Plot 3: Histogram of Non-Literal Scores ---
plt.figure(figsize=(8, 5))
non_literal = df[df['Pragmatic_Category'] != 'Literal']
sns.histplot(non_literal['Ambiguity_Score'], bins=8, kde=True, color='coral', edgecolor='black')
plt.title('Density of Non-Literal Ambiguity Scores', fontsize=14, pad=15)
plt.xlabel('Ambiguity Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.savefig('phase1_score_density.png', bbox_inches='tight', dpi=300)
plt.close()

print("Saved all 3 visualization PNGs to your directory!")