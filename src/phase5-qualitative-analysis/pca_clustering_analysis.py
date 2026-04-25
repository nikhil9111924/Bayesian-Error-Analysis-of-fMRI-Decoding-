import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

print("--- PHASE 5D: ERROR SUBSPACE CLUSTERING (EXPANDED) ---")

# 1. Load the full analysis dataset
try:
    df_full = pd.read_pickle('final_rsa_analysis_data.pkl')
except FileNotFoundError:
    print("❌ ERROR: 'final_rsa_analysis_data.pkl' not found.")
    exit()

# 2. Isolate ALL non-literal sentences for a richer subspace analysis
# This gives us all ~57 pragmatic sentences instead of just 5.
pragmatic_df = df_full[df_full['Pragmatic_Category'] != 'Literal'].copy()

print(f"Analyzing the topological subspace of {len(pragmatic_df)} non-literal sentences...")

# 3. Extract Embeddings and Run PCA
# PCA reduces the 768-dimensional BERT vectors down to 2 dimensions for visual plotting
X_embeddings = np.vstack(pragmatic_df['BERT_CLS_Embedding'].values)

pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_embeddings)

pragmatic_df['PCA_1'] = principal_components[:, 0]
pragmatic_df['PCA_2'] = principal_components[:, 1]

# 4. Plot the Failure Subspace
sns.set_theme(style="ticks", context="paper", font_scale=1.2)
plt.figure(figsize=(10, 8))

# We use 'size' to dynamically scale the dots based on how badly BERT failed to decode them
scatter = sns.scatterplot(
    x='PCA_1', 
    y='PCA_2', 
    hue='Pragmatic_Category', 
    style='Pragmatic_Category',
    size='DMN_Residual_Error', 
    sizes=(50, 400), # Min and max dot sizes
    data=pragmatic_df, 
    palette='Set1',
    alpha=0.8
)

plt.title('PCA of BERT Embeddings for Pragmatic Sentences\n(Dot Size = DMN Decoding Error)', fontweight='bold', pad=15)
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)')

# Clean up the legend so it doesn't overlap the data
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.grid(True, linestyle='--', alpha=0.5)

plt.savefig('phase5_error_subspace_pca_expanded.png', bbox_inches='tight', dpi=300)
plt.close()

print("✅ Generated expanded PCA clustering plot: 'phase5_error_subspace_pca_expanded.png'")