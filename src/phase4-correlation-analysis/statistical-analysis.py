import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

print("--- PHASE 4C: STATISTICAL CORRELATION ANALYSIS ---")

df = pd.read_pickle('final_rsa_analysis_data.pkl')
df_clean = df.dropna(subset=['RSA_Pragmatic_Uncertainty', 'DMN_Residual_Error'])

# 1. Checklist Objective: Pearson Correlation
pearson_corr, p_value = stats.pearsonr(
    df_clean['RSA_Pragmatic_Uncertainty'], 
    df_clean['DMN_Residual_Error']
)

print("\n=== FINAL CHECKLIST RESULTS ===")
print(f"Target Network: Default Mode Network (DMN)")
print(f"Independent Variable: RSA Pragmatic Uncertainty (L1 Entropy)")
print(f"Dependent Variable: Spatial Decoding Residual (Cosine Gap)")
print("-" * 30)
print(f"Pearson Correlation (r): {pearson_corr:.4f}")
print(f"P-Value:                 {p_value:.4e}")
print("-" * 30)

if p_value < 0.05:
    print("Conclusion: There is a statistically significant correlation between pragmatic uncertainty and DMN error rates.")
else:
    print("Conclusion: No statistically significant correlation found in the DMN.")

# 2. Visualizing the Checklist Variables
sns.set_theme(style="ticks", context="paper", font_scale=1.2)

plt.figure(figsize=(8, 6))
sns.regplot(
    x='RSA_Pragmatic_Uncertainty', 
    y='DMN_Residual_Error', 
    data=df_clean,
    scatter_kws={'alpha': 0.5, 'color': '#2c3e50', 'edgecolor': 'w', 's': 50}, 
    line_kws={'color': '#e74c3c', 'linewidth': 2.5}
)

plt.title('DMN Spatial Error vs. RSA Pragmatic Uncertainty', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('RSA Listener Uncertainty (Shannon Entropy)', fontsize=12)
plt.ylabel('DMN Decoding Residual (Error Gap)', fontsize=12)

# Add correlation text to plot
plt.text(
    0.05, 0.95, 
    f"Pearson r = {pearson_corr:.3f}\np = {p_value:.3e}", 
    transform=plt.gca().transAxes, 
    fontsize=12, 
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('phase4_final_checklist_correlation.png', bbox_inches='tight', dpi=300)
print("\nGenerated 'phase4_final_checklist_correlation.png'.")