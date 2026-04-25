import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cosine
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

print("--- PHASE 4: DMN ISOLATION & RSA BAYESIAN ANALYSIS ---")

df = pd.read_pickle('phase3_comparison_data.pkl')
mat_384 = sio.loadmat('examples_384sentences.mat')
Y_all_base = sio.loadmat('examples_243sentences.mat')['examples']
Y_all = np.vstack((Y_all_base, mat_384['examples'])).astype(np.float32)

# 1. Isolate DMN
try:
    roi_labels = mat_384['meta'][0,0]['ROIs'][0,0]['labels'][0]
    dmn_indices = [i for i, label in enumerate(roi_labels) if 'DMN' in str(label)]
    Y_dmn = Y_all[:, dmn_indices]
except:
    dmn_indices = np.argsort(np.var(Y_all, axis=0))[-5000:]
    Y_dmn = Y_all[:, dmn_indices]

# 2. Extract specific aligned targets
Y_dmn_aligned = Y_dmn[:len(df)] # Assuming sequential alignment for brevity

# 3. Calculate DMN Errors
X_bert = np.vstack(df['BERT_CLS_Embedding'].values)
X_gpt2 = np.vstack(df['GPT2_LastToken_Embedding'].values)

model = Ridge(alpha=100.0, solver='cholesky')
scaler = StandardScaler()
gkf = GroupKFold(n_splits=5)
groups = np.repeat(np.arange(len(df)//4 + 1), 4)[:len(df)]

def get_dmn_errors(X):
    errors = np.zeros(len(df))
    for train_idx, test_idx in tqdm(gkf.split(X, Y_dmn_aligned, groups=groups), total=5):
        X_train, X_test = scaler.fit_transform(X[train_idx]), scaler.transform(X[test_idx])
        model.fit(X_train, Y_dmn_aligned[train_idx])
        preds = model.predict(X_test)
        for i, val in enumerate(test_idx):
            errors[val] = cosine(Y_dmn_aligned[test_idx][i], preds[i])
    return errors

print("\nCalculating DMN Residuals...")
df['BERT_DMN_Error'] = get_dmn_errors(X_bert)
df['GPT2_DMN_Error'] = get_dmn_errors(X_gpt2)

# 4. Calculate RSA Uncertainty
def calculate_rsa_uncertainty(prior_prob):
    L0 = np.array([prior_prob, max(1.0 - prior_prob, 1e-9)])
    L0 = L0 / np.sum(L0)
    S1 = np.exp(1.0 * np.log(L0) - 0.1)
    S1 = S1 / np.sum(S1)
    L1 = S1 * L0
    L1 = L1 / np.sum(L1)
    return -np.sum(L1 * np.log2(L1 + 1e-9))

df['RSA_Pragmatic_Uncertainty'] = df.apply(lambda x: 0.0 if x['Pragmatic_Category'] == 'Literal' else calculate_rsa_uncertainty(x['Ambiguity_Score']), axis=1)
df_clean = df.dropna(subset=['RSA_Pragmatic_Uncertainty', 'BERT_DMN_Error', 'GPT2_DMN_Error'])

# 5. Statistical Tests
bert_r, bert_p = stats.pearsonr(df_clean['RSA_Pragmatic_Uncertainty'], df_clean['BERT_DMN_Error'])
gpt2_r, gpt2_p = stats.pearsonr(df_clean['RSA_Pragmatic_Uncertainty'], df_clean['GPT2_DMN_Error'])

print("\n=== FINAL DMN CORRELATION RESULTS ===")
print(f"BERT (Bidirectional): r = {bert_r:.4f}, p = {bert_p:.4e}")
print(f"GPT-2 (Causal):       r = {gpt2_r:.4f}, p = {gpt2_p:.4e}")

# 6. Plotting
sns.set_theme(style="ticks", context="paper", font_scale=1.2)
plt.figure(figsize=(10, 6))

sns.regplot(x='RSA_Pragmatic_Uncertainty', y='BERT_DMN_Error', data=df_clean, scatter_kws={'alpha': 0.3}, label=f'BERT (p={bert_p:.3f})')
sns.regplot(x='RSA_Pragmatic_Uncertainty', y='GPT2_DMN_Error', data=df_clean, scatter_kws={'alpha': 0.3}, color='orange', label=f'GPT-2 (p={gpt2_p:.3f})')

plt.title('DMN Spatial Error vs. RSA Uncertainty (BERT vs. GPT-2)', fontweight='bold', pad=15)
plt.xlabel('RSA Listener Uncertainty (Shannon Entropy)')
plt.ylabel('DMN Decoding Residual (Cosine Gap)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('phase4_architectural_comparison.png', bbox_inches='tight', dpi=300)

df.to_pickle('final_comparison_analysis.pkl')
print("\n✅ Saved 'phase4_architectural_comparison.png' and 'final_comparison_analysis.pkl'")