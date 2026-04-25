import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cosine
import time
import gc
from tqdm import tqdm

print("1. Loading structured BERT dataset...")
df_bert = pd.read_pickle('structured_fmri_data.pkl')
df_bert['clean_sentence'] = df_bert['Sentence'].str.strip().str.lower()

# ==========================================
# 2. ALIGNMENT & EXTRACTION
# ==========================================
print("2. Loading and aligning massive fMRI matrices...")

def extract_strings(mat_array):
    extracted = []
    for item in mat_array.flatten():
        if isinstance(item, np.ndarray) and item.size > 0:
            extracted.append(str(item[0]))
        else:
            extracted.append(str(item))
    return extracted

mat_243 = sio.loadmat('examples_243sentences.mat')
y_243 = mat_243['examples']
s_243 = extract_strings(mat_243['keySentences'])
g_243 = mat_243['labelsPassageForEachSentence'].flatten()

mat_384 = sio.loadmat('examples_384sentences.mat')
y_384 = mat_384['examples']
s_384 = extract_strings(mat_384['keySentences'])
g_384 = mat_384['labelsPassageForEachSentence'].flatten() + 100 

Y_all = np.vstack((y_243, y_384)).astype(np.float32)
sentences_all = [s.strip().lower() for s in s_243 + s_384]
groups_all = np.concatenate((g_243, g_384))

del mat_243, mat_384, y_243, y_384
gc.collect()

df_fmri = pd.DataFrame({
    'clean_sentence': sentences_all,
    'fmri_index': np.arange(len(sentences_all)),
    'group_id': groups_all
})

df_aligned = pd.merge(df_fmri, df_bert, on='clean_sentence', how='inner')

X_aligned = np.vstack(df_aligned['BERT_CLS_Embedding'].values)
Y_aligned = Y_all[df_aligned['fmri_index'].values]
groups_aligned = df_aligned['group_id'].values

print(f"✅ Alignment successful! Found {len(df_aligned)} matching sentences.")

# ==========================================
# 3. UNSUPERVISED FEATURE SELECTION
# ==========================================
print("\n3. Isolating active brain regions (Variance Selection)...")
# Calculate variance for all 201,011 voxels across all sentences
voxel_variances = np.var(Y_aligned, axis=0)
# Select the indices of the 10,000 voxels with the highest biological variance
top_10k_voxels = np.argsort(voxel_variances)[-10000:]

# Slice the Y matrix to only include these active regions
Y_active = Y_aligned[:, top_10k_voxels]

# ==========================================
# 4. RIDGE REGRESSION & GROUP K-FOLD
# ==========================================
print(f"4. Initializing Ridge Regression on {Y_active.shape[1]} active voxels...")
model = Ridge(alpha=100.0, solver='cholesky') # Increased alpha to heavily regularize fMRI noise
gkf = GroupKFold(n_splits=5)
scaler = StandardScaler()

sentence_errors = np.zeros(len(df_aligned))

for train_idx, test_idx in tqdm(gkf.split(X_aligned, Y_active, groups=groups_aligned), total=5, desc="Training Decoder"):
    # Apply Standard Scaling strictly inside the fold to prevent data leakage
    X_train = scaler.fit_transform(X_aligned[train_idx])
    X_test = scaler.transform(X_aligned[test_idx])
    
    Y_train, Y_test = Y_active[train_idx], Y_active[test_idx]
    
    model.fit(X_train, Y_train)
    test_preds = model.predict(X_test)
    
    # Calculate Cosine Distance Error for each sentence in the test fold
    # Cosine distance ranges from 0 (perfect match) to 2 (perfect opposites)
    for i, test_val in enumerate(test_idx):
        dist = cosine(Y_test[i], test_preds[i])
        sentence_errors[test_val] = dist

# ==========================================
# 5. SAVE VALIDATED DATASET
# ==========================================
print("\n5. Finalizing structured master dataset...")
df_aligned['fMRI_Decoding_Error'] = sentence_errors

df_aligned = df_aligned.drop(columns=['clean_sentence', 'fmri_index', 'group_id'])

output_file = 'final_analysis_data.pkl'
df_aligned.to_pickle(output_file)

print(f"🎉 Phase 3 Complete! Saved properly scaled and evaluated dataset to '{output_file}'.")