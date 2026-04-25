import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cosine
import gc
from tqdm import tqdm

print("--- PHASE 3: BERT vs. GPT-2 WHOLE-BRAIN DECODING ---")

# 1. Load the GPT-2 updated dataset
df = pd.read_pickle('structured_fmri_data_with_gpt2.pkl')
df['clean_sentence'] = df['Sentence'].str.strip().str.lower()

# 2. Extract and Align fMRI Data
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

df_fmri = pd.DataFrame({'clean_sentence': sentences_all, 'fmri_index': np.arange(len(sentences_all)), 'group_id': groups_all})
df_aligned = pd.merge(df_fmri, df, on='clean_sentence', how='inner')

# Extract Feature Matrices
X_bert = np.vstack(df_aligned['BERT_CLS_Embedding'].values)
X_gpt2 = np.vstack(df_aligned['GPT2_LastToken_Embedding'].values)
Y_aligned = Y_all[df_aligned['fmri_index'].values]
groups_aligned = df_aligned['group_id'].values

# 3. Unsupervised Feature Selection
print("\nIsolating active brain regions (Top 10k Variance Voxels)...")
voxel_variances = np.var(Y_aligned, axis=0)
top_10k_voxels = np.argsort(voxel_variances)[-10000:]
Y_active = Y_aligned[:, top_10k_voxels]

# 4. Cross-Validated Decoding Function
def decode_model(X_features, Y_targets, groups, desc):
    model = Ridge(alpha=100.0, solver='cholesky')
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    errors = np.zeros(len(df_aligned))
    
    for train_idx, test_idx in tqdm(gkf.split(X_features, Y_targets, groups=groups), total=5, desc=desc):
        X_train = scaler.fit_transform(X_features[train_idx])
        X_test = scaler.transform(X_features[test_idx])
        Y_train, Y_test = Y_targets[train_idx], Y_targets[test_idx]
        
        model.fit(X_train, Y_train)
        Y_pred = model.predict(X_test)
        
        for i, test_val in enumerate(test_idx):
            errors[test_val] = cosine(Y_test[i], Y_pred[i])
    return errors

# 5. Run Decoders
print("\nTraining BERT Decoder...")
df_aligned['BERT_WholeBrain_Error'] = decode_model(X_bert, Y_active, groups_aligned, "BERT")

print("\nTraining GPT-2 Decoder...")
df_aligned['GPT2_WholeBrain_Error'] = decode_model(X_gpt2, Y_active, groups_aligned, "GPT-2")

df_aligned = df_aligned.drop(columns=['clean_sentence', 'fmri_index', 'group_id'])
df_aligned.to_pickle('phase3_comparison_data.pkl')
print("\n✅ Saved whole-brain errors to 'phase3_comparison_data.pkl'")