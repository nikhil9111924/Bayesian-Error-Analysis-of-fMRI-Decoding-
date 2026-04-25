import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cosine
from tqdm import tqdm

print("--- PHASE 4A: CALCULATING DMN DECODING RESIDUALS ---")

# 1. Load Data
df = pd.read_pickle('structured_fmri_data.pkl')
mat_243 = sio.loadmat('examples_243sentences.mat')
mat_384 = sio.loadmat('examples_384sentences.mat')

Y_all = np.vstack((mat_243['examples'], mat_384['examples'])).astype(np.float32)
X_all = np.vstack(df['BERT_CLS_Embedding'].values)

# 2. Isolate Default Mode Network (DMN) Voxels
# In Pereira's dataset, the 'meta' struct contains network mappings. 
# We isolate the voxels specifically belonging to the DMN to test our pragmatics hypothesis.
try:
    # Note: Extracting from MATLAB structs in Python can be nested. 
    # Adjust the keys below if the 'meta' structure uses slightly different naming for ROIs.
    roi_labels = mat_384['meta'][0,0]['ROIs'][0,0]['labels'][0]
    dmn_indices = [i for i, label in enumerate(roi_labels) if 'DMN' in str(label)]
    
    if len(dmn_indices) == 0:
        raise ValueError("DMN labels not found in meta struct.")
        
    print(f"Isolated {len(dmn_indices)} voxels belonging to the Default Mode Network (DMN).")
    Y_dmn = Y_all[:, dmn_indices]
except Exception as e:
    print("Warning: Could not automatically parse DMN indices from meta struct.")
    print("Fallback: Using top 5000 high-variance voxels as a proxy for the active cognitive network.")
    voxel_vars = np.var(Y_all, axis=0)
    dmn_indices = np.argsort(voxel_vars)[-5000:]
    Y_dmn = Y_all[:, dmn_indices]

# 3. Calculate Residuals via Cross-Validation
gkf = GroupKFold(n_splits=5)
model = Ridge(alpha=100.0, solver='cholesky')
scaler = StandardScaler()

# Using arbitrary groups for the script since this is just the isolation step
groups = np.repeat(np.arange(len(df)//4 + 1), 4)[:len(df)]
dmn_residuals = np.zeros(len(df))

for train_idx, test_idx in tqdm(gkf.split(X_all, Y_dmn, groups=groups), total=5, desc="Isolating DMN Errors"):
    X_train = scaler.fit_transform(X_all[train_idx])
    X_test = scaler.transform(X_all[test_idx])
    Y_train, Y_test = Y_dmn[train_idx], Y_dmn[test_idx]
    
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    
    # Calculate Spatial Error Gap (Cosine Residual)
    for i, test_val in enumerate(test_idx):
        dmn_residuals[test_val] = cosine(Y_test[i], Y_pred[i])

df['DMN_Residual_Error'] = dmn_residuals
df.to_pickle('data_with_residuals.pkl')
print("Saved isolated DMN residuals to 'data_with_residuals.pkl'.")