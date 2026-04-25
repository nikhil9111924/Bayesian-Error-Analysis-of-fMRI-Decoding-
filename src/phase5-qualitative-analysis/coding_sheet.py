import pandas as pd
import numpy as np

print("--- PHASE 5A: ISOLATING HIGH-ERROR STIMULI ---")

# 1. Load the finalized Phase 4 dataset
try:
    df = pd.read_pickle('final_rsa_analysis_data.pkl')
except FileNotFoundError:
    print("❌ ERROR: 'final_rsa_analysis_data.pkl' not found.")
    exit()

# 2. Calculate the 85th percentile threshold (Top 15% highest errors)
threshold = np.percentile(df['DMN_Residual_Error'].dropna(), 85)
print(f"Top 15% Error Threshold (Cosine Distance): > {threshold:.4f}")

# 3. Filter for the hardest-to-decode sentences
high_error_df = df[df['DMN_Residual_Error'] >= threshold].copy()

# Sort them from worst to "least worst"
high_error_df = high_error_df.sort_values(by='DMN_Residual_Error', ascending=False)
print(f"Isolated {len(high_error_df)} high-error sentences.")

# 4. Create the Manual Coding Columns
# We explicitly add 'Context_Dependency_Flag' to capture the professor's feedback
coding_columns = [
    'Sentence', 
    'Pragmatic_Category', # The original LLM category
    'DMN_Residual_Error', 
    'RSA_Pragmatic_Uncertainty',
    'Manual_Subcategory', # To specify: indirect request, irony, scalar implicature, metaphor
    'Context_Dependency_Flag', # 1 if the error stems from BERT missing real-world context, 0 otherwise
    'Human_Focal_Word', # The word a human focuses on to understand the pragmatics
    'Coding_Notes' # Any qualitative observations
]

# Create a clean DataFrame for the CSV
coding_sheet = high_error_df[coding_columns[:4]].copy()
coding_sheet['Manual_Subcategory'] = ""
coding_sheet['Context_Dependency_Flag'] = ""
coding_sheet['Human_Focal_Word'] = ""
coding_sheet['Coding_Notes'] = ""

# 5. Export to CSV
output_file = 'phase5_manual_coding_sheet.csv'
coding_sheet.to_csv(output_file, index=False)
print(f"✅ Generated coding sheet: '{output_file}'")
print("Action Required: Open the CSV, complete the manual coding, and save it before running Phase 5B.")