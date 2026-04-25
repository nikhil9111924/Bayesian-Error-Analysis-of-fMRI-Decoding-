import pandas as pd
import pickle

print("Loading Phase 1 annotations and Phase 2 embeddings...")

# 1. Load the original annotated data
df = pd.read_csv('annotated_fmri_stimuli.csv')

# 2. Load the raw embeddings we just generated
with open('bert_cls_embeddings.pkl', 'rb') as f:
    cls_embeddings = pickle.load(f)
    
with open('bert_pooled_embeddings.pkl', 'rb') as f:
    pooled_embeddings = pickle.load(f)

# 3. Verify lengths match to ensure data integrity
if len(df) == len(cls_embeddings) == len(pooled_embeddings):
    print("✅ Data lengths match perfectly (627 rows).")
else:
    print("❌ ERROR: Mismatch in data lengths!")
    exit()

# 4. Bind the embeddings to the DataFrame
# We store the numpy arrays directly inside the Pandas columns
df['BERT_CLS_Embedding'] = cls_embeddings
df['BERT_Pooled_Embedding'] = pooled_embeddings

# 5. Save the unified tabular dataset
output_file = 'structured_fmri_data.pkl'
df.to_pickle(output_file)

print(f"\nSuccess! Unified dataset saved as '{output_file}'.")
print("\nHere is a preview of your structured tabular data:")
print(df[['Sentence', 'Pragmatic_Category', 'Ambiguity_Score']].head(3))
print(f"\nColumns available: {list(df.columns)}")