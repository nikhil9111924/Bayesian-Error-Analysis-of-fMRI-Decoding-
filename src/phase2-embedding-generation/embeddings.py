import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
import pickle
import time

# ==========================================
# 1. LOAD DATASET & INITIALIZE BERT
# ==========================================
print("Loading dataset and BERT model...")
df = pd.read_csv('annotated_fmri_stimuli.csv')
sentences = df['Sentence'].tolist()

# We use bert-base-uncased as the standard baseline for semantic representation
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)

# Put the model in evaluation mode (turns off dropout layers for deterministic outputs)
model.eval()

# ==========================================
# 2. EXTRACT EMBEDDINGS
# ==========================================
cls_embeddings = []
pooled_embeddings = []

print(f"Extracting embeddings for {len(sentences)} sentences...")
start_time = time.time()

# We use torch.no_grad() because we are strictly inferencing, not training. 
# This drastically reduces memory consumption and speeds up the process.
with torch.no_grad(): 
    for i, sentence in enumerate(sentences):
        # Print progress every 50 sentences
        if i % 50 == 0:
            print(f"Processing sentence {i}/{len(sentences)}...")
            
        # Tokenize the sentence (padding and truncation ensure consistent tensor sizes)
        inputs = tokenizer(sentence, return_tensors='pt', padding=True, truncation=True)
        
        # Pass the inputs through BERT
        outputs = model(**inputs)
        
        # The last hidden state contains the embeddings for all tokens in the sentence
        # Shape: (batch_size, sequence_length, hidden_size)
        last_hidden_state = outputs.last_hidden_state
        
        # 1. Extract the [CLS] token (the very first token at index 0)
        cls_emb = last_hidden_state[0, 0, :].numpy()
        cls_embeddings.append(cls_emb)
        
        # 2. Mean Pooling: Average the embeddings of all tokens in the sequence
        pooled_emb = last_hidden_state.mean(dim=1).squeeze().numpy()
        pooled_embeddings.append(pooled_emb)

# ==========================================
# 3. SAVE REPRESENTATIONS
# ==========================================
print("Saving embeddings to disk...")
with open('bert_cls_embeddings.pkl', 'wb') as f:
    pickle.dump(cls_embeddings, f)
    
with open('bert_pooled_embeddings.pkl', 'wb') as f:
    pickle.dump(pooled_embeddings, f)

end_time = time.time()
print(f"Phase 2 complete! Execution time: {round(end_time - start_time, 2)} seconds.")
print("Saved 'bert_cls_embeddings.pkl' and 'bert_pooled_embeddings.pkl'.")