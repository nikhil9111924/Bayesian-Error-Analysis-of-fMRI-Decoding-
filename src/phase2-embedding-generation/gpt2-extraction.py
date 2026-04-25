import pandas as pd
import numpy as np
import torch
from transformers import GPT2Tokenizer, GPT2Model
from tqdm import tqdm

print("--- PHASE 2B: CAUSAL LM EMBEDDING EXTRACTION ---")

# 1. Load the original dataset
df = pd.read_pickle('final_analysis_data.pkl') 
# Or whichever base dataframe holds your sentences

# 2. Initialize GPT-2
print("Loading GPT-2 model and tokenizer...")
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token # GPT-2 requires a defined pad token
model = GPT2Model.from_pretrained('gpt2')
model.eval()

gpt2_embeddings = []

# 3. Extract the Last-Token Embeddings
print("Extracting causal representations...")
for sentence in tqdm(df['Sentence']):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract the last hidden state
    # Shape: (batch_size, sequence_length, hidden_size)
    last_hidden_state = outputs.last_hidden_state
    
    # We take the embedding of the *last token* in the sequence [-1]
    # This token has been causally forced to attend to the entire sentence
    sentence_embedding = last_hidden_state[0, -1, :].numpy()
    gpt2_embeddings.append(sentence_embedding)

# 4. Save to DataFrame
df['GPT2_LastToken_Embedding'] = gpt2_embeddings
df.to_pickle('structured_fmri_data_with_gpt2.pkl')

print("✅ Added 768-dimensional GPT-2 causal embeddings to the dataset.")