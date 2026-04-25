import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import BertTokenizer, BertModel
import os

print("--- PHASE 5C: CROSS-LAYER PRAGMATIC ATTENTION DYNAMICS ---")

# 1. Load Data and Filter for Non-Literal High Errors
df = pd.read_csv('phase5_manual_coding_sheet_filled.csv')
pragmatic_df = df[df['Pragmatic_Category'] != 'Literal'].copy()
pragmatic_df = pragmatic_df.sort_values(by='DMN_Residual_Error', ascending=False).head(3)

if len(pragmatic_df) == 0:
    print("No non-literal errors found in the subset. Adjust Phase 5A threshold.")
    exit()

# 2. Initialize Model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased', output_attentions=True)
model.eval()

os.makedirs("attention_dynamics", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper")

# 3. Extract and Compare Early vs. Late Layers
for index, row in pragmatic_df.iterrows():
    sentence = row['Sentence']
    category = row['Pragmatic_Category']
    focal_word = str(row['Human_Focal_Word']).lower()
    
    inputs = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract Layer 1 (Early/Syntax) and Layer 12 (Late/Context)
    early_attention = torch.mean(outputs.attentions[0], dim=1).squeeze(0).numpy()[0, :]
    late_attention = torch.mean(outputs.attentions[11], dim=1).squeeze(0).numpy()[0, :]
    
    # Plotting
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    sns.barplot(x=tokens, y=early_attention, palette="Blues", ax=axes[0])
    axes[0].set_title(f"Layer 1 (Syntax Focus) - {category}", fontsize=12)
    
    sns.barplot(x=tokens, y=late_attention, palette="Reds", ax=axes[1])
    axes[1].set_title(f"Layer 12 (Context Focus) - {category}", fontsize=12)
    
    # Highlight focal word
    for ax in axes:
        for i, token in enumerate(tokens):
            if focal_word in token.replace("##", "") and focal_word != "":
                ax.patches[i].set_edgecolor('black')
                ax.patches[i].set_linewidth(2)
                
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    safe_filename = "".join([c for c in sentence[:15] if c.isalpha()])
    plt.savefig(f"attention_dynamics/{safe_filename}_dynamics.png", dpi=300)
    plt.close()

print(f"Generated {len(pragmatic_df)} cross-layer attention plots in 'attention_dynamics/'")