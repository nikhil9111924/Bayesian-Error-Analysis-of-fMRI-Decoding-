import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import GPT2Tokenizer, GPT2Model
import os

print("--- PHASE 5: GPT-2 CAUSAL ATTENTION DYNAMICS ---")

# 1. Load Coded Data
try:
    df_coded = pd.read_csv('phase5_manual_coding_sheet_filled.csv')
    pragmatic_df = df_coded[df_coded['Pragmatic_Category'] != 'Literal'].copy().head(3)
except FileNotFoundError:
    print("❌ ERROR: Coding sheet not found.")
    exit()

# 2. Initialize GPT-2
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2Model.from_pretrained('gpt2', output_attentions=True)
model.eval()

os.makedirs("gpt2_attention_maps", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper")

# 3. Extract and Map
for index, row in pragmatic_df.iterrows():
    sentence = row['Sentence']
    focal_word = str(row['Human_Focal_Word']).lower()
    
    inputs = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract final layer attention
    # Shape: (batch, heads, seq_len, seq_len)
    final_layer_attention = outputs.attentions[-1]
    
    # Average across all 12 heads
    mean_attention = torch.mean(final_layer_attention, dim=1).squeeze(0).numpy()
    
    # For a causal model, the sentence representation relies heavily on the last token.
    # We look at how much the LAST token attends to all PREVIOUS tokens.
    last_token_attention = mean_attention[-1, :]
    
    # Plotting
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=tokens, y=last_token_attention, palette="flare")
    
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.title(f"GPT-2 (Causal) Last-Token Attention\n\"{sentence}\"", pad=20, fontsize=12)
    plt.ylabel("Attention Weight", fontsize=12)
    
    # Highlight the human focal point
    for i, token in enumerate(tokens):
        clean_token = token.replace("Ġ", "").lower() # GPT-2 uses Ġ for spaces
        if focal_word in clean_token and focal_word != "":
            ax.patches[i].set_facecolor('darkred')
            plt.text(i, last_token_attention[i], 'Human\nFocus', color='darkred', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    safe_filename = "".join([c for c in sentence[:15] if c.isalpha()])
    plot_path = f"gpt2_attention_maps/GPT2_{safe_filename}.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"✅ Saved causal attention map to: {plot_path}")

print("\n🎉 Architecture extension complete! Check 'phase4_architectural_comparison.png'.")