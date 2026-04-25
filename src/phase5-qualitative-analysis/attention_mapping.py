import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import BertTokenizer, BertModel
import os

print("--- PHASE 5B: ATTENTION WEIGHT MAPPING ---")

# 1. Load the Manually Coded Sheet
try:
    df_coded = pd.read_csv('phase5_manual_coding_sheet_filled.csv')
    # Filter to only run visualizations on the absolute worst 5 sentences to avoid clutter
    top_5_errors = df_coded.head(5).copy()
except FileNotFoundError:
    print("❌ ERROR: Coding sheet not found. Run Phase 5A first.")
    exit()

# 2. Initialize BERT with output_attentions=True
print("Loading BERT model and tokenizer...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased', output_attentions=True)
model.eval()

# Create a directory to save the plots
os.makedirs("attention_maps", exist_ok=True)

# 3. Extract Attention and Generate Maps
print("Generating Attention Heatmaps...")
sns.set_theme(style="whitegrid", context="paper")

for index, row in top_5_errors.iterrows():
    sentence = row['Sentence']
    human_focal_word = str(row['Human_Focal_Word']).lower()
    error_score = row['DMN_Residual_Error']
    context_flag = row['Context_Dependency_Flag']
    
    # Tokenize
    inputs = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)
    
    # outputs.attentions is a tuple of 12 layers. We want the final layer [-1].
    # Shape: (batch_size, num_heads, sequence_length, sequence_length)
    final_layer_attention = outputs.attentions[-1]
    
    # Average the attention across all 12 heads in the final layer
    mean_attention = torch.mean(final_layer_attention, dim=1).squeeze(0).numpy()
    
    # We specifically look at how much the [CLS] token (the sentence representation) 
    # attends to every other word in the sequence.
    cls_attention = mean_attention[0, :]
    
    # 4. Plotting
    plt.figure(figsize=(10, 5))
    
    # Create a barplot of the attention weights
    ax = sns.barplot(x=tokens, y=cls_attention, palette="mako")
    
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.title(f"BERT [CLS] Attention Weights (DMN Error: {error_score:.2f})", pad=20, fontsize=14)
    plt.ylabel("Attention Weight", fontsize=12)
    
    # Highlight the human focal point from the manual coding
    for i, token in enumerate(tokens):
        clean_token = token.replace("##", "")
        if human_focal_word in clean_token and human_focal_word != "":
            ax.patches[i].set_facecolor('darkred')
            plt.text(i, cls_attention[i], 'Human\nFocus', color='darkred', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add a context flag warning if applicable
    if str(context_flag).strip() == '1':
        plt.text(0.02, 0.85, "⚠️ Contextual Error: BERT lacks necessary world-knowledge", 
                 transform=ax.transAxes, color='darkorange', fontsize=11, fontweight='bold',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='darkorange'))

    plt.tight_layout()
    
    # Save Plot
    safe_filename = "".join([c for c in sentence[:20] if c.isalpha() or c.isdigit()]).rstrip()
    plot_path = f"attention_maps/Rank{index+1}_{safe_filename}.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Saved heatmap for: '{sentence[:40]}...' -> {plot_path}")

print("\n🎉 Phase 5 Complete! Check the 'attention_maps' folder for the visual comparisons.")