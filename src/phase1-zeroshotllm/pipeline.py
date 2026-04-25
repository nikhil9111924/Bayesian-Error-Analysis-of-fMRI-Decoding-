import pandas as pd
import json
import time
from openai import OpenAI

# ==========================================
# PART 1: EXTRACT AND CONCATENATE STIMULI
# ==========================================
file_243 = 'stimuli_243sentences.txt'
file_384 = 'stimuli_384sentences.txt'

# Read files and clean whitespace
with open(file_243, 'r') as f1, open(file_384, 'r') as f2:
    sentences_243 = [line.strip() for line in f1.readlines() if line.strip()]
    sentences_384 = [line.strip() for line in f2.readlines() if line.strip()]

# Combine and load into DataFrame
all_sentences = sentences_243 + sentences_384
df_stimuli = pd.DataFrame(all_sentences, columns=['Sentence'])
print(f"Total sentences extracted: {len(df_stimuli)}")

# ==========================================
# PART 2: ZERO-SHOT LLM PIPELINE
# ==========================================
categories = []
ambiguity_scores = []
reasonings = []

# Initialize the Groq client via the OpenAI library
client = OpenAI(
    api_key="GROQ_API_KEY", # <-- PASTE YOUR GROQ API KEY HERE
    base_url="https://api.groq.com/openai/v1"
)

system_prompt_template = """
You are an expert in computational psycholinguistics and neuropragmatics. Your task is to analyze a given text stimulus and evaluate its pragmatic ambiguity. 

Determine whether the sentence relies primarily on literal semantics or requires pragmatic inference to resolve its meaning. 

Categorize the primary linguistic phenomenon into exactly one of the following:
- Literal
- Scalar Implicature
- Irony
- Metaphor
- Indirect Request

Assign an "ambiguity_score" from 0.0 (strictly literal, highly conventionalized) to 1.0 (highly ambiguous, context-dependent ad-hoc implicature).

Output your response STRICTLY as a valid JSON object matching this schema. Do not include markdown tags or any other text.
{{
  "category": "String",
  "ambiguity_score": Float,
  "reasoning": "A concise 1-sentence explanation of the linguistic mechanism"
}}

Sentence to analyze: "{sentence}"
"""

def get_llm_response(prompt):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant", # Updated, currently supported model
        response_format={ "type": "json_object" },
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

print(f"Starting zero-shot annotation pipeline for {len(df_stimuli)} stimuli...")

for index, row in df_stimuli.iterrows():
    # Print progress every 10 sentences
    if index % 10 == 0:
        print(f"Processing sentence {index}/{len(df_stimuli)}...")
        
    sentence = row['Sentence']
    formatted_prompt = system_prompt_template.format(sentence=sentence)
    
    try:
        raw_response = get_llm_response(formatted_prompt)
        parsed_json = json.loads(raw_response)
        
        categories.append(parsed_json.get('category'))
        ambiguity_scores.append(parsed_json.get('ambiguity_score'))
        reasonings.append(parsed_json.get('reasoning'))
        
    except Exception as e:
        print(f"Error at index {index} ('{sentence}'): {e}")
        categories.append(None)
        ambiguity_scores.append(None)
        reasonings.append(None)
        
    time.sleep(2.5) # Increased buffer to avoid Groq 429 rate limits

# ==========================================
# PART 3: SAVE TO CSV
# ==========================================
df_stimuli['Pragmatic_Category'] = categories
df_stimuli['Ambiguity_Score'] = ambiguity_scores
df_stimuli['Reasoning'] = reasonings

df_stimuli.to_csv('annotated_fmri_stimuli.csv', index=False)
print("Pipeline complete. File saved as 'annotated_fmri_stimuli.csv'.")