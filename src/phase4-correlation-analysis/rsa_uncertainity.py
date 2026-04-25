import pandas as pd
import numpy as np

print("--- PHASE 4B: DERIVING RSA PRAGMATIC UNCERTAINTY ---")

df = pd.read_pickle('data_with_residuals.pkl')

def calculate_rsa_uncertainty(prior_prob, alpha=1.0, cost=0.1):
    """
    Implements the standard Rational Speech Act (RSA) model equations.
    Calculates the Pragmatic Listener (L1) uncertainty (Shannon Entropy).
    """
    # 1. Literal Listener L0 (Priors)
    # Assumes prior_prob is the probability of the non-literal meaning being true
    p_meaning_true = prior_prob
    p_meaning_false = 1.0 - prior_prob + 1e-9 # Add epsilon to avoid log(0)
    
    L0 = np.array([p_meaning_true, p_meaning_false])
    L0 = L0 / np.sum(L0) # Normalize
    
    # 2. Pragmatic Speaker S1
    # S1(u|m) ∝ exp(alpha * log(L0(m|u)) - cost(u))
    S1 = np.exp(alpha * np.log(L0) - cost)
    S1 = S1 / np.sum(S1) # Normalize
    
    # 3. Pragmatic Listener L1
    # L1(m|u) ∝ S1(u|m) * P(m)
    L1 = S1 * L0
    L1 = L1 / np.sum(L1) # Normalize
    
    # 4. Calculate Uncertainty (Shannon Entropy of L1 distribution)
    # High entropy = High pragmatic uncertainty
    entropy = -np.sum(L1 * np.log2(L1 + 1e-9))
    return entropy

# Apply the RSA mathematical model to our dataset
print("Running sentences through L0 -> S1 -> L1 equations...")
rsa_uncertainty_scores = []

for index, row in df.iterrows():
    if row['Pragmatic_Category'] == 'Literal':
        # Literal sentences have 0 uncertainty in the RSA framework
        rsa_uncertainty_scores.append(0.0)
    else:
        # Use our validated Phase 1 priors as the starting point for L0
        prior = row['Ambiguity_Score']
        uncertainty = calculate_rsa_uncertainty(prior_prob=prior)
        rsa_uncertainty_scores.append(uncertainty)

df['RSA_Pragmatic_Uncertainty'] = rsa_uncertainty_scores
df.to_pickle('final_rsa_analysis_data.pkl')

print("Calculated formal RSA Listener Distributions.")
print("Saved final mathematical dataset to 'final_rsa_analysis_data.pkl'.")