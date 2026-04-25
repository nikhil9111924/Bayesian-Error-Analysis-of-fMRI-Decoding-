# Bayesian Error Analysis of fMRI Decoding
This repo contains the codebase for the project details for the course Computational Pscyholinguistics in the Spring 2026 semster at IIIT Hyderabad; the details of which can be found below.

**Authors:** Nikhil Sivakumar & Soham Chatterjee  
**Institution:** International Institute of Information Technology (IIIT), Hyderabad  
**Domain:** Computational Psycholinguistics

---

## Project overview

This repository implements a multi-phase pipeline for comparing language-model representations with human fMRI responses on sentence comprehension tasks.

The implementation currently includes:

1. Zero-shot pragmatic annotation of stimuli.
2. BERT and GPT-2 embedding extraction.
3. Whole-brain decoding (BERT-only and BERT-vs-GPT-2 variants).
4. DMN-focused correlation / RSA uncertainty analyses.
5. Qualitative error analysis and attention visualizations.

---

## Correct repository structure

```text
.
├── README.md
├── api.txt
├── data/
│   ├── fMRI-primary/
│   ├── rsa-validate/
│   └── prag_mega_plus_exps/
├── myenv/
└── src/
	├── phase1-zeroshotllm/
	│   ├── pipeline.py
	│   ├── validate_priors.py
	│   ├── visualize.py
	│   └── results/
	├── phase2-embedding-generation/
	│   ├── embeddings.py
	│   ├── structuring.py
	│   ├── gpt2-extraction.py
	│   └── embeddings/
	├── phase3-brain-decode-model/
	│   ├── decoder.py
	│   ├── decoder_comparison.py
	│   └── output/
	├── phase4-correlation-analysis/
	│   ├── correlation.py
	│   ├── dmn_comparison.py
	│   ├── dm_residuals.py
	│   ├── rsa_uncertainity.py
	│   ├── statistical-analysis.py
	│   ├── output_pkl/
	│   └── plots/
	└── phase5-qualitative-analysis/
		├── coding_sheet.py
		├── attention_mapping.py
		├── gpt2_attention.py
		├── layer_dynamics.py
		├── pca_clustering_analysis.py
		├── manual_items/
		└── plots/
```
---

## Installation

Use Python 3.10+ (works with newer 3.x as well) and install required packages:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn tqdm torch transformers openai
```

---

## Data / file expectations

Many scripts use relative paths and expect input files to be in the **current working directory** when run.

Common required inputs across phases:

- `stimuli_243sentences.txt`
- `stimuli_384sentences.txt`
- `examples_243sentences.mat`
- `examples_384sentences.mat`

Intermediate artifacts written by the pipeline include:

- `annotated_fmri_stimuli.csv`
- `bert_cls_embeddings.pkl`
- `bert_pooled_embeddings.pkl`
- `structured_fmri_data.pkl`
- `final_analysis_data.pkl`
- `structured_fmri_data_with_gpt2.pkl`
- `phase3_comparison_data.pkl`
- `data_with_residuals.pkl`
- `final_rsa_analysis_data.pkl`
- `final_comparison_analysis.pkl`

---

## Execution pipeline (correct script names)

Run from the repository root.

### Phase 1: zero-shot pragmatic annotation

```bash
cd src/phase1-zeroshotllm
python pipeline.py
python visualize.py
python validate_priors.py
```

### Phase 2: embedding generation

```bash
cd ../phase2-embedding-generation
python embeddings.py
python structuring.py
```

### Phase 3A: BERT-only brain decoding

```bash
cd ../phase3-brain-decode-model
python decoder.py
```

### Phase 2B + Phase 3B: GPT-2 and model comparison

```bash
cd ../phase2-embedding-generation
python gpt2-extraction.py

cd ../phase3-brain-decode-model
python decoder_comparison.py
```

### Phase 4: correlation and DMN/RSA analyses

```bash
cd ../phase4-correlation-analysis
python correlation.py
python dm_residuals.py
python rsa_uncertainity.py
python statistical-analysis.py
python dmn_comparison.py
```

### Phase 5: qualitative analysis + attention mapping

```bash
cd ../phase5-qualitative-analysis
python coding_sheet.py
python attention_mapping.py
python gpt2_attention.py
python layer_dynamics.py
python pca_clustering_analysis.py
```

---

## Practical notes

- `pipeline.py` currently includes an API key string in source; for safety, prefer loading secrets from environment variables.
- The decoding scripts are memory-heavy due to large voxel matrices; run them on a machine with sufficient RAM.
- If you run scripts from a different directory, update paths or use absolute paths.