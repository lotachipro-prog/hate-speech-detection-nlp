# Hate Speech and Toxic Comment Detection
### CMP-L016 Deep Learning Applications | MSc Data Science | University of Roehampton
**Student:** Lota Treasure Anene | **ID:** A00087939
 
---
 
## Project Overview
 
This project builds a complete automated hate speech detection system using fine-tuned transformer models. The system classifies comments as toxic or non-toxic and provides token-level SHAP explanations showing which words influenced each prediction.
 
**Live Demo:** https://huggingface.co/spaces/lotachi/hate-speech-detector  
**Model Repository:** https://huggingface.co/lotachi/hatebert-toxic-classifier  
**Dataset:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
 
---
 
## Results Summary
 
| Model | Macro F1 (Val) | AUC-ROC (Val) |
|---|---|---|
| TF-IDF + Logistic Regression | 0.8581 | 0.9723 |
| BERT (bert-base-uncased) | 0.9134 | 0.9767 |
| RoBERTa (roberta-base) | 0.9143 | 0.9807 |
| **HateBERT (Proposed)** | **0.9125** | **0.9789** |
 
**Test Set Results (63,978 unseen samples):**  
Macro F1: 0.8005 | AUC-ROC: 0.9638 | Recall: 0.9041
 
---
 
## Repository Structure
 
```
ml-infrastructure-portfolio/
│
├── 01_EDA.ipynb                    # Exploratory data analysis
├── 02_baseline.ipynb               # TF-IDF + Logistic Regression baseline
├── 03_transformer_training.ipynb   # BERT, RoBERTa, HateBERT fine-tuning
├── 04_shap_explainability.ipynb    # SHAP token-level explanations
├── 05_gradio_demo.ipynb            # Gradio demo and HuggingFace deployment
├── 06_test_evaluation.ipynb        # Test set evaluation on unseen data
│
└── README.md
```
 
---
 
## Notebooks Guide
 
### Notebook 01 — EDA
Exploratory data analysis on the Jigsaw dataset. Generates label distribution, binary class distribution, co-occurrence matrix, and text length figures.
 
### Notebook 02 — Baseline
TF-IDF vectorisation (unigrams + bigrams, 50,000 features) with balanced-class Logistic Regression. No GPU required. Establishes non-deep-learning performance floor.
 
### Notebook 03 — Transformer Training
Fine-tunes BERT, RoBERTa, and HateBERT sequentially on a 50,000-sample stratified subset. Includes:
- Identical hyperparameters across all models for fair comparison
- Learning curves saved per model
- Full ablation table
- HateBERT learning rate sensitivity experiment (lr = 5e-5, 2e-5, 1e-5)
### Notebook 04 — SHAP Explainability
Applies SHAP to the fine-tuned HateBERT model. Generates token-level bar chart explanations for correctly classified and misclassified examples.
 
### Notebook 05 — Gradio Demo
Builds and deploys the interactive demo to HuggingFace Spaces. Includes classification, confidence scores, and inline SHAP token explanation.
 
### Notebook 06 — Test Evaluation
Evaluates the proposed HateBERT model on the held-out Jigsaw test set (63,978 samples). Generates confusion matrix, validation vs test comparison, ROC curve, and error analysis.
 
---
 
## Setup and Usage
 
### Requirements
All notebooks are designed for Google Colab. Set runtime to GPU:  
**Runtime → Change runtime type → T4 GPU**
 
### Running Order
Run notebooks in order: 01 → 02 → 03 → 04 → 05 → 06
 
Each notebook mounts Google Drive and saves outputs to:
```
/content/drive/MyDrive/hate_speech_project/
├── data/          # train.csv, test.csv, test_labels.csv
├── models/        # Saved fine-tuned model weights
└── outputs/       # Figures, ablation tables, results JSON
```
 
### Dataset Download
Download from Kaggle and upload to your Google Drive:
```
https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge
```
 
---
 
## Key Design Decisions
 
| Decision | Rationale |
|---|---|
| Binary formulation | Sub-label imbalance (threat: 0.3%) makes multi-label infeasible at this scale |
| 50k stratified sample | Free Colab GPU constraints; stratification preserves class ratio |
| 15% toxic oversampling | Reduces 8.8:1 imbalance to 5.7:1 for better minority class learning |
| MAX_LENGTH = 64 tokens | Covers ~80% of comments; enables training within T4 VRAM limits |
| Macro F1 primary metric | Accuracy misleading with class imbalance; Macro F1 weights both classes equally |
| HateBERT as proposed model | Domain-specific pre-training on 1.5M Reddit hate speech posts |
 
---
 
## Ethical Considerations
 
- **Context-dependence:** The model assigns high toxicity scores to identity-related terms regardless of pragmatic context. Deployment should be as a flagging tool for human review, not automated removal.
- **Annotator bias:** The Jigsaw dataset was annotated through CrowdFlower with documented demographic skews. This bias may be embedded in fine-tuned models and should be audited before production use.
- **Disparate impact:** Research by Sap et al. (2019) shows hate speech models systematically over-flag African American English. SHAP explanations allow predictions to be audited for this bias.
- **Dual-use risk:** A hate speech classifier can be inverted to identify evasion patterns. The demo was designed without exposing model internals.
---
 
## References
 
1. Devlin et al. (2019) — BERT
2. Liu et al. (2019) — RoBERTa
3. Caselli et al. (2021) — HateBERT
4. Lundberg & Lee (2017) — SHAP
5. Sap et al. (2019) — Racial bias in hate speech detection
6. Vidgen & Derczynski (2020) — Survey of hate speech datasets
7. Mathew et al. (2021) — HateXplain
---
 
## License
 
This project is for academic purposes only. The model and demo are provided for research use and do not constitute a content moderation decision tool.
