# Sarcasm, Irony & Humor Detection
 
An ensemble learning system that combines classical Machine Learning and Deep Learning models to classify text as **Sarcastic**, **Ironic**, and/or **Humorous** — three closely related but distinct figurative language tasks tackled together in a unified architecture.
 
---
 
## Overview
 
Detecting figurative language such as sarcasm, irony, and humor in text is a challenging NLP problem because these expressions often convey the *opposite* of their literal meaning, relying heavily on context, tone, and shared knowledge. This project builds an **ensemble classifier** that fuses the predictions of multiple ML and DL models to improve robustness across all three label types.
 
---
 
## Project Structure
 
```
Sarcasm-Irony-and-Humor-Detection/
└── Ensemble_S_I_H.ipynb    # Full pipeline: preprocessing, modelling, ensembling, evaluation
```
 
---
 
## Approach
 
### Problem Formulation
Each text sample is classified into one or more of three binary labels:
- **Sarcasm** — does the text say the opposite of what it means in a cutting way?
- **Irony** — is there an incongruity between what is said and what is meant?
- **Humor** — is the text intended to be funny?
 
### Pipeline
1. **Data Loading & Preprocessing** — text cleaning, tokenization, stopword removal
2. **Feature Extraction** — TF-IDF, word embeddings (Word2Vec / GloVe), and/or contextual embeddings (BERT)
3. **Base Models** — a combination of:
   - Classical ML: Logistic Regression, SVM, Random Forest, Naive Bayes
   - Deep Learning: LSTM / BiLSTM, CNN-based text classifiers
4. **Ensemble Layer** — predictions from base models are combined (voting / stacking) to produce final labels
5. **Evaluation** — Accuracy, F1-score, Precision, Recall per label
 
---
 
## Tech Stack
 
- **Python 3**
- **Jupyter Notebook**
- **scikit-learn** — classical ML models & evaluation
- **TensorFlow / Keras or PyTorch** — deep learning models
- **NLTK / spaCy** — text preprocessing
- **Transformers (HuggingFace)** — BERT-based embeddings (if used)
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn** — visualizations
 
---
 
## Getting Started
 
### 1. Clone the Repository
 
```bash
git clone https://github.com/madhulikavikraman/Sarcasm-Irony-and-Humor-Detection.git
cd Sarcasm-Irony-and-Humor-Detection
```
 
### 2. Install Dependencies
 
```bash
pip install numpy pandas scikit-learn tensorflow nltk transformers matplotlib seaborn jupyter
```
 
### 3. Run the Notebook
 
```bash
jupyter notebook Ensemble_S_I_H.ipynb
```
 
---
 
## Datasets
 
This project works with a custom dataset curated using web-scraping, crowd-sourcing and augmentation for this task.
 
---
 
## Why Ensemble?
 
Combining the power of individual learners that capture different features into a custom model that generalizes better.
 
---
 
## License
 
This project is open source and available for academic and research use.
