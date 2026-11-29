# Context-Aware Toxic Comment Detection

An NLP and Deep Learning project investigating how neural network architectures understand context when classifying online comments as toxic or non-toxic.

## 1. Project Overview

Online discussion platforms need to identify potentially toxic comments without incorrectly flagging legitimate disagreement, quotations, negated statements, or discussions about abusive language.

This project investigates how word order, negation, quoted expressions, and dependencies between distant phrases affect toxicity predictions.

**Research Question:**

How do different neural architectures understand contextual information, and can attention mechanisms and pretrained transformers improve the precision-recall trade-off in toxic comment detection?

## 2. Business Problem

Traditional toxicity classifiers may incorrectly classify harmless comments as toxic because they focus on individual words without adequately understanding their context.

For example:
- Negation: "I do not support hate."
- Quotation: "He said, 'You are stupid,' but I disagree."
- Legitimate disagreement: "I strongly disagree with your opinion."

The objective is to investigate these contextual challenges and reduce false-positive predictions while retaining toxic-comment recall.

## 3. Dataset

**Dataset:** Google Civil Comments

**Source:** https://huggingface.co/datasets/google/civil_comments

| Attribute | Description |
|---|---|
| Input | Comment text |
| Target | Toxicity score |
| Task | Binary text classification |
| Language | English |
| Original score | Continuous toxicity score from 0 to 1 |

The main target is derived using a defined threshold:

- Toxic (1): toxicity >= 0.5
- Non-toxic (0): toxicity < 0.5

The original toxicity scores are retained for further analysis.

The original training, validation, and test partitions are used separately.

## 4. Project Objectives

- Understand the impact of contextual information on toxicity classification.
- Build and compare different deep learning architectures.
- Investigate the role of attention mechanisms.
- Explore pretrained transformer models.
- Analyze false positives and false negatives.
- Evaluate the precision-recall trade-off.
- Identify limitations in contextual understanding.

## 5. Project Workflow

### Phase 1 – Deep Learning Mechanisms and Attention

This phase investigates how neural architectures learn word representations, local patterns, sequential dependencies, and contextual relationships.

Planned model experiments:

1. ANN – Embedding, pooling and dense layers.
2. CNN – One-dimensional convolutional text classifier.
3. LSTM / GRU – Recurrent sequence classification.
4. Attention-based model – Investigating attention over sequential representations.

### Phase 2 – Transfer Learning and Fine-tuning

This phase explores pretrained transformer models.

Planned experiments:

1. DistilBERT with frozen pretrained layers.
2. DistilBERT fine-tuning.
3. Comparative evaluation against Phase 1 architectures.

## 6. Evaluation Strategy

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Training and validation loss

**Primary investigation:** Reduce false-positive predictions while retaining toxic-comment recall.

Accuracy alone will not determine the best model because the dataset has an imbalanced class distribution.

## 7. Technologies Used

- Python
- Jupyter Notebook
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## 8. Repository Structure

```text
Context-Aware-Toxic-Comment-Detection/
│
├── notebooks/
│   └── Toxic_Comment_Detection.ipynb
│
├── datasets/
│
├── models/
│
├── results/
│
├── README.md
└── requirements.txt
```

## 9. Execution

1. Clone this repository.
2. Install the required dependencies.
3. Open the Jupyter Notebook.
4. Download or load the Google Civil Comments dataset.
5. Execute the notebook cells in order.
6. Review the model evaluation and comparison results.

For GPU-based experiments, use a compatible CUDA environment or a hosted notebook platform such as Kaggle.

## 10. Important Considerations

- Original dataset partitions must remain separate.
- Validation data is used for model selection and threshold tuning.
- Test data is reserved for final evaluation.
- Near-threshold toxicity scores can represent ambiguous annotations.
- Diagnostic examples are used to investigate contextual behavior.
- This is an educational research project, not a deployed content moderation system.

## 11. Project Status

**Status:** In Progress

The project follows a two-phase investigation covering custom deep learning architectures, attention mechanisms, transfer learning, and transformer fine-tuning.

More results and experimental findings will be documented as the project progresses.

---

**Author:** Valle Ramesh

**Project:** Context-Aware Toxic Comment Detection