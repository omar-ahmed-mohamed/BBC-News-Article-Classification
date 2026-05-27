# BBC News Article Classification 

Fine-tuning **BERT** (`bert-base-uncased`) for multi-class news article classification, achieving **98% test accuracy** across 5 categories.

---

## Results

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Business | 0.98 | 0.94 | 0.96 | 68 |
| Entertainment | 0.96 | 1.00 | 0.98 | 46 |
| Politics | 0.98 | 0.97 | 0.97 | 60 |
| Sport | 1.00 | 1.00 | 1.00 | 64 |
| Tech | 0.94 | 0.98 | 0.96 | 50 |
| **Overall** | **0.98** | **0.98** | **0.98** | **288** |

---

## Dataset

[BBC News Dataset](https://www.kaggle.com/datasets/ervishvanathmetkari/bbc-news) — downloaded via `kagglehub`.

**Columns:** `ArticleId`, `Text`, `Category`  
**Split:** 80% train / 20% test

---

## Model & Training

- **Base model:** `bert-base-uncased` (HuggingFace)
- **Task:** Sequence Classification (`BertForSequenceClassification`)
- **Epochs:** 2
- **Batch size:** 16 (train & eval)
- **Max token length:** 128
- **Training loss:** 0.267
- **Hardware:** CUDA GPU

---

## Project Structure

```
BBC-News-Article-Classification/
│
├── BERT.ipynb     # Full pipeline: EDA → preprocessing → training → evaluation
└── README.md
```

---

## Pipeline

1. **Data loading** — download dataset via `kagglehub`
2. **EDA** — explore shape, class distribution, sample texts
3. **Preprocessing** — label encoding with `LabelEncoder`, tokenization with `BertTokenizer`
4. **Dataset** — convert to HuggingFace `Dataset` format
5. **Training** — fine-tune using HuggingFace `Trainer` API
6. **Evaluation** — `classification_report` with per-class precision, recall, F1
7. **Inference** — predict category for raw text input

---

## Requirements

```
transformers
torch
datasets
kagglehub
scikit-learn
pandas
numpy
spacy
```

---

## Quick Inference Example

```python
test = "Liverpool won the Champions League final in dramatic fashion..."
inputs = tokenizer(test, return_tensors="pt", max_length=128, truncation=True)
inputs = {k: v.to(model.device) for k, v in inputs.items()}
output = model(**inputs)
predicted_label = le.inverse_transform([torch.argmax(output.logits).item()])[0]
print(f"Predicted Category: {predicted_label}")  # → sport
```
