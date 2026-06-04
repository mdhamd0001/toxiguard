# 🛡️ ToxiGuard — Multi-Label Toxic Comment Classifier

> Fine-tuned BERT model for detecting toxic content across 6 categories, with a BiLSTM baseline comparison and an interactive Gradio web app.

---

## 📌 Overview

**ToxiGuard** is an end-to-end NLP pipeline that classifies online comments into 6 toxicity categories simultaneously. The project benchmarks a **BiLSTM baseline** against a **fine-tuned BERT** model, demonstrating significant performance gains from transfer learning on the [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) dataset (~159K comments).

---

## 🖥️ App Demo

| Toxic Comment | Clean Comment |
|:---:|:---:|
| ![Toxic Result 1](assets/gui_toxic1.png) | ![Clean Result](assets/gui_clean.png) |

![Toxic Result 2](assets/gui_toxic2.png)

---

## 🏆 Key Results

| Metric | BiLSTM (Baseline) | BERT (Fine-tuned) |
|--------|:-----------------:|:-----------------:|
| Accuracy | 0.847 | **0.945** |
| Precision | 0.226 | **0.505** |
| Recall | 0.553 | **0.889** |
| F1 Score | 0.308 | **0.629** |

**BERT AUC-ROC per label:**

| Label | AUC |
|-------|-----|
| Toxic | 0.984 |
| Severe Toxic | 0.976 |
| Obscene | 0.986 |
| Threat | 0.975 |
| Insult | 0.973 |
| Identity Hate | 0.979 |

---

## 🏗️ System Architecture

![System Architecture Pipeline](assets/system%20architecture%20pipeline.png)

The pipeline processes raw comments through:
1. **Negation-aware preprocessing** — contraction expansion, URL removal, lowercasing
2. **Dual model paths** — BiLSTM (word-index tokenizer) and BERT (WordPiece tokenizer)
3. **Sigmoid + per-label thresholds** — calibrated to reduce false positives on rare labels
4. **Gradio web app** — interactive UI for real-time inference

---

## 📊 Visualizations

### Dataset Analysis
![Dataset Analysis](assets/01_dataset_analysis.png)

The dataset is highly imbalanced — only **10.2% toxic** comments across 159K samples, with `threat` and `identity_hate` being the rarest labels (~478 and ~1,405 samples respectively).

### Label Co-occurrence & Comment Length
![Imbalance & Co-occurrence](assets/02_imbalance_cooccurrence.png)
![Comment Length Distribution](assets/03_comment_length.png)

### Training History
![Training History](assets/02_training_history.png)

### Model Comparison — BiLSTM vs BERT
![Model Comparison](assets/03_model_comparison.png)

BERT outperforms BiLSTM across all metrics, with the most significant gains in **Precision (+123%)** and **F1 Score (+104%)**.

### Per-Label Metrics Heatmap
![Per-Label Heatmap](assets/07_per_label_metrics_heatmap.png)

BiLSTM **completely fails** on `threat` (F1 = 0.000) due to extreme class imbalance. BERT handles all labels with recall above 0.74.

### Confusion Matrices
![Confusion Matrices](assets/04_confusion_matrices.png)

### ROC Curves — BERT Model
![ROC Curves](assets/08_roc_curves_bert.png)

All 6 labels achieve AUC > 0.97, confirming strong discriminative performance.

---

## 🧠 Model Architecture

### BERT Classifier
![BERT Architecture](assets/BERT%20model%20architecture%20diagram.png)

- **Base:** `bert-base-uncased` (12 transformer layers, 110M parameters)
- **Head:** 2-layer MLP — `Linear(768 → 256) → ReLU → Dropout(0.3) → Linear(256 → 6)`
- **Output:** Sigmoid over 6 independent binary labels
- **Thresholds:** Per-label calibrated (0.40 – 0.65) to handle class imbalance

### BiLSTM Baseline
![BiLSTM Architecture](assets/BiLSTM%20layer%20architecture%20with%20output%20shapes.png)

- Custom word-index tokenizer (vocab from training data)
- Embedding → BiLSTM → Attention → Dense(6)

### Training Configuration
![Training Flowchart](assets/Model%20training%20flowchart%20and%20configuration.png)

---

## 💻 Tech Stack

| Layer | Tools |
|-------|-------|
| Models | PyTorch, Hugging Face Transformers (`bert-base-uncased`) |
| Data | Jigsaw Toxic Comment Classification (Kaggle) |
| Preprocessing | Custom negation-aware cleaner |
| Evaluation | sklearn — ROC-AUC, F1, Precision, Recall, Confusion Matrix |
| App | Gradio |
| Notebook | Jupyter / Kaggle |

---

## 📁 Project Structure

```
├── app.py                      # Gradio inference app
├── training_notebook.ipynb     # Full training notebook (BiLSTM + BERT)
├── requirements.txt
├── README.md
└── assets/
    ├── 01_dataset_analysis.png
    ├── 02_imbalance_cooccurrence.png
    ├── 02_training_history.png
    ├── 03_comment_length.png
    ├── 03_model_comparison.png
    ├── 04_confusion_matrices.png
    ├── 07_per_label_metrics_heatmap.png
    ├── 08_roc_curves_bert.png
    ├── BERT model architecture diagram.png
    ├── BiLSTM layer architecture with output shapes.png
    ├── Model training flowchart and configuration.png
    └── system architecture pipeline.png
```

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/toxiguard.git
cd toxiguard  # replace YOUR_USERNAME with your GitHub username

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run the app (requires final_bert_model.pt in root)
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

> **Note:** The fine-tuned model weights (`final_bert_model.pt`, ~418 MB) are tracked via Git LFS. You'll need [Git LFS](https://git-lfs.com/) installed to pull the model file.

---

## 📋 Labels

| Label | Description | Threshold |
|-------|-------------|-----------|
| `toxic` | Generally rude or disrespectful | 0.65 |
| `severe_toxic` | Extremely offensive content | 0.40 |
| `obscene` | Obscene or vulgar language | 0.55 |
| `threat` | Threatening language | 0.40 |
| `insult` | Personal insults or put-downs | 0.65 |
| `identity_hate` | Hate speech targeting identity groups | 0.40 |

---

## 📄 License

MIT — dataset subject to [Jigsaw / Kaggle competition terms](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge).
