import os
import re
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "final_bert_model.pt"))

# ── Label definitions ──────────────────────────────────────────────────────────
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

LABEL_DESCRIPTIONS = {
    "toxic":         "Generally rude or disrespectful",
    "severe_toxic":  "Extremely offensive content",
    "obscene":       "Obscene or vulgar language",
    "threat":        "Threatening language",
    "insult":        "Personal insults or put-downs",
    "identity_hate": "Hate speech targeting identity groups",
}

LABEL_COLORS = {
    "toxic":         "#FF6B6B",
    "severe_toxic":  "#CC0000",
    "obscene":       "#FF8C00",
    "threat":        "#8B0000",
    "insult":        "#FF4500",
    "identity_hate": "#9400D3",
}

# ── Negation-aware text preprocessing (must match training notebook) ──────────
NEGATION_MAP = {
    "don't":   "do not",   "doesn't":  "does not",  "didn't":   "did not",
    "won't":   "will not", "wouldn't": "would not",  "can't":    "cannot",
    "couldn't":"could not","shouldn't":"should not", "isn't":    "is not",
    "aren't":  "are not",  "wasn't":   "was not",    "weren't":  "were not",
    "haven't": "have not", "hasn't":   "has not",    "hadn't":   "had not",
    "i'm":     "i am",     "i've":     "i have",     "i'll":     "i will",
    "i'd":     "i would",  "it's":     "it is",      "that's":   "that is",
    "there's": "there is", "they're":  "they are",   "we're":    "we are",
    "you're":  "you are",  "he's":     "he is",      "she's":    "she is",
}

def clean_text(text: str) -> str:
    """Expand contractions, strip URLs and special chars — identical to training notebook."""
    text = str(text).lower().strip()
    for contraction, expansion in NEGATION_MAP.items():
        text = text.replace(contraction, expansion)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\s!?.,]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── Model architecture (must match training notebook) ─────────────────────────
class BertToxicClassifier(nn.Module):
    def __init__(self, num_labels=6, dropout=0.3, hidden_dim=256):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.dropout = nn.Dropout(dropout)
        # 2-layer MLP head matching the saved checkpoint
        self.dense1 = nn.Linear(self.bert.config.hidden_size, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = outputs.pooler_output          # [CLS] token representation
        x = self.dropout(pooled)
        x = torch.relu(self.dense1(x))
        x = self.dropout(x)                     # second dropout — matches training
        logits = self.dense2(x)
        return logits


# ── Load model & tokenizer ─────────────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

print("Loading model …")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertToxicClassifier(num_labels=len(LABELS))
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found at {MODEL_PATH}. "
        "Place final_bert_model.pt in the project root or set MODEL_PATH."
    )
state = torch.load(MODEL_PATH, map_location=device, weights_only=False)

# Handle both raw state-dict and checkpoint dicts
if isinstance(state, dict) and "model_state_dict" in state:
    model.load_state_dict(state["model_state_dict"])
elif isinstance(state, dict):
    model.load_state_dict(state)
else:
    # Try loading the whole object as the model itself
    model = state

model.to(device)
model.eval()
print(f"Model loaded on {device} -- OK")


# ── Inference helper ───────────────────────────────────────────────────────────
MAX_LEN = 128

# Per-label thresholds matching training notebook (lower = more sensitive for rare labels)
THRESHOLDS = {
    "toxic":         0.65,   # raised: model scores negated phrases ~60%, genuine toxicity ~95%+
    "severe_toxic":  0.4,
    "obscene":       0.55,
    "threat":        0.4,
    "insult":        0.65,   # raised: same issue with insult false positives
    "identity_hate": 0.4,
}

def predict(text: str):
    if not text.strip():
        return build_html("", {})

    # Apply same preprocessing as training (negation expansion + cleaning)
    cleaned = clean_text(text)

    encoding = tokenizer(
        cleaned,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs  = torch.sigmoid(logits).squeeze().cpu().numpy()

    scores = {label: float(probs[i]) for i, label in enumerate(LABELS)}
    return build_html(text, scores)


def build_html(text: str, scores: dict) -> str:
    if not scores:
        return "<p style='color:#888;font-style:italic;'>Enter some text above to analyse it.</p>"

    # Use per-label thresholds matching notebook (some labels are more sensitive)
    any_flagged = any(scores[l] >= THRESHOLDS[l] for l in LABELS)
    max_score   = max(scores.values())
    is_clean    = not any_flagged
    overall     = "Clean" if is_clean else "Potentially Toxic"
    badge_color = "#22c55e" if is_clean else "#ef4444"
    verdict_icon = "OK" if is_clean else "!"

    html = f"""
    <div style="font-family:'Segoe UI',system-ui,sans-serif;max-width:760px;margin:0 auto;">

      <div style="
          display:flex;align-items:center;gap:12px;
          padding:14px 20px;border-radius:12px;
          background:{badge_color}22;border:1.5px solid {badge_color};
          margin-bottom:20px;">
        <div style="width:36px;height:36px;border-radius:50%;background:{badge_color};
            display:flex;align-items:center;justify-content:center;
            font-weight:900;font-size:1.1rem;color:#fff;flex-shrink:0;">{verdict_icon}</div>
        <div>
          <div style="font-size:1.1rem;font-weight:700;color:{badge_color};">{overall}</div>
          <div style="font-size:.85rem;color:#aaa;">Highest score: {max_score*100:.1f}%</div>
        </div>
      </div>

      <!-- Per-label bars -->
      <div style="display:grid;gap:10px;">
    """

    for label in LABELS:
        score  = scores[label]
        pct    = score * 100
        color  = LABEL_COLORS[label]
        active = score >= THRESHOLDS[label]
        bg     = f"{color}22" if active else "#1e1e2e"
        border = f"1.5px solid {color}" if active else "1.5px solid #333"

        html += f"""
        <div style="
            padding:12px 16px;border-radius:10px;
            background:{bg};border:{border};transition:.3s;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <span style="font-weight:600;color:#e0e0e0;text-transform:capitalize;">
              {label.replace('_',' ').title()}
              {'<span style="font-size:.75rem;margin-left:6px;background:' + color + ';color:#fff;padding:2px 7px;border-radius:99px;">FLAGGED</span>' if active else ''}
            </span>
            <span style="font-weight:700;color:{color};">{pct:.1f}%</span>
          </div>
          <div style="height:8px;background:#2a2a3e;border-radius:99px;overflow:hidden;">
            <div style="
                width:{pct}%;height:100%;
                background:linear-gradient(90deg,{color}aa,{color});
                border-radius:99px;transition:width .6s ease;">
            </div>
          </div>
          <div style="font-size:.78rem;color:#888;margin-top:4px;">{LABEL_DESCRIPTIONS[label]}</div>
        </div>
        """

    html += "</div></div>"
    return html


# ── Gradio UI ──────────────────────────────────────────────────────────────────
css = """
body { background: #0f0f1a !important; }
#app-container { max-width: 800px; margin: 0 auto; padding: 20px; }
.gradio-container { background: #0f0f1a !important; }
#title { text-align: center; margin-bottom: 6px; }
#subtitle { text-align: center; color: #888; margin-bottom: 24px; font-size: .95rem; }
#input-text textarea {
    background: #1a1a2e !important; color: #e0e0e0 !important;
    border: 1.5px solid #333 !important; border-radius: 10px !important;
    font-size: 1rem !important; resize: vertical !important;
}
#analyse-btn {
    background: linear-gradient(135deg,#7c3aed,#4f46e5) !important;
    border: none !important; border-radius: 10px !important;
    color: #fff !important; font-weight: 700 !important;
    font-size: 1rem !important; height: 48px !important;
    cursor: pointer !important; width: 100% !important;
    transition: opacity .2s !important;
}
#analyse-btn:hover { opacity: .85 !important; }
#clear-btn {
    background: #1e1e2e !important; border: 1.5px solid #333 !important;
    border-radius: 10px !important; color: #aaa !important;
    height: 48px !important; width: 100% !important;
    cursor: pointer !important; transition: background .2s !important;
}
#clear-btn:hover { background: #2a2a3e !important; }
footer { display: none !important; }
"""

EXAMPLES = [
    ["You are absolutely wonderful and I appreciate your help!"],
    ["I hate you so much, you piece of garbage!"],
    ["I will find you and make you pay for what you did."],
    ["This is a neutral technical comment about the software."],
    ["People like you should be erased from the planet."],
]

with gr.Blocks(title="Toxic Comment Detector") as demo:
    with gr.Column(elem_id="app-container"):
        gr.HTML("""
        <h1 id='title' style='font-size:2rem;font-weight:800;
            background:linear-gradient(135deg,#7c3aed,#4f46e5);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
          🛡️ Toxic Comment Detector
        </h1>
        <p id='subtitle'>Powered by fine-tuned BERT · Multi-label classification across 6 toxicity categories</p>
        """)

        with gr.Row():
            text_input = gr.Textbox(
                label="Enter comment text",
                placeholder="Type or paste a comment here …",
                lines=4,
                elem_id="input-text",
            )

        with gr.Row():
            clear_btn   = gr.Button("🗑️ Clear",   elem_id="clear-btn",   scale=1)
            analyse_btn = gr.Button("🔍 Analyse", elem_id="analyse-btn", scale=3)

        result_html = gr.HTML(
            value="<p style='color:#888;font-style:italic;text-align:center;padding:20px;'>"
                  "Enter some text above to analyse it.</p>"
        )

        gr.Examples(
            examples=EXAMPLES,
            inputs=text_input,
            label="Try an example",
        )

        gr.HTML("""
        <div style='text-align:center;margin-top:24px;color:#555;font-size:.8rem;'>
          Per-label thresholds flag toxicity. BERT-base-uncased fine-tuned on Jigsaw Toxic Comments.
        </div>
        """)

    # Events
    analyse_btn.click(fn=predict, inputs=text_input, outputs=result_html)
    text_input.submit(fn=predict, inputs=text_input, outputs=result_html)
    clear_btn.click(fn=lambda: ("", ""), outputs=[text_input, result_html])

if __name__ == "__main__":
    on_hf_space = os.getenv("SPACE_ID") is not None
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        inbrowser=not on_hf_space,
        share=False,
        css=css,
    )
