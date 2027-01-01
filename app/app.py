"""
Cassava Disease Detector - Web App (English + Bengali)
=======================================================
Upload a cassava leaf photo. Get the disease, confidence score,
and treatment advice in English or Bengali.

If no trained model is present, the app runs in demo mode and
explains how to train one.

Run:
    python app/app.py
    # Opens at http://localhost:7860
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import gradio as gr
from PIL import Image

from disease_db import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    DISEASE_CLASSES,
    DISEASE_DB,
    confidence_label,
    format_treatment_advice,
    get_disease_info,
)
from seasons import SEASONS, get_season
from translations import DISEASES_BN, SEVERITY_BN, get_text

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent.parent / "models" / "best_model.pth"

try:
    from predict import CassavaPredictor

    if MODEL_PATH.exists():
        predictor = CassavaPredictor(model_path=str(MODEL_PATH))
        MODEL_AVAILABLE = True
    else:
        predictor = None
        MODEL_AVAILABLE = False
except Exception as exc:  # torch not installed, model incompatible, etc.
    predictor = None
    MODEL_AVAILABLE = False
    print(f"Model not loaded ({exc}). Running in demo mode.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def advice_bn(class_name: str, confidence: float) -> str:
    """Treatment advice in Bengali."""
    info = DISEASES_BN.get(class_name, DISEASES_BN["healthy"])
    base = DISEASE_DB[class_name]
    conf = confidence_label(confidence)

    if class_name == "healthy":
        text = (
            f"✅ **{info['name']}** (আস্থা: {confidence:.1%})\n\n"
            f"{get_text('healthy_msg', 'bn')}\n\n"
            "**এই যত্ন চালিয়ে যান:**\n"
            + "\n".join(f"• {t}" for t in info["treatments"])
        )
        return text

    warning = ""
    if conf == "low":
        warning = (
            f"\n\n⚠️ **{get_text('not_sure', 'bn')}**\n"
        )

    severity = SEVERITY_BN[base["severity"]]
    text = (
        f"{base['icon']} **{info['name']}** (আস্থা: {confidence:.1%})\n\n"
        f"**গুরুত্ব:** {severity}\n"
        f"{warning}\n---\n\n"
        "**🔍 লক্ষণ:**\n"
        + "\n".join(f"• {s}" for s in info["symptoms"])
        + "\n\n---\n\n"
        "**💊 চিকিৎসা (এখনই করুন):**\n"
        + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(info["treatments"]))
        + "\n\n---\n\n"
        "**🛡️ প্রতিরোধ:**\n"
        + "\n".join(f"• {p}" for p in info["prevention"])
    )
    return text


def predict_fn(image, lang):
    """Main handler: predict and format output."""
    if image is None:
        return get_text("upload", lang), ""

    if not MODEL_AVAILABLE:
        model_note = (
            "**Demo mode.** No trained model found in `models/best_model.pth`.\n\n"
            "To get real predictions:\n"
            "1. `pip install -r requirements.txt`\n"
            "2. `python src/data_download.py`\n"
            "3. `python src/preprocess.py`\n"
            "4. Train on Kaggle GPU with `notebooks/cassava_training.py`\n"
            "5. Put `best_model.pth` into `models/`"
        )
        return model_note, ""

    results = predictor.predict(Image.fromarray(image), top_k=3)
    top = results[0]

    if lang == "bn":
        advice = advice_bn(top["class"], top["confidence"])
        top3_lines = [
            f"{r['disease_info']['icon']} **{DISEASES_BN[r['class']]['name']}** — {r['confidence']:.1%}"
            for r in results
        ]
    else:
        advice = format_treatment_advice(top["class"], top["confidence"])
        top3_lines = [
            f"{r['disease_info']['icon']} **{r['display_name']}** — {r['confidence']:.1%}"
            for r in results
        ]

    header = f"### {get_text('top3', lang)}\n" + "\n\n".join(top3_lines) + "\n\n---\n\n"
    return header + advice, ""


def season_info(lang):
    """Seasonal risk hint for today's month."""
    _, season = get_season()
    if lang == "bn":
        lines = [f"### 📅 {season['name_bn']}\n{season['tips_bn']}"]
        for class_name, risk, _reason in season["risks"]:
            name_bn = DISEASES_BN[class_name]["name"]
            lines.append(f"- {DISEASE_DB[class_name]['icon']} {name_bn}: {SEVERITY_BN[risk] if risk != 'high' else 'মারাত্মক'} ঝুঁকি")
        return "\n".join(lines)
    lines = [f"### 📅 {season['name']}\n{season['tips']}"]
    for class_name, risk, reason in season["risks"]:
        lines.append(f"- {DISEASE_DB[class_name]['icon']} {DISEASE_DB[class_name]['name']}: **{risk}** risk — {reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Cassava Disease Detector") as demo:
    gr.Markdown("# 🥔 Cassava Disease Detector")
    gr.Markdown("Detects 5 cassava leaf diseases from a photo. Advice in English and Bengali.")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", label="Leaf photo / পাতার ছবি")
            lang = gr.Radio(
                ["en", "bn"],
                value="en",
                label="Language / ভাষা",
                info="en = English, bn = বাংলা",
            )
            predict_btn = gr.Button("Detect disease / রোগ শনাক্ত করুন", variant="primary")

        with gr.Column():
            output = gr.Markdown(label=get_text("result"))

    predict_btn.click(predict_fn, inputs=[image_input, lang], outputs=[output])

    with gr.Accordion("📅 Seasonal risk today / আজকের মৌসুমি ঝুঁকি", open=False):
        season_md = gr.Markdown()
        demo.load(season_info, inputs=[lang], outputs=[season_md])

    with gr.Accordion("📖 Disease guide / রোগ নির্দেশিকা", open=False):
        guide_lines = []
        for cls in DISEASE_CLASSES:
            info = DISEASE_DB[cls]
            guide_lines.append(
                f"{info['icon']} **{info['name']}** ({cls}) — {info['type']}, "
                f"cause: {info['pathogen']}"
            )
        gr.Markdown("\n\n".join(guide_lines))

    gr.Markdown(
        "⚠️ This tool supports, but does not replace, a plant pathologist. "
        "Low-confidence results should be checked by a local agriculture officer."
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
