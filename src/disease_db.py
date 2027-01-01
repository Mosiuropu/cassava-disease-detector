"""
Cassava Disease Database
========================
5 classes from the Kaggle Cassava Leaf Disease Classification dataset.
Each class carries symptoms, severity, treatment and prevention advice.
The app shows this advice to farmers in English or Bengali.

Classes:
0. cbb     - Cassava Bacterial Blight
1. cbsd    - Cassava Brown Streak Disease
2. cgm     - Cassava Green Mottle
3. cmd     - Cassava Mosaic Disease
4. healthy - No disease
"""

DISEASE_CLASSES = ["cbb", "cbsd", "cgm", "cmd", "healthy"]

# Kaggle label mapping (label_num_to_disease_map.json)
KAGGLE_LABEL_MAP = {
    0: "cbb",
    1: "cbsd",
    2: "cgm",
    3: "cmd",
    4: "healthy",
}

DISEASE_DB = {
    "cbb": {
        "name": "Cassava Bacterial Blight",
        "type": "Bacterial disease",
        "pathogen": "Xanthomonas axonopodis pv. manihotis",
        "severity": "high",
        "symptoms": [
            "Angular water-soaked spots on leaves",
            "Yellow halo around the spots",
            "Spots dry out and turn brown, leaf blight follows",
            "Leaves wilt and drop early in severe cases",
            "Gum (exudate) on young stems in advanced stage",
        ],
        "treatments": [
            "Remove and burn infected leaves and plants now",
            "Spray a copper-based bactericide (copper hydroxide) every 7-10 days",
            "Do not work in the field when plants are wet; hands and tools spread the bacteria",
            "Disinfect tools with 10% bleach between plants",
        ],
        "prevention": [
            "Plant only disease-free cuttings from healthy mother plants",
            "Rotate cassava with a non-host crop for 2-3 seasons",
            "Avoid overhead irrigation; water at the base",
            "Keep good field spacing for air flow",
        ],
        "urgency": "high",
        "icon": "🦠",
    },
    "cbsd": {
        "name": "Cassava Brown Streak Disease",
        "type": "Viral disease",
        "pathogen": "Cassava brown streak virus (CBSV / UCBSV)",
        "severity": "high",
        "symptoms": [
            "Yellow or brown streaks on young stems",
            "Yellow blotches on leaves that look like a bite mark",
            "Leaf symptoms are mild; the real damage is inside",
            "Brown, corky necrotic spots inside the storage roots",
            "Roots may rot and smell when harvested",
        ],
        "treatments": [
            "No chemical cure exists; viruses cannot be cured by spray",
            "Uproot and destroy infected plants so whiteflies cannot spread them",
            "Never take cuttings from an infected field",
            "At harvest, cut open roots and check for brown spots",
        ],
        "prevention": [
            "Plant certified virus-free cuttings only",
            "Use CBSD-tolerant varieties released by your research institute",
            "Control whiteflies with yellow sticky traps and neem oil",
            "Inspect the crop every 2 weeks and remove sick plants early",
        ],
        "urgency": "high",
        "icon": "🧬",
    },
    "cgm": {
        "name": "Cassava Green Mottle",
        "type": "Viral disease",
        "pathogen": "Cassava green mottle virus",
        "severity": "moderate",
        "symptoms": [
            "Green and pale-green mottle pattern on leaves",
            "Leaves look puckered, rough and distorted",
            "Mottling is less yellow than mosaic disease",
            "Plants grow slower and yield less",
        ],
        "treatments": [
            "No chemical cure exists; viruses cannot be cured by spray",
            "Rogue out (remove) infected plants showing clear symptoms",
            "Never take cuttings from infected plants; the virus passes through cuttings",
            "Keep the field free of weeds that can host the virus",
        ],
        "prevention": [
            "Start each season from certified virus-free planting material",
            "Take cuttings from plants you confirmed healthy last season",
            "Remove infected volunteer plants before planting a new crop",
            "Keep a 30 m gap between new and old cassava fields",
        ],
        "urgency": "moderate",
        "icon": "🍃",
    },
    "cmd": {
        "name": "Cassava Mosaic Disease",
        "type": "Viral disease",
        "pathogen": "African cassava mosaic virus (spread by whitefly Bemisia tabaci)",
        "severity": "high",
        "symptoms": [
            "Light and dark green mosaic pattern on leaves",
            "Leaves curl, shrink and look like a shoe print",
            "Overall plant stunting and poor branching",
            "Severe yield loss, especially with early infection",
        ],
        "treatments": [
            "No chemical cure exists; viruses cannot be cured by spray",
            "Rogue out infected plants weekly in the first 3 months after planting",
            "Do not use cuttings from infected plants",
            "Control the whitefly vector with neem oil spray and yellow sticky traps",
        ],
        "prevention": [
            "Use CMD-resistant or tolerant varieties",
            "Plant virus-free cuttings from a certified source",
            "Control whiteflies from planting to 3 months",
            "Remove weeds around the field that host whiteflies",
        ],
        "urgency": "high",
        "icon": "🌿",
    },
    "healthy": {
        "name": "Healthy Cassava",
        "type": "None",
        "pathogen": "N/A",
        "severity": "none",
        "symptoms": [
            "Green, fully opened leaves without spots",
            "No mosaic, mottle, streak or blight pattern",
            "Steady stem growth and good branching",
        ],
        "treatments": [
            "Continue current field care",
            "Keep monitoring weekly; catch disease early",
            "Maintain weeding and soil moisture",
        ],
        "prevention": [
            "Keep using clean planting material",
            "Remove weeds that host pests and viruses",
            "Avoid injuring plants during field work",
        ],
        "urgency": "low",
        "icon": "✅",
    },
}

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(DISEASE_CLASSES)}
IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}

DISPLAY_NAMES = {cls: DISEASE_DB[cls]["name"] for cls in DISEASE_CLASSES}

# Thresholds used by the app to interpret the model confidence
CONFIDENCE_HIGH = 0.85   # Trust the answer
CONFIDENCE_LOW = 0.70    # Below this, warn the farmer


def get_disease_info(class_name: str) -> dict:
    """Get full disease information by class name."""
    return DISEASE_DB.get(class_name, DISEASE_DB["healthy"])


def confidence_label(confidence: float) -> str:
    """Turn a confidence score into advice text."""
    if confidence >= CONFIDENCE_HIGH:
        return "high"
    if confidence >= CONFIDENCE_LOW:
        return "medium"
    return "low"


def format_treatment_advice(class_name: str, confidence: float) -> str:
    """Format a complete treatment recommendation string."""
    info = get_disease_info(class_name)
    conf = confidence_label(confidence)

    if class_name == "healthy":
        return (
            f"✅ **{info['name']}** (Confidence: {confidence:.1%})\n\n"
            "The leaf looks healthy. No disease detected.\n\n"
            "**Keep doing this:**\n"
            + "\n".join(f"• {t}" for t in info["treatments"])
        )

    if conf == "low":
        warning = (
            "\n\n⚠️ **Low confidence.** The model is not sure. "
            "Do not spray yet. Ask your local agriculture officer "
            "or a plant pathologist to check the plant.\n"
        )
    else:
        warning = ""

    severity_emoji = (
        "🔴" if info["severity"] == "high"
        else "🟠" if info["severity"] == "moderate"
        else "🟢"
    )

    output = (
        f"{info['icon']} **{info['name']}** (Confidence: {confidence:.1%})\n\n"
        f"**Type:** {info['type']}\n"
        f"**Cause:** {info['pathogen']}\n"
        f"**Severity:** {severity_emoji} {info['severity'].upper()}\n"
        f"{warning}\n---\n\n"
        "**🔍 Symptoms to check:**\n"
        + "\n".join(f"• {s}" for s in info["symptoms"])
        + "\n\n---\n\n"
        "**💊 Treatment (act now):**\n"
        + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(info["treatments"]))
        + "\n\n---\n\n"
        "**🛡️ Prevention:**\n"
        + "\n".join(f"• {p}" for p in info["prevention"])
    )

    return output


if __name__ == "__main__":
    print("=" * 60)
    print("CASSAVA DISEASE DATABASE")
    print("=" * 60)
    print(f"Total classes: {len(DISEASE_CLASSES)}")
    for i, cls in enumerate(DISEASE_CLASSES):
        info = DISEASE_DB[cls]
        print(f"  {i}. {info['icon']} {info['name']} ({cls})")
    print()
    print(format_treatment_advice("cmd", 0.91))
    print()
    print(format_treatment_advice("cbb", 0.55))
