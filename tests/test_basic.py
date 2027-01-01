"""
Lightweight tests for the pure-Python parts of the project.
They need no torch and run fast.

Run:
    python -m pytest tests -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from disease_db import (
    DISEASE_CLASSES,
    DISEASE_DB,
    KAGGLE_LABEL_MAP,
    CLASS_TO_IDX,
    confidence_label,
    format_treatment_advice,
    get_disease_info,
)
from translations import DISEASES_BN, UI_BN, get_text


def test_five_classes():
    assert len(DISEASE_CLASSES) == 5
    assert set(DISEASE_CLASSES) == {"cbb", "cbsd", "cgm", "cmd", "healthy"}


def test_kaggle_label_map_covers_all_classes():
    assert set(KAGGLE_LABEL_MAP.values()) == set(DISEASE_CLASSES)
    assert CLASS_TO_IDX == {"cbb": 0, "cbsd": 1, "cgm": 2, "cmd": 3, "healthy": 4}


@pytest.mark.parametrize("class_name", DISEASE_CLASSES)
def test_every_class_has_full_info(class_name):
    info = DISEASE_DB[class_name]
    assert info["name"]
    assert info["type"]
    assert info["symptoms"], f"{class_name} has no symptoms"
    assert info["treatments"], f"{class_name} has no treatments"
    assert info["prevention"], f"{class_name} has no prevention"
    assert info["severity"] in {"none", "low", "moderate", "high"}
    assert info["urgency"] in {"none", "low", "moderate", "high"}


def test_healthy_is_never_severe():
    assert DISEASE_DB["healthy"]["severity"] == "none"


def test_viral_diseases_have_no_cure_note():
    # Every viral class must tell the farmer that sprays do not cure a virus
    for cls in ("cbsd", "cgm", "cmd"):
        assert any(
            "no chemical cure" in t.lower() or "ওষুধ নেই" in t
            for t in DISEASE_DB[cls]["treatments"]
        ), f"{cls} does not say that viruses have no chemical cure"


def test_confidence_labels():
    assert confidence_label(0.95) == "high"
    assert confidence_label(0.75) == "medium"
    assert confidence_label(0.40) == "low"


def test_format_advice_healthy():
    text = format_treatment_advice("healthy", 0.99)
    assert "Healthy" in text
    assert "99.0%" in text


def test_format_advice_low_confidence_warns():
    text = format_treatment_advice("cmd", 0.55)
    assert "Low confidence" in text
    assert "pathologist" in text.lower() or "expert" in text.lower()


def test_format_advice_high_confidence_no_warning():
    text = format_treatment_advice("cmd", 0.93)
    assert "Low confidence" not in text


def test_bengali_covers_all_classes():
    for cls in DISEASE_CLASSES:
        assert cls in DISEASES_BN, f"missing Bengali translation for {cls}"
        assert DISEASES_BN[cls]["name"]
        assert DISEASES_BN[cls]["treatments"]


def test_ui_text_both_languages():
    assert get_text("title", "en") == "Cassava Disease Detector"
    assert get_text("title", "bn") == UI_BN["title"]
    assert get_text("title", "de") == "Cassava Disease Detector"  # fallback


def test_seasons_table():
    from seasons import SEASONS, get_season

    assert len(SEASONS) == 4
    # Every month 1-12 is covered exactly once
    covered = [m for s in SEASONS.values() for m in s["months"]]
    assert sorted(covered) == list(range(1, 13))
    key, season = get_season(1)
    assert key == "winter"
    key, season = get_season(6)
    assert key == "monsoon"
