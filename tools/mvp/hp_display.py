"""The HP floor shared by the replay scripts (owner decision 2026-12-03, issue #5). Display only.

Defender HP is an estimate for an average fighter, so it can run out before a real fighter does. On screen it
therefore stops at 5 until a finish; only at a finish may it go on to 0. The model's own HP
(state_model.consciousness_trace) is unchanged underneath: recovery after an escape, the seconds-of-air estimate and
the finish chance all use it as is.
Same rule in tools/app/rncv_model.js (RNCV.hpShown) and docs/explorer/index.html (hpShown); tools/app/check_screens.py
checks all three. No imports, so the check can load it without OpenCV.
"""
HP_FLOOR = 0.05


def hp_shown(raw, finished=False):
    """HP to draw, 0..1: the model's HP, but never below HP_FLOOR before a finish."""
    return raw if finished else max(HP_FLOOR, raw)


def on_empty(raw, finished=False):
    """True when the model's HP has run out but the defender is still fighting ("running on empty")."""
    return not finished and raw < HP_FLOOR
