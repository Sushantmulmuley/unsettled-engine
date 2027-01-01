"""
Model proposes, code decides.
Checks one AI label against the codebook and against the original text.
Nothing is silently repaired: a bad label is rejected with a reason, and counted.
The same rules are written again in netlify/functions/label.js for the live "try it" box.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "data", "codebook.json"), encoding="utf-8") as f:
    CB = json.load(f)["fields"]

REQUIRED = ["relevance_to_metric", "journey_stage", "themes", "group_type",
            "mentions_delay", "mentions_paid_outside_app", "who_speaks",
            "unmet_need_text", "quote", "confidence"] + ['group_size', 'amount_band', 'expectation_after_adding', 'said_outside_app', 'who_is_slow']


def norm(s):
    """Light normalisation so smart quotes or double spaces do not fail a real quote."""
    s = (s or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


def validate(label, source_text):
    """Returns (ok, reasons). reasons is a list of short codes."""
    why = []
    if not isinstance(label, dict):
        return False, ["not_an_object"]
    for k in REQUIRED:
        if k not in label:
            why.append(f"missing:{k}")
    if why:
        return False, why

    for field in ["relevance_to_metric", "journey_stage", "group_type",
                  "mentions_delay", "mentions_paid_outside_app", "who_speaks", "confidence"] + ['group_size', 'amount_band', 'expectation_after_adding', 'said_outside_app', 'who_is_slow']:
        if label[field] not in CB[field]:
            why.append(f"bad_value:{field}")

    themes = label["themes"]
    if not isinstance(themes, list) or len(themes) > 3 or len(set(themes)) != len(themes):
        why.append("bad_themes_shape")
    elif any(t not in CB["themes"] for t in themes):
        why.append("unknown_theme")

    if label["relevance_to_metric"] == "none" and themes:
        why.append("themes_with_none")
    if label["relevance_to_metric"] != "none" and not themes:
        why.append("relevant_but_no_theme")

    quote = label["quote"] or ""
    if label["relevance_to_metric"] != "none":
        words = len(quote.split())
        if words == 0 or words > 25:
            why.append("quote_length")
        elif norm(quote) not in norm(source_text):
            why.append("quote_not_verbatim")

    if len((label["unmet_need_text"] or "").split()) > 15:
        why.append("unmet_need_too_long")

    return (not why), why


if __name__ == "__main__":
    text = "I owe my flatmate for rent but I only pay when my salary comes in. Asking him feels awkward."
    good = {"relevance_to_metric": "direct", "journey_stage": "waiting_between_add_and_settle",
            "themes": ["cash_timing_or_budget", "social_awkwardness"], "group_type": "flatmates",
            "mentions_delay": "yes", "mentions_paid_outside_app": "unclear", "who_speaks": "person_who_owes",
            "unmet_need_text": "", "quote": "I only pay when my salary comes in", "confidence": "high",
            "group_size": "unclear", "amount_band": "unclear", "expectation_after_adding": "not_stated",
            "said_outside_app": "yes", "who_is_slow": "person_who_owes"}
    tests = [
        ("good label", good, True),
        ("invented quote", {**good, "quote": "I never pay anyone on time"}, False),
        ("unknown theme", {**good, "themes": ["vibes"]}, False),
        ("too many themes", {**good, "themes": ["cash_timing_or_budget", "social_awkwardness", "other", "add_friction"]}, False),
        ("themes with none", {**good, "relevance_to_metric": "none"}, False),
        ("missing field", {k: v for k, v in good.items() if k != "quote"}, False),
        ("smart quote still ok", {**good, "quote": "I only pay when my salary comes in"}, True),
        ("long quote", {**good, "quote": " ".join(["word"] * 30)}, False),
        ("none with empty quote ok", {**good, "relevance_to_metric": "none", "themes": [], "quote": ""}, True),
    ]
    bad = 0
    for name, lab, expect in tests:
        ok, why = validate(lab, text)
        flag = "PASS" if ok == expect else "FAIL"
        bad += flag == "FAIL"
        print(f"{flag}  {name:26s} -> ok={ok} {why}")
    print("ALL TESTS PASS" if bad == 0 else f"{bad} TEST(S) FAILED")
