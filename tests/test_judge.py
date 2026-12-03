"""Tests for the retrieval-augmented judge, the synthetic Ardook Data generator and the Week 9 rule fixes.

None of these load a model or call a server.
"""

import random
import sys
from pathlib import Path

import pytest

from ardook_grants.checklist import apply_word_guards
from ardook_grants.judge import Example, judge_prompt, vote
from ardook_grants.profile import ARDOOK_DATA_PROFILE, load_profile
from ardook_grants.rules import classify_location, screen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_synthetic_ardook_data as synth  # noqa: E402


def test_vote_majority_and_share():
    answers = [{"fit": "High"}, {"fit": "High", "reason": "r"}, {"fit": "Low"}]
    fit, share, _ = vote(answers)
    assert fit == "High" and share == pytest.approx(2 / 3)


def test_vote_tie_goes_to_moderate_then_lower():
    assert vote([{"fit": "High"}, {"fit": "Moderate"}])[0] == "Moderate"
    assert vote([{"fit": "High"}, {"fit": "Low"}])[0] == "Low"


def test_vote_ignores_invalid_answers():
    assert vote([{"_error": "bad json"}, {"fit": "nonsense"}]) == (None, 0.0, "")
    assert vote([{"_error": "x"}, {"fit": "Strong", "reason": "ok"}])[0] == "High"  # sheet words map to tiers


def test_prompt_contains_examples_and_grant():
    ex = [Example("Program: A", "High", "AI startups", "sponsor")]
    p = judge_prompt("Program: B", "profile text", ex)
    assert "Program: A" in p and "Rating: High (AI startups)" in p and p.rstrip().endswith("Program: B")


def test_synthetic_gold_labels_follow_the_facts():
    rng = random.Random(0)
    for _ in range(200):
        facts = synth.sample_facts(rng)
        label, decisive = synth.gold(facts)
        if facts["bad_slot"]:
            assert label == "Low" and decisive.startswith(facts["bad_slot"])
        else:
            assert label == {"core": "High", "adjacent": "Moderate", "off": "Low"}[facts["theme_kind"]]


def test_synthetic_validation_needs_the_deciding_words():
    facts = {"theme": ("AI startups", r"\bAI\b"), "applicant": ("nonprofits only", r"nonprofit"), "geo": ("x", None),
             "stage": ("x", None), "bad_slot": "applicant"}
    good = "Program: P\nType: Grant\nAmount / Benefit: $1\nCore Requirements: AI projects by nonprofit groups only."
    assert synth.valid(good, facts)
    assert not synth.valid(good.replace("nonprofit", "community"), facts)  # dropped the deciding fact
    assert not synth.valid(good + " Ardook", facts)  # names the test subject


def test_nonprofit_answer_dropped_without_nonprofit_wording():
    facts = {"applicant_types": ["nonprofit", "for-profit company"]}
    problems = apply_word_guards(facts, "Women-led startups with an MVP; seed stage")
    assert facts["applicant_types"] == ["for-profit company"] and problems


def test_nonprofit_answer_kept_when_stated():
    facts = {"applicant_types": ["nonprofit"]}
    apply_word_guards(facts, "Open to registered 501(c)(3) organizations")
    assert facts["applicant_types"] == ["nonprofit"]


@pytest.fixture
def data_profile():
    return load_profile(ARDOOK_DATA_PROFILE)


@pytest.mark.parametrize("place", ["California", "SF", "San Francisco Bay Area"])
def test_operating_places_count_as_eligible_locations(data_profile, place):
    assert classify_location(place, data_profile) == "eligible"
    assert screen("X", {"applicant_countries": [place]}, data_profile).status != "Not a lead"


def test_other_states_still_excluded(data_profile):
    assert screen("X", {"applicant_countries": ["Kenya"]}, data_profile).status == "Not a lead"


# ---------------------------------------------------------------- the alignment definition of Fit

def test_alignment_reads_conditional_sheet_ratings():
    from ardook_grants.data import map_alignment
    assert map_alignment("Strong") == "High" and map_alignment("Weak–Moderate") == "Moderate"
    assert map_alignment("Excellent only if nonprofit") == "High"
    assert map_alignment("Strong thematic fit; low practical fit") == "High"
    assert map_alignment("Moderate–Strong") is None  # spans two tiers
    assert map_alignment("Strong if novel R&D; otherwise Moderate") is None  # two-way


def test_alignment_relabels_synthetic_examples_by_theme(tmp_path):
    from ardook_grants.judge import synthetic_examples
    csv_path = tmp_path / "s.csv"
    csv_path.write_text("text,label,theme,decisive,split\n"
                        "\"Program: A\",Low,core,\"applicant: nonprofits only\",pool\n"
                        "\"Program: B\",Moderate,adjacent,\"theme (adjacent): small business\",pool\n")
    lead = synthetic_examples(csv_path)
    align = synthetic_examples(csv_path, definition="alignment")
    assert [e.label for e in lead] == ["Low", "Moderate"]
    assert [e.label for e in align] == ["High", "Moderate"]
    assert "concern: applicant: nonprofits only" in align[0].reason


def test_sponsor_priority_and_leave_one_out():
    from ardook_grants.judge import Retriever
    import numpy as np
    ex = [Example(f"Program: S{i}", "High", "", "synthetic") for i in range(5)] + [Example("Program: P", "Moderate", "", "sponsor")]
    r = Retriever.__new__(Retriever)
    r.examples, r.matrix = ex, np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]])
    r.embed = lambda texts: np.array([[1.0, 0.1]])
    assert all(e.source == "synthetic" for e in r.top_k("Program: new", 3))
    assert [e.source for e in r.top_k("Program: new", 3, min_sponsor=1)].count("sponsor") == 1
    assert "Program: S0" not in [e.text for e in r.top_k("Program: S0", 5)]  # never its own example


def test_lead_definition_keeps_its_cache_keys():
    # The reported results replay from cached answers keyed by the lead prompt; the alignment one must differ.
    import hashlib
    from ardook_grants.judge import JUDGE_INSTRUCTIONS, Judge
    class R:
        def top_k(self, text, k, min_sponsor=0):
            return []
    lead = Judge(None, None, "profile", R(), k=0).requests("Program: X")[0]
    align = Judge(None, None, "## Lead rules\nx", R(), k=0, definition="alignment").requests("Program: X")[0]
    assert lead[0].startswith(hashlib.sha256((JUDGE_INSTRUCTIONS + lead[1]).encode()).hexdigest()[:12])
    assert align[0][:12] != lead[0][:12] and "Eligibility notes" in align[1]
