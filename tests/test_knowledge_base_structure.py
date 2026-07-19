"""
Tests for the knowledge-base structure validator
(scripts/validate_knowledge_base.py).

Covers:
* the real, committed knowledge base validates cleanly;
* the validator catches the failure modes onboarding relies on it for
  (missing metadata, unknown enum values, misplaced files, duplicate/missing
  profile.md, fee/tier mismatch warnings).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Load the validator module directly from scripts/ (not an installed package).
_spec = importlib.util.spec_from_file_location(
    "validate_knowledge_base",
    _REPO_ROOT / "scripts" / "validate_knowledge_base.py",
)
vkb = importlib.util.module_from_spec(_spec)
sys.modules["validate_knowledge_base"] = vkb
_spec.loader.exec_module(vkb)


VALID_PROFILE = """---
card_id: test_card
card_name: Test Card
issuer: Test Bank
category: travel
fee_tier: tier_3
document_type: card_profile
joining_fee_inr: 5000
annual_fee_inr: 5000
fee_waiver_criteria: "None"
reward_currency: Points
forex_markup: "2%"
target_persona: "Traveller"
effective_date: 2026-01-01
source: https://example.com
---

# Test Card

## Reward Structure
Earn points.
"""


def _write_card(kb: Path, category_folder: str, slug: str, body: str) -> Path:
    d = kb / "cards" / category_folder / slug
    d.mkdir(parents=True, exist_ok=True)
    p = d / "profile.md"
    p.write_text(body, encoding="utf-8")
    return p


def test_real_knowledge_base_is_valid():
    report = vkb.validate(_REPO_ROOT / "knowledge_base")
    assert report.errors == [], "Committed KB should have no validation errors:\n" + "\n".join(
        report.errors
    )


def test_valid_temp_card_passes(tmp_path):
    _write_card(tmp_path, "travel", "test-card", VALID_PROFILE)
    report = vkb.validate(tmp_path)
    assert report.errors == []


def test_missing_required_field_is_error(tmp_path):
    broken = VALID_PROFILE.replace("issuer: Test Bank\n", "")
    _write_card(tmp_path, "travel", "test-card", broken)
    report = vkb.validate(tmp_path)
    assert any("issuer" in e for e in report.errors)


def test_invalid_category_is_error(tmp_path):
    broken = VALID_PROFILE.replace("category: travel", "category: spaceships")
    _write_card(tmp_path, "travel", "test-card", broken)
    report = vkb.validate(tmp_path)
    assert any("not a valid CardCategory" in e for e in report.errors)


def test_invalid_fee_tier_is_error(tmp_path):
    broken = VALID_PROFILE.replace("fee_tier: tier_3", "fee_tier: tier_9")
    _write_card(tmp_path, "travel", "test-card", broken)
    report = vkb.validate(tmp_path)
    assert any("not a valid FeeTier" in e for e in report.errors)


def test_misplaced_card_is_error(tmp_path):
    # category says travel but the file is under the fuel folder
    _write_card(tmp_path, "fuel", "test-card", VALID_PROFILE)
    report = vkb.validate(tmp_path)
    assert any("expects folder" in e for e in report.errors)


def test_slug_card_id_mismatch_is_error(tmp_path):
    _write_card(tmp_path, "travel", "wrong-slug", VALID_PROFILE)
    report = vkb.validate(tmp_path)
    assert any("does not match card_id" in e for e in report.errors)


def test_missing_profile_is_error(tmp_path):
    # a card folder with only a supplement, no profile.md
    d = tmp_path / "cards" / "travel" / "test-card"
    d.mkdir(parents=True)
    (d / "optimization.md").write_text(
        "---\ncard_id: test_card\ndocument_type: optimization\n---\n\nnotes\n",
        encoding="utf-8",
    )
    report = vkb.validate(tmp_path)
    assert any("no profile.md" in e for e in report.errors)


def test_fee_tier_mismatch_warns_not_errors(tmp_path):
    # tier_1 declared but ₹5000 fee classifies as tier_3
    mismatch = VALID_PROFILE.replace("fee_tier: tier_3", "fee_tier: tier_1")
    _write_card(tmp_path, "travel", "test-card", mismatch)
    report = vkb.validate(tmp_path)
    assert report.errors == []
    assert any("classifies as" in w for w in report.warnings)


def test_write_indexes(tmp_path):
    _write_card(tmp_path, "travel", "test-card", VALID_PROFILE)
    vkb.write_indexes(tmp_path)
    by_cat = (tmp_path / "_generated" / "by-category.md").read_text()
    by_tier = (tmp_path / "_generated" / "by-fee-tier.md").read_text()
    assert "test_card" in by_cat
    assert "test_card" in by_tier
