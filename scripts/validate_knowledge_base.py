#!/usr/bin/env python3
"""
Knowledge-base structure & metadata validator.

Enforces the layout defined in docs/KNOWLEDGE_BASE_DESIGN.md:

* every card lives at ``cards/<category>/<slug>/profile.md`` with complete,
  schema-valid front matter;
* ``category`` / ``fee_tier`` are valid enum values from
  ``credit_optimizer.classification`` and the file sits in the folder its
  ``category`` declares;
* the folder slug and ``card_id`` agree (modulo ``-``/``_``);
* exactly one ``profile.md`` per card folder;
* reference / update / offer files carry their lighter required schemas.

It also emits a WARNING (not an error) when the declared ``fee_tier`` disagrees
with ``classify_fee_tier(joining_fee_inr, annual_fee_inr)``.

Usage:
    python scripts/validate_knowledge_base.py [--kb PATH] [--write-index]

Exit code is non-zero if any errors are found, so it doubles as a CI gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Make credit_optimizer importable whether run from repo root or elsewhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from credit_optimizer.classification import (  # noqa: E402
    CardCategory,
    FeeTier,
    classify_fee_tier,
)

DEFAULT_KB = _REPO_ROOT / "knowledge_base"

# category enum value <-> folder slug is a pure transform, so it can never rot.
def category_to_folder(value: str) -> str:
    return value.replace("_", "-")


def folder_to_category(folder: str) -> str:
    return folder.replace("-", "_")


VALID_CATEGORIES = {c.value for c in CardCategory}
VALID_FEE_TIERS = {t.value for t in FeeTier}

REQUIRED_CARD_FIELDS = [
    "card_id",
    "card_name",
    "issuer",
    "category",
    "fee_tier",
    "document_type",
    "joining_fee_inr",
    "annual_fee_inr",
    "fee_waiver_criteria",
    "reward_currency",
    "forex_markup",
    "target_persona",
    "effective_date",
    "source",
]


def parse_front_matter(path: Path) -> Optional[Dict[str, Any]]:
    """Return the YAML front-matter dict, or None if the file has none."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return None
    end = text.find("---", 3)
    if end == -1:
        return None
    block = text[3:end]
    data = yaml.safe_load(block)
    return data if isinstance(data, dict) else {}


def _slugs_match(slug: str, card_id: str) -> bool:
    return slug.replace("-", "_") == str(card_id).replace("-", "_")


def _rel(path: Path) -> str:
    """Human-friendly path for messages, robust to KBs outside the repo."""
    try:
        return str(path.relative_to(DEFAULT_KB.parent))
    except ValueError:
        return str(path)


class Report:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def validate_card_profile(path: Path, category_folder: str, report: Report) -> None:
    rel = _rel(path)
    fm = parse_front_matter(path)
    if fm is None:
        report.error(f"{rel}: missing YAML front matter")
        return

    # Required fields present & non-empty
    for field in REQUIRED_CARD_FIELDS:
        if field not in fm or fm[field] in (None, "", []):
            report.error(f"{rel}: missing/empty required field '{field}'")

    category = fm.get("category")
    fee_tier = fm.get("fee_tier")

    # Enum validity
    if category is not None and category not in VALID_CATEGORIES:
        report.error(
            f"{rel}: category '{category}' is not a valid CardCategory "
            f"({sorted(VALID_CATEGORIES)})"
        )
    if fee_tier is not None and fee_tier not in VALID_FEE_TIERS:
        report.error(
            f"{rel}: fee_tier '{fee_tier}' is not a valid FeeTier "
            f"({sorted(VALID_FEE_TIERS)})"
        )

    # File is in the folder its category declares
    if category in VALID_CATEGORIES:
        expected_folder = category_to_folder(category)
        if category_folder != expected_folder:
            report.error(
                f"{rel}: category '{category}' expects folder "
                f"'cards/{expected_folder}/' but file is under "
                f"'cards/{category_folder}/'"
            )

    # Slug <-> card_id agreement
    slug = path.parent.name
    card_id = fm.get("card_id")
    if card_id and not _slugs_match(slug, card_id):
        report.error(
            f"{rel}: folder slug '{slug}' does not match card_id '{card_id}'"
        )

    # document_type sanity
    if fm.get("document_type") not in (None, "card_profile", "base_rewards"):
        report.warn(
            f"{rel}: profile.md has document_type "
            f"'{fm.get('document_type')}' (expected 'card_profile')"
        )

    # Warn on fee/tier mismatch (does not fail the build)
    joining = fm.get("joining_fee_inr")
    annual = fm.get("annual_fee_inr")
    if fee_tier in VALID_FEE_TIERS and _is_number(joining) and _is_number(annual):
        computed = classify_fee_tier(float(joining), float(annual)).value
        if computed != fee_tier:
            report.warn(
                f"{rel}: declared fee_tier '{fee_tier}' but joining={joining}/"
                f"annual={annual} classifies as '{computed}'"
            )


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_card_supplement(path: Path, report: Report) -> None:
    rel = _rel(path)
    fm = parse_front_matter(path)
    if fm is None:
        report.error(f"{rel}: card supplement missing front matter")
        return
    if not fm.get("card_id"):
        report.error(f"{rel}: card supplement missing 'card_id'")
    cat = fm.get("category")
    if cat is not None and cat not in VALID_CATEGORIES:
        report.error(f"{rel}: invalid category '{cat}'")


def validate_reference(path: Path, report: Report) -> None:
    rel = _rel(path)
    fm = parse_front_matter(path)
    if fm is None:
        report.error(f"{rel}: reference file missing front matter")
        return
    if fm.get("document_type") != "reference":
        report.error(f"{rel}: reference file must set document_type: reference")
    if not fm.get("reference_type"):
        report.error(f"{rel}: reference file missing 'reference_type'")


def validate_dated(path: Path, report: Report, expected_types: Tuple[str, ...]) -> None:
    rel = _rel(path)
    fm = parse_front_matter(path)
    if fm is None:
        report.error(f"{rel}: missing front matter")
        return
    if not fm.get("card_id"):
        report.error(f"{rel}: missing 'card_id'")
    if fm.get("document_type") not in expected_types:
        report.error(
            f"{rel}: document_type '{fm.get('document_type')}' not in {expected_types}"
        )


def collect_cards(kb: Path) -> List[Dict[str, Any]]:
    """Return parsed metadata for every card profile (for indexing)."""
    cards = []
    for profile in sorted((kb / "cards").rglob("profile.md")):
        fm = parse_front_matter(profile) or {}
        fm["_path"] = str(profile.relative_to(kb))
        cards.append(fm)
    return cards


def validate(kb: Path) -> Report:
    report = Report()
    cards_dir = kb / "cards"

    if not cards_dir.exists():
        report.error(f"cards/ directory not found under {kb}")
        return report

    # Card sub-tree: cards/<category>/<slug>/<files>
    for category_dir in sorted(p for p in cards_dir.iterdir() if p.is_dir()):
        category_folder = category_dir.name
        if folder_to_category(category_folder) not in VALID_CATEGORIES:
            report.error(
                f"cards/{category_folder}/ is not a valid category folder"
            )
            continue

        for card_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
            md_files = sorted(card_dir.glob("*.md"))
            profiles = [p for p in md_files if p.name == "profile.md"]
            if len(profiles) == 0:
                report.error(
                    f"cards/{category_folder}/{card_dir.name}/ has no profile.md"
                )
            elif len(profiles) > 1:
                report.error(
                    f"cards/{category_folder}/{card_dir.name}/ has multiple profile.md"
                )
            for p in profiles:
                validate_card_profile(p, category_folder, report)
            for p in md_files:
                if p.name != "profile.md":
                    validate_card_supplement(p, report)

    # Reference sub-tree
    ref_dir = kb / "reference"
    if ref_dir.exists():
        for p in sorted(ref_dir.rglob("*.md")):
            validate_reference(p, report)

    # Updates & offers
    for p in sorted((kb / "updates").rglob("*.md")) if (kb / "updates").exists() else []:
        validate_dated(p, report, ("policy_update", "milestone"))
    for p in sorted((kb / "offers").rglob("*.md")) if (kb / "offers").exists() else []:
        validate_dated(p, report, ("limited_offer",))

    return report


def write_indexes(kb: Path) -> None:
    """(Re)generate the browse-by-category and browse-by-fee-tier indexes."""
    cards = collect_cards(kb)
    gen = kb / "_generated"
    gen.mkdir(exist_ok=True)

    # By category
    by_cat: Dict[str, List[Dict[str, Any]]] = {c.value: [] for c in CardCategory}
    for card in cards:
        by_cat.setdefault(card.get("category", "unknown"), []).append(card)
    lines = ["# Cards by Category", "", "_Auto-generated. Do not hand-edit._", ""]
    for cat in CardCategory:
        entries = by_cat.get(cat.value, [])
        lines.append(f"## {cat.label} (`{cat.value}`)")
        if not entries:
            lines.append("- _(none yet)_")
        for c in sorted(entries, key=lambda x: x.get("card_id", "")):
            lines.append(
                f"- **{c.get('card_name', c.get('card_id'))}** "
                f"(`{c.get('card_id')}`, {c.get('fee_tier')}) — `{c['_path']}`"
            )
        lines.append("")
    (gen / "by-category.md").write_text("\n".join(lines), encoding="utf-8")

    # By fee tier
    by_tier: Dict[str, List[Dict[str, Any]]] = {t.value: [] for t in FeeTier}
    for card in cards:
        by_tier.setdefault(card.get("fee_tier", "unknown"), []).append(card)
    lines = ["# Cards by Fee Tier", "", "_Auto-generated. Do not hand-edit._", ""]
    for tier in FeeTier:
        entries = by_tier.get(tier.value, [])
        lines.append(f"## {tier.label} — {tier.fee_range_label} (`{tier.value}`)")
        if not entries:
            lines.append("- _(none yet)_")
        for c in sorted(entries, key=lambda x: x.get("card_id", "")):
            lines.append(
                f"- **{c.get('card_name', c.get('card_id'))}** "
                f"(`{c.get('card_id')}`, {c.get('category')}) — `{c['_path']}`"
            )
        lines.append("")
    (gen / "by-fee-tier.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate the credit-card knowledge base")
    ap.add_argument("--kb", default=str(DEFAULT_KB), help="Path to knowledge_base/")
    ap.add_argument(
        "--write-index",
        action="store_true",
        help="Regenerate _generated/ browse indexes after validation",
    )
    args = ap.parse_args()

    kb = Path(args.kb)
    report = validate(kb)

    for w in report.warnings:
        print(f"⚠️  WARN  {w}")
    for e in report.errors:
        print(f"❌ ERROR {e}")

    if args.write_index and not report.errors:
        write_indexes(kb)
        print("📇 Regenerated _generated/by-category.md and by-fee-tier.md")

    if report.errors:
        print(f"\n{len(report.errors)} error(s), {len(report.warnings)} warning(s).")
        return 1
    print(f"\n✅ Knowledge base valid ({len(report.warnings)} warning(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
