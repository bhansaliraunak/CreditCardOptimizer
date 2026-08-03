"""
Intent Extractor.

Parses user prompts to understand what they're asking for.
This helps route the query and build targeted retrieval queries.
"""

import json
import re
from pydantic import BaseModel
from ..config import settings
from ..llm.base import get_llm
from .clarifying_questions import is_broad_query


class ExtractedIntent(BaseModel):
    raw_query: str
    intent_type: str  # "recommendation", "comparison", "devaluation_check", "milestone_check"
    mentioned_card_ids: list[str] = []
    is_about_devaluation: bool = False
    is_about_milestone: bool = False
    is_comparison: bool = False
    # True for generic "best card?"/"which card?" queries with no specific card.
    is_broad_recommendation: bool = False


INTENT_EXTRACTION_PROMPT = """
Extract the user's intent from their query. Output ONLY JSON.

Schema:
{
  "intent_type": "recommendation" | "comparison" | "devaluation_check" | "milestone_check",
  "mentioned_card_ids": ["card_id"],
  "is_about_devaluation": boolean,
  "is_about_milestone": boolean,
  "is_comparison": boolean
}

For card IDs: return the card's slug — lowercase, words separated by underscores.
Examples: "HDFC Millennia" → "hdfc_millennia", "Axis Atlas" → "axis_atlas",
"HSBC TravelOne" → "hsbc_travelone", "Amex Platinum Travel" → "amex_platinum_travel".
If the exact card name is ambiguous, include your best guess slug.
""".strip()


def _normalise_to_slug(name: str) -> str:
    """Convert a card name or partial slug to snake_case slug form."""
    name = name.strip().lower()
    # Replace spaces, hyphens, and runs of non-alphanumeric chars with underscore
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def _validate_card_ids(
    raw_ids: list[str],
    known_ids: list[str],
) -> list[str]:
    """
    Validate LLM-returned card IDs against the live vector store index.

    The LLM is instructed to return slug-format IDs but may return display names
    or close variants. Strategy:
    1. Exact match against known_ids (pass through).
    2. Normalise both sides and try again (catches capitalisation differences).
    3. Prefix match — LLM may return "hdfc_millennia" when the stored ID is
       "hdfc_millennia_credit_card".
    4. Unknown IDs are dropped rather than silently passed through, which
       previously caused RetrievalQuery to filter for a non-existent card_id
       and return zero chunks.

    When known_ids is empty (vector store not yet populated) every ID is
    passed through unchanged so development/test flows are not blocked.
    """
    if not known_ids:
        return [_normalise_to_slug(i) for i in raw_ids]

    known_set = set(known_ids)
    known_normalised = {_normalise_to_slug(k): k for k in known_ids}
    resolved: list[str] = []

    for raw_id in raw_ids:
        slug = _normalise_to_slug(raw_id)

        if raw_id in known_set:
            resolved.append(raw_id)
        elif slug in known_set:
            resolved.append(slug)
        elif slug in known_normalised:
            resolved.append(known_normalised[slug])
        else:
            # Prefix match: "travelone" hits "hsbc_travelone"
            prefix_hits = [k for k in known_ids if slug in k or k in slug]
            if prefix_hits:
                resolved.append(prefix_hits[0])
            # If no match, drop — returning a phantom ID is worse than returning none.

    return resolved


class IntentExtractor:

    def __init__(self):
        self._llm = get_llm(settings.llm_provider)

    async def extract(
        self,
        prompt: str,
        history: list,
        known_card_ids: list[str] | None = None,
    ) -> ExtractedIntent:
        """
        Extract intent from user prompt.

        Args:
            prompt: Current user message.
            history: Prior conversation turns (passed to LLM for context).
            known_card_ids: Card IDs currently indexed in the vector store.
                            When provided, LLM-returned IDs are validated and
                            normalised against this list. Pass the result of
                            VectorStore.get_all_card_ids() from the call site.
        """
        raw = await self._llm.generate(
            system=INTENT_EXTRACTION_PROMPT,
            prompt=prompt,
            max_tokens=300,
        )
        raw = raw.strip().replace("```json", "").replace("```", "")

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return ExtractedIntent(
                raw_query=prompt,
                intent_type="recommendation",
                mentioned_card_ids=[],
                is_about_devaluation="devaluation" in prompt.lower() or "devalue" in prompt.lower(),
                is_about_milestone="milestone" in prompt.lower(),
                is_comparison="compare" in prompt.lower() or "vs" in prompt.lower(),
                is_broad_recommendation=is_broad_query(prompt, []),
            )

        raw_mentioned = data.get("mentioned_card_ids") or []
        mentioned = _validate_card_ids(raw_mentioned, known_card_ids or [])

        return ExtractedIntent(
            raw_query=prompt,
            intent_type=data.get("intent_type", "recommendation"),
            mentioned_card_ids=mentioned,
            is_about_devaluation=data.get("is_about_devaluation", False),
            is_about_milestone=data.get("is_about_milestone", False),
            is_comparison=data.get("is_comparison", False),
            is_broad_recommendation=is_broad_query(prompt, mentioned),
        )

# Made with Bob
