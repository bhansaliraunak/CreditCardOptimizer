"""
Intent Extractor.

Parses user prompts to understand what they're asking for.
This helps route the query and build targeted retrieval queries.
"""

import json
import re
import structlog
from pydantic import BaseModel
from ..config import settings
from ..llm.base import get_llm
from .clarifying_questions import is_broad_query
from ..resolution.card_resolver import CardAliasIndex

log = structlog.get_logger()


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
  "intent_type": "recommendation" | "comparison" | "devaluation_check" | "milestone_check" | "eligibility",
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
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def _build_resolver(known_card_ids: list[str]) -> CardAliasIndex:
    """Build a CardAliasIndex from a plain list of card_id strings."""
    return CardAliasIndex.from_card_ids(known_card_ids)


def _validate_card_ids(
    raw_ids: list[str],
    known_ids: list[str],
) -> list[str]:
    """
    Validate and normalise LLM-returned card IDs against the live index.

    Uses CardAliasIndex for robust partial-name resolution (e.g. "Travel One"
    → "hsbc_travelone").  Falls back to slug normalisation when the vector
    store is not yet populated so dev/test flows are never blocked.
    """
    if not known_ids:
        return [_normalise_to_slug(i) for i in raw_ids]

    resolver = _build_resolver(known_ids)
    resolved: list[str] = []
    for raw_id in raw_ids:
        hit = resolver.resolve(raw_id)
        if hit:
            resolved.append(hit)
        # No match → drop; a phantom card_id produces zero chunks, which is worse.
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

        # --- JSON cleaning -------------------------------------------------
        # Strip markdown fences (```json ... ``` or plain ``` ... ```)
        raw = re.sub(r'^```(?:json)?\s*', '', raw.strip(), flags=re.IGNORECASE)
        raw = re.sub(r'\s*```$', '', raw)
        # Discard any prose the model emitted before the first '{' or after '}'
        start = raw.find('{')
        end   = raw.rfind('}')
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]
        # -------------------------------------------------------------------

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}

        # --- Card ID resolution --------------------------------------------
        # Always try the alias resolver first — it is deterministic and unaffected
        # by LLM output quality.  Only fall back to LLM-returned IDs when the
        # resolver finds nothing (e.g. the card was never ingested).
        mentioned: list[str] = []
        if known_card_ids:
            resolver = _build_resolver(known_card_ids)
            detected = resolver.extract_from_text(prompt)
            log.debug(
                "alias_resolver_extracted",
                detected=detected,
                known_card_count=len(known_card_ids),
                prompt_preview=prompt[:60],
            )
            if detected:
                mentioned = detected
        if not mentioned:
            raw_mentioned = data.get("mentioned_card_ids") or []
            log.debug(
                "llm_card_ids_fallback",
                llm_raw=raw_mentioned,
                prompt_preview=prompt[:60],
            )
            mentioned = _validate_card_ids(raw_mentioned, known_card_ids or [])
        # -------------------------------------------------------------------

        # --- Intent type ---------------------------------------------------
        # Use the LLM value when it returns a known type; otherwise fall back
        # to a cheap keyword heuristic so routing never silently defaults to
        # "recommendation" on a parse failure.
        _VALID_TYPES = {"recommendation", "comparison", "eligibility",
                        "devaluation_check", "milestone_check"}
        intent_type = data.get("intent_type", "")
        if intent_type not in _VALID_TYPES:
            prompt_lower = prompt.lower()
            if any(w in prompt_lower for w in ("eligible", "eligib", "salary", "income", "qualify")):
                intent_type = "eligibility"
            elif "compare" in prompt_lower or " vs " in prompt_lower:
                intent_type = "comparison"
            elif "devaluation" in prompt_lower or "devalue" in prompt_lower:
                intent_type = "devaluation_check"
            elif "milestone" in prompt_lower:
                intent_type = "milestone_check"
            else:
                intent_type = "recommendation"
        # -------------------------------------------------------------------

        prompt_lower = prompt.lower()
        return ExtractedIntent(
            raw_query=prompt,
            intent_type=intent_type,
            mentioned_card_ids=list(dict.fromkeys(mentioned)),  # deduplicate, preserve order
            is_about_devaluation=data.get("is_about_devaluation", False) or "devaluation" in prompt_lower or "devalue" in prompt_lower,
            is_about_milestone=data.get("is_about_milestone", False) or "milestone" in prompt_lower,
            is_comparison=data.get("is_comparison", False) or "compare" in prompt_lower or " vs " in prompt_lower,
            is_broad_recommendation=is_broad_query(prompt, mentioned),
        )

# Made with Bob
