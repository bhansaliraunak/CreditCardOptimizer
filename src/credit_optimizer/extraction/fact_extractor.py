"""
Structured Fact Extractor.

Uses LLM to parse retrieved text chunks into typed ExtractedCardFacts.

Design:
- LLM is given the retrieved context + a strict JSON schema
- LLM outputs JSON only — no prose
- JSON is validated by Pydantic
- If extraction fails, we fall back to conservative defaults and flag uncertainty

This is the second LLM call in the system (first is intent extraction).
Both LLM calls are in the SUPPORT layer, not the reasoning layer.
"""

import json
import re
import structlog
from .fact_schema import ExtractedCardFacts, EarnRate, RedemptionValue, MilestoneRule, RewardExclusion, ActiveOffer
from ..config import settings
from ..retrieval.retriever import RetrievalResult
from ..llm.base import get_llm

log = structlog.get_logger()


EXTRACTION_SYSTEM_PROMPT = """
You are a financial data extraction engine. You parse credit card reward documentation
into structured JSON. You extract ONLY what is explicitly stated in the provided text.
You do NOT infer, estimate, or assume. If a field is not stated, omit it or use null.

Output ONLY valid JSON conforming to the schema below. No prose. No markdown. No explanation.

Schema:
{
  "card_id": "string",
  "card_name": "string",
  "annual_fee_inr": number,
  "earn_rates": [
    {"category": "string", "points_per_100_inr": number, "reward_unit": "string", "effective_date": "YYYY-MM-DD"}
  ],
  "redemption_values": [
    {"path_id": "string", "path_description": "string", "value_per_point_inr": number, "minimum_points": number, "conditions": ["string"]}
  ],
  "milestones": [
    {"milestone_id": "string", "threshold_inr": number, "benefit_description": "string", "benefit_value_inr": number, "resets": "string"}
  ],
  "exclusions": ["category_string"],
  "offers": [
    {"merchant": "string", "discount_pct": number, "cap_inr": number, "valid_until": "YYYY-MM-DD"}
  ]
}

If the text contains an UPDATE (devaluation, enhancement), extract the NEW values — not the old ones.
Mark updated fields with the new effective_date from the update document.
""".strip()


def _repair_truncated_json(raw: str) -> dict | None:
    """
    Attempt to recover a JSON object truncated by a token limit.

    Strategy: walk the string tracking open braces/brackets and whether we are
    inside a string literal.  At the end of the string, close any open
    structures in reverse order and re-parse.  If the result still fails to
    parse, return None so the caller can fall back to empty facts.

    Only scalar top-level fields that were fully written before truncation are
    preserved — incomplete inner arrays are closed as empty `[]`.
    """
    depth_stack: list[str] = []   # tracks '{' and '[' openers
    in_string = False
    escape_next = False

    for ch in raw:
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '{':
            depth_stack.append('}')
        elif ch == '[':
            depth_stack.append(']')
        elif ch in ('}', ']'):
            if depth_stack and depth_stack[-1] == ch:
                depth_stack.pop()

    if not depth_stack and not in_string:
        # Already balanced — the parse failure was not due to truncation.
        return None

    # Close open structures in reverse order, trimming any trailing comma first
    # so we don't produce {"key": "value",} which is also invalid.
    candidate = raw.rstrip().rstrip(',')
    if in_string:
        # Truncation happened inside a string literal — close the string then
        # trim back to the last structural boundary (, or { or [) so we don't
        # emit a partial string value that poisons the enclosing object.
        for i in range(len(candidate) - 1, -1, -1):
            if candidate[i] in (',', '{', '['):
                candidate = candidate[:i] if candidate[i] == ',' else candidate[:i + 1]
                break
    candidate += ''.join(reversed(depth_stack))

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None



class FactExtractor:

    def __init__(self):
        self._llm = get_llm(settings.llm_provider)

    async def extract(
        self,
        card_id: str,
        retrieval_result: RetrievalResult,
    ) -> ExtractedCardFacts:
        """
        Extract structured card facts from retrieved chunks.
        """
        # Cap to top 6 chunks to keep context focused for the LLM
        capped_result = retrieval_result.model_copy(
            update={"primary_chunks": retrieval_result.primary_chunks[:6]}
        )
        context = capped_result.as_context_string()
        # Include card_id in prompt so model always has a name fallback
        prompt = f"Card ID: {card_id}\nCard name (use this if not found in text): {card_id.replace('_', ' ').title()}\n\nRetrieved documentation:\n\n{context}\n\nExtract all facts. The card_name field is REQUIRED — use the card name from the documentation or the hint above."

        raw = await self._llm.generate(
            system=EXTRACTION_SYSTEM_PROMPT,
            prompt=prompt,
            max_tokens=4096,
        )

        # Aggressive JSON cleaning — same pattern as intent_extractor.
        raw = re.sub(r'^```(?:json)?\s*', '', raw.strip(), flags=re.IGNORECASE)
        raw = re.sub(r'\s*```$', '', raw)
        start = raw.find('{')
        end   = raw.rfind('}')
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # The response was likely truncated mid-object by the token limit.
            # Attempt recovery by counting unclosed brackets and appending the
            # minimum closing characters needed to produce valid JSON, then
            # re-parse.  Only the already-complete top-level fields are used —
            # incomplete inner arrays are naturally empty after truncation repair.
            data = _repair_truncated_json(raw)
            if data is None:
                log.warning("fact_extraction_parse_failure", card_id=card_id,
                            raw_preview=raw[:200])
                return self._fallback_facts(card_id)
            log.info("fact_extraction_truncation_repaired", card_id=card_id,
                     raw_len=len(raw))

        # Determine freshness from most recent chunk
        all_chunks = retrieval_result.primary_chunks + retrieval_result.context_chunks
        dates = [c.effective_date for c in all_chunks]
        freshest_date = max(dates) if dates else "unknown"
        has_update = any(
            c.collection.value == "card_updates" for c in all_chunks
        )

        chunk_ids = [c.chunk_id for c in all_chunks]

        return ExtractedCardFacts(
            card_id=card_id,
            card_name=data.get("card_name") or card_id,
            earn_rates=[
                EarnRate(
                    card_id=card_id,
                    category=str(r["category"]) if r.get("category") else "",
                    points_per_100_inr=float(r["points_per_100_inr"]) if r.get("points_per_100_inr") is not None else 0.0,
                    reward_unit=str(r.get("reward_unit", "points")),
                    effective_date=str(r.get("effective_date", freshest_date)),
                    source_chunk_id=chunk_ids[0] if chunk_ids else "",
                )
                for r in data.get("earn_rates", [])
            ],
            redemption_values=[
                RedemptionValue(
                    card_id=card_id,
                    path_id=r.get("path_id") or f"path_{i}",
                    path_description=r.get("path_description") or "",
                    value_per_point_inr=float(r["value_per_point_inr"]) if r.get("value_per_point_inr") is not None else 0.0,
                    minimum_points=int(r.get("minimum_points") or 0),
                    conditions=[str(c) for c in (r.get("conditions") or [])],
                    effective_date=freshest_date,
                    source_chunk_id=chunk_ids[0] if chunk_ids else "",
                )
                for i, r in enumerate(data.get("redemption_values") or [])
            ],
            milestones=[
                MilestoneRule(
                    card_id=card_id,
                    milestone_id=m.get("milestone_id") or f"milestone_{i}",
                    threshold_inr=int(m.get("threshold_inr") or 0),
                    benefit_description=m.get("benefit_description") or "",
                    benefit_value_inr=m.get("benefit_value_inr") or 0,
                    resets=m.get("resets") or "annual",
                    effective_date=freshest_date,
                    source_chunk_id=chunk_ids[0] if chunk_ids else "",
                )
                for i, m in enumerate(data.get("milestones") or [])
            ],
            exclusions=[
                RewardExclusion(
                    card_id=card_id,
                    excluded_category=cat if isinstance(cat, str) else cat.get("category_string", str(cat)),
                    source_chunk_id=chunk_ids[0] if chunk_ids else ""
                )
                for cat in data.get("exclusions", [])
            ],
            offers=[
                ActiveOffer(
                    card_id=card_id,
                    merchant=str(o["merchant"]) if o.get("merchant") else "",
                    discount_pct=float(o.get("discount_pct") or 0),
                    cap_inr=float(o.get("cap_inr") or 0),
                    valid_until=str(o.get("valid_until", "")),
                    source_chunk_id=chunk_ids[0] if chunk_ids else "",
                )
                for o in data.get("offers", [])
            ],
            annual_fee_inr=data.get("annual_fee_inr") or 0,
            data_freshness_date=freshest_date,
            has_recent_update=has_update,
            source_chunk_ids=chunk_ids,
        )

    def _fallback_facts(self, card_id: str) -> ExtractedCardFacts:
        return ExtractedCardFacts(
            card_id=card_id, card_name=card_id,
            earn_rates=[], redemption_values=[], milestones=[],
            exclusions=[], offers=[], annual_fee_inr=0,
            data_freshness_date="unknown", has_recent_update=False,
            source_chunk_ids=[],
        )

# Made with Bob
