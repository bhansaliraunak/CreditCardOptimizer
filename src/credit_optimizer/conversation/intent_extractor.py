"""
Intent Extractor.

Parses user prompts to understand what they're asking for.
This helps route the query and build targeted retrieval queries.
"""

import json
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
  "mentioned_card_ids": ["card_id"],  // e.g., ["hdfc_millennia", "axis_atlas"]
  "is_about_devaluation": boolean,
  "is_about_milestone": boolean,
  "is_comparison": boolean
}

Card ID mapping:
- "Millennia", "HDFC Millennia" → "hdfc_millennia"
- "Atlas", "Axis Atlas" → "axis_atlas"
""".strip()


class IntentExtractor:

    def __init__(self):
        self._llm = get_llm(settings.llm_provider)

    async def extract(self, prompt: str, history: list) -> ExtractedIntent:
        """Extract intent from user prompt."""
        raw = await self._llm.generate(
            system=INTENT_EXTRACTION_PROMPT,
            prompt=prompt,
            max_tokens=300,
        )
        raw = raw.strip().replace("```json", "").replace("```", "")
        
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback to basic intent
            return ExtractedIntent(
                raw_query=prompt,
                intent_type="recommendation",
                mentioned_card_ids=[],
                is_about_devaluation="devaluation" in prompt.lower() or "devalue" in prompt.lower(),
                is_about_milestone="milestone" in prompt.lower(),
                is_comparison="compare" in prompt.lower() or "vs" in prompt.lower(),
                is_broad_recommendation=is_broad_query(prompt, []),
            )

        mentioned = data.get("mentioned_card_ids", [])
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
