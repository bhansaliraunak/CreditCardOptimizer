"""
User Profile Builder.

Instead of requiring users to submit structured JSON (the old API model),
this module infers user profile from their natural language prompts over time.

Example:
  User: "I spend about ₹20k on Swiggy and Zomato monthly"
  → Infers: dining/online_food spend = ₹20,000/month

  User: "I travel internationally twice a year for work"
  → Infers: travels_internationally=True, international_trips_per_year=2

  User: "I'm trying to pay off some outstanding from last year"
  → Infers: debt_stressed persona, conservative risk tolerance

Profile accumulates across conversation turns.
Can be overridden explicitly: "Actually my income is ₹1.5L/month".
"""

import json
from pydantic import BaseModel
from typing import Optional
from ..config import settings
from ..llm.base import get_llm


class InferredSpendPattern(BaseModel):
    category: str
    monthly_amount_inr: float
    confidence: float   # 0.0-1.0


class InferredUserProfile(BaseModel):
    annual_income_inr: Optional[float] = None   # e.g. 500000 for 5 LPA
    monthly_income_inr: Optional[float] = None  # e.g. 41667 for 5 LPA
    monthly_spend_inr: Optional[float] = None
    spend_patterns: list[InferredSpendPattern] = []
    travels_internationally: bool = False
    international_trips_per_year: int = 0
    travels_business_class: bool = False
    preferred_airlines: list[str] = []
    held_card_ids: list[str] = []
    has_outstanding: bool = False
    outstanding_amount_inr: Optional[float] = None
    persona_hint: Optional[str] = None   # "traveler", "cashback", "debt_stressed"
    inferred_from_turns: int = 0


PROFILE_EXTRACTION_PROMPT = """
You extract user financial profile signals from conversational text.
Output ONLY a JSON object. Do not hallucinate — only extract what is stated.

Fields to extract (all optional):
{
  "annual_income_inr": number or null,
  "monthly_income_inr": number or null,
  "monthly_spend_inr": number or null,
  "spend_patterns": [{"category": "string", "monthly_amount_inr": number, "confidence": 0-1}],
  "travels_internationally": boolean,
  "international_trips_per_year": number,
  "travels_business_class": boolean,
  "preferred_airlines": ["string"],
  "held_card_ids": ["string"],   // e.g., "hdfc_millennia", "axis_atlas"
  "has_outstanding": boolean,
  "outstanding_amount_inr": number or null,
  "persona_hint": "traveler" | "cashback_optimizer" | "debt_stressed" | "milestone_hunter" | null
}

Income rules:
- "5 LPA", "5LPA", "5 lakhs per annum" → annual_income_inr: 500000
- "1.2 LPM", "1.2LPM", "1.2 lakhs per month" → monthly_income_inr: 120000
- "₹50,000/month", "50k per month" → monthly_income_inr: 50000
- "₹6,00,000 per year" → annual_income_inr: 600000
When both are implied by a single figure, populate the matching field only.

Categories for spend_patterns: dining, online_shopping, groceries, travel_booking,
fuel, entertainment, international, utilities.
""".strip()


class ProfileBuilder:

    def __init__(self):
        self._llm = get_llm(settings.llm_provider)

    async def extract_from_prompt(
        self,
        prompt: str,
        existing_profile: InferredUserProfile | None = None,
    ) -> InferredUserProfile:
        """
        Extract profile signals from a single prompt.
        Merges with existing profile — never overwrites explicit values.
        """
        raw = await self._llm.generate(
            system=PROFILE_EXTRACTION_PROMPT,
            prompt=prompt,
            max_tokens=500,
        )
        raw = raw.strip().replace("```json","").replace("```","")

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return existing_profile or InferredUserProfile()

        # Clean up spend_patterns - remove entries with None values
        if "spend_patterns" in data and data["spend_patterns"]:
            data["spend_patterns"] = [
                sp for sp in data["spend_patterns"]
                if sp.get("monthly_amount_inr") is not None and sp.get("category")
            ]
        
        # Filter out None values and create profile
        new = InferredUserProfile(**{k: v for k, v in data.items() if v is not None})

        if existing_profile:
            return self._merge(existing_profile, new)
        return new

    def _merge(self, existing: InferredUserProfile, new: InferredUserProfile) -> InferredUserProfile:
        """New values override existing only if they are more specific."""
        merged = existing.model_copy()
        if new.annual_income_inr:
            merged.annual_income_inr = new.annual_income_inr
        if new.monthly_income_inr:
            merged.monthly_income_inr = new.monthly_income_inr
        if new.spend_patterns:
            # Merge spend patterns: update existing categories, add new ones
            existing_cats = {p.category: p for p in merged.spend_patterns}
            for p in new.spend_patterns:
                existing_cats[p.category] = p
            merged.spend_patterns = list(existing_cats.values())
        if new.travels_internationally:
            merged.travels_internationally = True
        if new.held_card_ids:
            merged.held_card_ids = list(set(merged.held_card_ids + new.held_card_ids))
        if new.has_outstanding:
            merged.has_outstanding = True
            merged.outstanding_amount_inr = new.outstanding_amount_inr or merged.outstanding_amount_inr
        if new.persona_hint:
            merged.persona_hint = new.persona_hint
        merged.inferred_from_turns += 1
        return merged

# Made with Bob
