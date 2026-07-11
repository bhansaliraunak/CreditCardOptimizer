"""
Collection definitions. Each collection holds a specific type of card knowledge.

Metadata schema per collection (used for filtered retrieval):
- card_id: str           e.g., "hdfc_millennia"
- effective_date: str    ISO date — used for recency ranking
- document_type: str     "base_rewards", "policy_update", "limited_offer", etc.
- update_type: str       "devaluation", "enhancement", "new_benefit" (for policy_update docs)
- severity: str          "high", "medium", "low" (for updates)
"""

COLLECTIONS = {
    "card_facts":       "Core reward structures, earn rates, fees, exclusions",
    "card_updates":     "Policy changes, devaluations, enhancements — with effective dates",
    "card_milestones":  "Milestone tiers and benefit structures",
    "merchant_offers":  "Limited-time merchant offers and discounts",
    "redemption_paths": "Transfer partners, award charts, redemption value tables",
}

# Made with Bob
