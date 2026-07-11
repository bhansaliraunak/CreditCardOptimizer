"""
Base LLM interface and implementations.

Supports multiple LLM providers:
- Anthropic Claude (requires API key)
- Ollama (local, free)
- Mock (for testing without any LLM)
"""

from abc import ABC, abstractmethod
from typing import Optional
import json


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate text from prompt."""
        pass


class MockLLM(BaseLLM):
    """
    Mock LLM for testing without API keys.
    Returns reasonable default responses based on the prompt type.
    """
    
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate mock responses based on prompt patterns."""
        
        # Detect prompt type and return appropriate mock response
        prompt_lower = prompt.lower()
        
        # Intent extraction
        if "intent_type" in system.lower():
            return json.dumps({
                "intent_type": "recommendation",
                "mentioned_card_ids": [],
                "is_about_devaluation": "devaluation" in prompt_lower,
                "is_about_milestone": "milestone" in prompt_lower,
                "is_comparison": "compare" in prompt_lower or "vs" in prompt_lower,
            })
        
        # Profile extraction
        if "financial profile" in system.lower():
            response = {
                "monthly_income_inr": None,
                "monthly_spend_inr": None,
                "spend_patterns": [],
                "travels_internationally": False,
                "international_trips_per_year": 0,
                "travels_business_class": False,
                "preferred_airlines": [],
                "held_card_ids": [],
                "has_outstanding": False,
                "outstanding_amount_inr": None,
                "persona_hint": None,
            }
            
            # Parse common patterns
            if "swiggy" in prompt_lower or "zomato" in prompt_lower or "dining" in prompt_lower:
                response["spend_patterns"].append({
                    "category": "dining",
                    "monthly_amount_inr": 15000,
                    "confidence": 0.8
                })
                response["persona_hint"] = "cashback_optimizer"
            
            if "travel" in prompt_lower or "international" in prompt_lower:
                response["travels_internationally"] = True
                response["international_trips_per_year"] = 2
                response["persona_hint"] = "traveler"
            
            if "₹" in prompt:
                # Try to extract amount
                import re
                amounts = re.findall(r'₹\s*(\d+(?:,\d+)*(?:k|K)?)', prompt)
                if amounts:
                    amount_str = amounts[0].replace(',', '')
                    if 'k' in amount_str.lower():
                        amount = float(amount_str.lower().replace('k', '')) * 1000
                    else:
                        amount = float(amount_str)
                    response["monthly_spend_inr"] = amount
            
            return json.dumps(response)
        
        # Fact extraction
        if "extract all facts" in prompt_lower or "card id:" in prompt_lower:
            # Extract card_id from prompt
            card_id = "unknown"
            if "hdfc_millennia" in prompt_lower:
                card_id = "hdfc_millennia"
            elif "axis_atlas" in prompt_lower:
                card_id = "axis_atlas"
            
            # Return mock card facts
            if card_id == "hdfc_millennia":
                return json.dumps({
                    "card_id": "hdfc_millennia",
                    "card_name": "HDFC Bank Millennia Credit Card",
                    "annual_fee_inr": 1180,
                    "earn_rates": [
                        {
                            "category": "online_merchants",
                            "points_per_100_inr": 3.33,
                            "reward_unit": "CashPoint",
                            "effective_date": "2024-01-01"
                        },
                        {
                            "category": "dining",
                            "points_per_100_inr": 3.33,
                            "reward_unit": "CashPoint",
                            "effective_date": "2024-01-01"
                        }
                    ],
                    "redemption_values": [
                        {
                            "path_id": "smartbuy",
                            "path_description": "SmartBuy portal statement credit",
                            "value_per_point_inr": 0.30,
                            "minimum_points": 500,
                            "conditions": []
                        }
                    ],
                    "milestones": [
                        {
                            "milestone_id": "quarterly",
                            "threshold_inr": 30000,
                            "benefit_description": "₹1,000 gift voucher",
                            "benefit_value_inr": 1000,
                            "resets": "quarterly"
                        }
                    ],
                    "exclusions": ["fuel", "wallet_loads", "utilities"],
                    "offers": []
                })
            elif card_id == "axis_atlas":
                return json.dumps({
                    "card_id": "axis_atlas",
                    "card_name": "Axis Bank Atlas Credit Card",
                    "annual_fee_inr": 5900,
                    "earn_rates": [
                        {
                            "category": "travel",
                            "points_per_100_inr": 5.0,
                            "reward_unit": "EDGE Mile",
                            "effective_date": "2024-01-01"
                        },
                        {
                            "category": "international",
                            "points_per_100_inr": 5.0,
                            "reward_unit": "EDGE Mile",
                            "effective_date": "2024-01-01"
                        },
                        {
                            "category": "other",
                            "points_per_100_inr": 2.0,
                            "reward_unit": "EDGE Mile",
                            "effective_date": "2024-01-01"
                        }
                    ],
                    "redemption_values": [
                        {
                            "path_id": "vistara_business",
                            "path_description": "Vistara Business Class awards",
                            "value_per_point_inr": 1.10,
                            "minimum_points": 7000,
                            "conditions": ["Award seat availability required"]
                        },
                        {
                            "path_id": "travel_edge",
                            "path_description": "Axis Travel Edge portal",
                            "value_per_point_inr": 0.50,
                            "minimum_points": 500,
                            "conditions": []
                        }
                    ],
                    "milestones": [
                        {
                            "milestone_id": "silver",
                            "threshold_inr": 300000,
                            "benefit_description": "2,500 EDGE Miles bonus",
                            "benefit_value_inr": 1250,
                            "resets": "annual"
                        }
                    ],
                    "exclusions": ["fuel", "wallet_loads"],
                    "offers": []
                })
        
        # Explanation generation
        if "credit card advisor" in system.lower() or "recommendation explanation" in system.lower():
            return """Based on your spending pattern, I recommend the **HDFC Millennia** card.

**Why this card works for you:**
- Earns 3.33 CashPoints per ₹100 on dining and online merchants
- With ₹15,000 monthly dining spend, you'll earn ~500 CashPoints/month
- Redeem at ₹0.30/point via SmartBuy = ₹150/month value
- Annual value: ~₹1,800 in rewards

**Key benefits:**
- Quarterly milestone: Spend ₹30,000, get ₹1,000 voucher
- Annual fee ₹1,180 (waived if you spend ₹1L annually)
- Good for everyday online and dining expenses

**Note:** There was a devaluation in April 2025 that reduced online merchant rates from 5x to 3x, but the card still offers solid value for your spending pattern.

*Alternative: Axis Atlas (utility score: 6.2) - Better for travel-focused spending*"""
        
        # Default response
        return "Mock LLM response generated successfully."


class OllamaLLM(BaseLLM):
    """
    Ollama LLM provider for local models.
    Requires Ollama to be installed and running.
    """
    
    def __init__(self, model: str = "llama2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
    
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate using Ollama API."""
        try:
            import aiohttp
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": f"{system}\n\n{prompt}",
                        "stream": False,
                        "options": {
                            "num_predict": max_tokens,
                        }
                    }
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("response", "")
                    else:
                        raise Exception(f"Ollama API error: {response.status}")
        except Exception as e:
            raise Exception(f"Ollama connection failed: {e}. Is Ollama running?")


class AnthropicLLM(BaseLLM):
    """Anthropic Claude provider (requires API key)."""
    
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        from anthropic import AsyncAnthropic
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
    
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate using Anthropic API."""
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()


def get_llm(provider: Optional[str] = None) -> BaseLLM:
    """
    Factory function to get appropriate LLM based on configuration.
    
    Args:
        provider: "anthropic", "ollama", or "mock". If None, auto-detect.
    
    Returns:
        BaseLLM instance
    """
    from ..config import settings
    
    # Auto-detect if not specified
    if provider is None:
        # Check if Anthropic key is available
        if hasattr(settings, 'anthropic_api_key') and settings.anthropic_api_key and settings.anthropic_api_key != "your_api_key_here":
            provider = "anthropic"
        else:
            # Default to mock for testing
            provider = "mock"
    
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required when using LLM_PROVIDER=anthropic. "
                "Either set the API key or use a different provider (mock or ollama)."
            )
        return AnthropicLLM(settings.anthropic_api_key, settings.llm_model)
    elif provider == "ollama":
        ollama_model = getattr(settings, 'ollama_model', 'llama2')
        ollama_url = getattr(settings, 'ollama_base_url', 'http://localhost:11434')
        return OllamaLLM(ollama_model, ollama_url)
    elif provider == "mock":
        return MockLLM()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")

# Made with Bob
