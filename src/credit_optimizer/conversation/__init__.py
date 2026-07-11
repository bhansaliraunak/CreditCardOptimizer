"""
Conversation Engine Module

Manages multi-turn conversations, intent extraction, and user profile building.
"""

from .session import ConversationSession, ConversationTurn
from .intent_extractor import IntentExtractor, ExtractedIntent
from .profile_builder import ProfileBuilder, InferredUserProfile, InferredSpendPattern
from .manager import ConversationManager, DisambiguationContext

__all__ = [
    "ConversationSession",
    "ConversationTurn",
    "IntentExtractor",
    "ExtractedIntent",
    "ProfileBuilder",
    "InferredUserProfile",
    "InferredSpendPattern",
    "ConversationManager",
    "DisambiguationContext",
]

# Made with Bob
