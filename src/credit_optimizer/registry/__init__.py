"""
Source Registry Module

The operational brain of the "always updated" requirement.
Tracks what sources define each card, their authority levels,
when they were last checked, and whether they've changed.
"""

from .models import CardManifest, SourceRecord, AuthorityTier
from .store import RegistryStore

__all__ = [
    "CardManifest",
    "SourceRecord", 
    "AuthorityTier",
    "RegistryStore",
]

# Made with Bob
