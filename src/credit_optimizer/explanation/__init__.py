"""
Explanation and Response Layer Module

Generates grounded, citation-rich natural language responses.
"""

from .generator import GroundedExplanationGenerator
from .response_formatter import ResponseFormatter, Citation

__all__ = [
    "GroundedExplanationGenerator",
    "ResponseFormatter",
    "Citation",
]

# Made with Bob
