"""
Scheduled Ingestion Module

Automates periodic checks and updates of card knowledge base.
"""

from .source_scheduler import SourceScheduler, ScheduleConfig
from .update_detector import UpdateDetector, ChangeType

__all__ = [
    "SourceScheduler",
    "ScheduleConfig",
    "UpdateDetector",
    "ChangeType",
]

# Made with Bob