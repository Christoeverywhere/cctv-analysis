"""
processing package for CampusSecurityAI
Provides spatial analytics, entry/exit counting, virtual lines, and telemetry.
"""

from .entry_exit_counter import EntryExitCounter, CrossingEvent, VirtualLine
from .helmet_assessor import HelmetAssessor, HelmetClassification, VehicleHelmetAssessment

__all__ = [
    "EntryExitCounter",
    "CrossingEvent",
    "VirtualLine",
    "HelmetAssessor",
    "HelmetClassification",
    "VehicleHelmetAssessment",
]

