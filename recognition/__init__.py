"""
recognition package for CampusSecurityAI
Provides optical character recognition (OCR) modules for licence plates and security auditing.
"""

from .plate_ocr import LicensePlateOCR, OCRResult, INDIAN_STATE_CODES
from .plate_consensus import (
    PlateCandidateObservation,
    ConsensusPlateResult,
    MultiFramePlateConsensus,
    is_valid_plate_candidate,
    compute_crop_sharpness,
)

__all__ = [
    "LicensePlateOCR",
    "OCRResult",
    "INDIAN_STATE_CODES",
    "PlateCandidateObservation",
    "ConsensusPlateResult",
    "MultiFramePlateConsensus",
    "is_valid_plate_candidate",
    "compute_crop_sharpness",
]
