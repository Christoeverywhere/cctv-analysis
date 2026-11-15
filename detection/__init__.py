"""
detection package for CampusSecurityAI
Provides modular computer vision detectors (vehicle, license plate, helmet).
"""

from .vehicle_detector import VehicleDetector, Detection
from .plate_detector import LicensePlateDetector, PlateDetection
from .helmet_detector import HelmetDetector, HelmetDetection

__all__ = [
    "VehicleDetector",
    "Detection",
    "LicensePlateDetector",
    "PlateDetection",
    "HelmetDetector",
    "HelmetDetection",
]

