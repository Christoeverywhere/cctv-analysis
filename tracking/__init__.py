"""
tracking package for CampusSecurityAI
Provides persistent multi-object tracking (ByteTrack) for college vehicle monitoring.
"""

from .vehicle_tracker import VehicleTracker, TrackedVehicle

__all__ = ["VehicleTracker", "TrackedVehicle"]
