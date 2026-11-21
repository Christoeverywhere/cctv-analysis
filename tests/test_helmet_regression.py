"""
test_helmet_regression.py - Regression tests for demonstrated helmet pipeline defects.

Covers:
  R1. Motorcycle class is preserved even when ByteTrack/YOLO momentarily re-classifies
      a motorcycle track as a non-applicable class (e.g. 'car') in a subsequent frame.
  R2. A track initialised as 'motorcycle' never receives NOT_APPLICABLE as its final status
      solely because of a single-frame class fluctuation.
  R3. Crop geometry: rider-zone boundaries are non-degenerate for normal motorcycle boxes.
  R4. Conservative UNCERTAIN classification is preserved for motorcycles with no helmet
      detections — never silently downgraded to NOT_APPLICABLE.
  R5. Track association: two motorcycles in the same frame never share the same helmet
      detection instance.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detect_helmet_video import TrackHelmetState
from detection.helmet_detector import HelmetDetection
from processing.helmet_assessor import HelmetAssessor, HelmetClassification, VehicleHelmetAssessment


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_uncertain_asm(vehicle_class: str, vid: int = 1) -> VehicleHelmetAssessment:
    """Minimal UNCERTAIN assessment for a motorcycle."""
    return VehicleHelmetAssessment(
        vehicle_id=vid,
        vehicle_class=vehicle_class,
        vehicle_bbox=(100.0, 200.0, 300.0, 500.0),
        status=HelmetClassification.UNCERTAIN,
        confidence=0.0,
        reason="No helmet or head detected in rider zone (missing detection != absence).",
    )


def _make_not_applicable_asm(vehicle_class: str, vid: int = 1) -> VehicleHelmetAssessment:
    """NOT_APPLICABLE assessment (car, truck, bus)."""
    return VehicleHelmetAssessment(
        vehicle_id=vid,
        vehicle_class=vehicle_class,
        vehicle_bbox=(100.0, 200.0, 300.0, 500.0),
        status=HelmetClassification.NOT_APPLICABLE,
        confidence=1.0,
        reason=f"Helmet assessment not applicable for vehicle class '{vehicle_class}'.",
    )


# ---------------------------------------------------------------------------
# R1 — Motorcycle class preserved under class flicker
# ---------------------------------------------------------------------------

def test_R1_motorcycle_class_preserved_under_class_flicker():
    """
    A track created as 'motorcycle' must NOT have its final_status permanently
    poisoned by a later frame where YOLO momentarily classifies it as 'car'.

    Defect reproduced: in the unfixed code, a single NOT_APPLICABLE update
    from a 'car' assessment permanently sets final_status=NOT_APPLICABLE for a
    motorcycle track, even though the track was already accumulating UNCERTAIN
    assessments as a motorcycle.
    """
    print("\n[R1] Motorcycle class preserved under class flicker...")
    state = TrackHelmetState(
        track_id=42,
        vehicle_class="motorcycle",
        first_frame=1,
        last_frame=1,
        first_timestamp=0.03,
        last_timestamp=0.03,
    )

    # Frame 1: correct motorcycle assessment → UNCERTAIN
    asm_mc = _make_uncertain_asm("motorcycle", vid=42)
    state.update(asm_mc, frame_idx=1, timestamp_sec=0.03)
    assert state.final_status == HelmetClassification.UNCERTAIN, (
        f"After motorcycle UNCERTAIN update, expected UNCERTAIN, got {state.final_status}"
    )

    # Frame 2: YOLO flickers to 'car' — pipeline would send NOT_APPLICABLE
    asm_car = _make_not_applicable_asm("car", vid=42)
    state.update(asm_car, frame_idx=2, timestamp_sec=0.07)

    # FIXED behaviour: NOT_APPLICABLE must NOT overwrite an already-established motorcycle status
    assert state.final_status != HelmetClassification.NOT_APPLICABLE, (
        f"[FAIL] Class flicker from 'car' must NOT permanently set NOT_APPLICABLE "
        f"for a motorcycle track. Got: {state.final_status}, reason: '{state.reason}'"
    )
    assert state.final_status == HelmetClassification.UNCERTAIN, (
        f"Expected UNCERTAIN after class flicker, got {state.final_status}"
    )
    print(f"  [PASS] final_status={state.final_status.value} — NOT_APPLICABLE flicker rejected.")


# ---------------------------------------------------------------------------
# R2 — Track starting as motorcycle never ends as NOT_APPLICABLE
# ---------------------------------------------------------------------------

def test_R2_motorcycle_track_never_ends_not_applicable():
    """
    Even if 5 consecutive non-motorcycle assessments arrive for a track that
    was initialised as 'motorcycle', the final status must remain a motorcycle
    status (UNCERTAIN, HELMET_DETECTED, or NO_HELMET_DETECTED).
    """
    print("\n[R2] Motorcycle track never ends as NOT_APPLICABLE...")
    state = TrackHelmetState(
        track_id=99,
        vehicle_class="motorcycle",
        first_frame=1,
        last_frame=1,
        first_timestamp=0.03,
        last_timestamp=0.03,
    )

    # Initial motorcycle assessment
    state.update(_make_uncertain_asm("motorcycle", vid=99), frame_idx=1, timestamp_sec=0.03)

    # 5 frames of class flicker
    for i in range(2, 7):
        state.update(_make_not_applicable_asm("car", vid=99), frame_idx=i, timestamp_sec=i * 0.03)

    assert state.final_status in (
        HelmetClassification.UNCERTAIN,
        HelmetClassification.HELMET_DETECTED,
        HelmetClassification.NO_HELMET_DETECTED,
    ), (
        f"[FAIL] Motorcycle track must never end as NOT_APPLICABLE. Got: {state.final_status}"
    )
    print(f"  [PASS] final_status={state.final_status.value} after 5 car-flicker frames.")


# ---------------------------------------------------------------------------
# R3 — Rider-zone crop geometry is non-degenerate
# ---------------------------------------------------------------------------

def test_R3_rider_zone_geometry_non_degenerate():
    """
    For a normal motorcycle bounding box, the rider zone computed by
    HelmetAssessor.is_in_rider_zone() must produce a non-degenerate region
    (min_x < max_x and min_y < max_y).
    """
    print("\n[R3] Rider-zone crop geometry is non-degenerate...")
    assessor = HelmetAssessor()
    mc_box = (200.0, 300.0, 400.0, 600.0)  # w=200, h=300

    vx1, vy1, vx2, vy2 = mc_box
    vw = vx2 - vx1  # 200
    vh = vy2 - vy1  # 300

    min_x = vx1 - assessor.horiz_margin_ratio * vw
    max_x = vx2 + assessor.horiz_margin_ratio * vw
    min_y = vy1 - assessor.vert_above_ratio * vh
    max_y = vy1 + assessor.vert_below_ratio * vh

    assert min_x < max_x, f"Degenerate rider zone: min_x={min_x} >= max_x={max_x}"
    assert min_y < max_y, f"Degenerate rider zone: min_y={min_y} >= max_y={max_y}"

    zone_w = max_x - min_x
    zone_h = max_y - min_y
    assert zone_w > 0, "Rider zone width must be positive"
    assert zone_h > 0, "Rider zone height must be positive"

    print(
        f"  [PASS] Rider zone: x=[{min_x:.1f},{max_x:.1f}] y=[{min_y:.1f},{max_y:.1f}] "
        f"(w={zone_w:.1f}, h={zone_h:.1f})"
    )

    # A detection centred at the top of the motorcycle must be IN the rider zone
    top_center_det = HelmetDetection(
        bbox=(280.0, 260.0, 320.0, 310.0),   # centre at (300, 285) — above mc top
        confidence=0.70,
        class_id=0,
        class_name="With Helmet",
    )
    assert assessor.is_in_rider_zone(top_center_det, mc_box), (
        "A detection above the motorcycle top-center should be IN the rider zone."
    )

    # A detection far below the motorcycle base must be OUTSIDE
    far_below_det = HelmetDetection(
        bbox=(280.0, 700.0, 320.0, 750.0),   # centre at (300, 725) — way below
        confidence=0.70,
        class_id=0,
        class_name="With Helmet",
    )
    assert not assessor.is_in_rider_zone(far_below_det, mc_box), (
        "A detection far below the motorcycle base should be OUTSIDE the rider zone."
    )
    print("  [PASS] In-zone and out-of-zone detection placement validated.")


# ---------------------------------------------------------------------------
# R4 — UNCERTAIN preserved for motorcycles with zero detections
# ---------------------------------------------------------------------------

def test_R4_uncertain_preserved_for_motorcycle_no_detections():
    """
    A motorcycle track with ZERO helmet detections must always produce UNCERTAIN,
    never NOT_APPLICABLE or NO_HELMET_DETECTED.
    """
    print("\n[R4] UNCERTAIN preserved for motorcycle with no helmet detections...")
    assessor = HelmetAssessor()
    mc_box = (100.0, 200.0, 300.0, 500.0)

    asm = assessor.assess_vehicle("motorcycle", mc_box, associated_helmets=[])
    assert asm.status == HelmetClassification.UNCERTAIN, (
        f"[FAIL] Zero detections must yield UNCERTAIN. Got: {asm.status}"
    )
    assert asm.confidence == 0.0, (
        f"[FAIL] UNCERTAIN with no detections must have confidence 0.0. Got: {asm.confidence}"
    )
    assert "missing detection" in asm.reason.lower(), (
        f"[FAIL] Reason must explain conservative policy. Got: '{asm.reason}'"
    )
    print(f"  [PASS] status={asm.status.value}, confidence={asm.confidence}, reason='{asm.reason}'")


# ---------------------------------------------------------------------------
# R5 — Two motorcycles never share the same helmet detection
# ---------------------------------------------------------------------------

def test_R5_helmet_not_shared_between_two_motorcycles():
    """
    When two motorcycles are close together, the closest motorcycle claims a
    helmet detection that is in both their rider zones. The other motorcycle
    must NOT receive that same detection instance.
    """
    print("\n[R5] Helmet detection not shared between two motorcycles...")
    assessor = HelmetAssessor()

    mc1_box = (100.0, 200.0, 250.0, 500.0)   # left motorcycle
    mc2_box = (200.0, 200.0, 350.0, 500.0)   # right motorcycle (overlapping zone)

    # Helmet centred at (175, 170) — in the rider zone of both, but closer to MC1
    h = HelmetDetection(
        bbox=(155.0, 150.0, 195.0, 200.0),
        confidence=0.80,
        class_id=0,
        class_name="With Helmet",
    )

    assigned = assessor.associate_helmets_to_motorcycles([mc1_box, mc2_box], [h])
    total_assigned = sum(len(lst) for lst in assigned)

    assert total_assigned == 1, (
        f"[FAIL] Helmet assigned to {total_assigned} motorcycles; expected exactly 1."
    )
    # At least one has it, the other has none
    counts = [len(lst) for lst in assigned]
    assert max(counts) == 1, "Expected exactly one motorcycle to hold the detection"
    assert min(counts) == 0, "Expected the other motorcycle to have no detection"
    print(
        f"  [PASS] MC1 got {len(assigned[0])} detections, MC2 got {len(assigned[1])} — "
        f"no double-assignment."
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Helmet Pipeline Regression Tests")
    print("=" * 70)

    tests = [
        test_R1_motorcycle_class_preserved_under_class_flicker,
        test_R2_motorcycle_track_never_ends_not_applicable,
        test_R3_rider_zone_geometry_non_degenerate,
        test_R4_uncertain_preserved_for_motorcycle_no_detections,
        test_R5_helmet_not_shared_between_two_motorcycles,
    ]

    passed = failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {fn.__name__}: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print(f"Regression Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)
    return failed == 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(0 if main() else 1)
