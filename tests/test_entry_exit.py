"""
test_entry_exit.py - Automated Deterministic Tests for Virtual Line Vehicle Counting
Tests 12 distinct spatial and state scenarios using synthetic vehicle trajectories:
1. Vehicle appears and remains on one side: zero counts.
2. Vehicle crosses in configured ENTRY direction: one entry.
3. Vehicle crosses in EXIT direction: one exit.
4. Vehicle remains across the line for multiple frames: no duplicate count.
5. Vehicle jitters around the line: no repeated false counts.
6. Vehicle moves parallel to the line: zero counts.
7. Vehicle disappears briefly during movement: state handled safely.
8. Two different tracked vehicles cross: each counted independently.
9. Tracked vehicle legitimately crosses again in opposite direction: follows configured policy.
10. Empty frame produces no event.
11. Track is reset at the start of a new video.
12. Invalid line coordinates or malformed input handled safely.
"""

from pathlib import Path
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing.entry_exit_counter import EntryExitCounter, VirtualLine, CrossingEvent
from tracking.vehicle_tracker import TrackedVehicle


def make_vehicle(tid: int, x_center: float, y_bottom: float, width: float = 60.0, height: float = 100.0, cls_name: str = "car") -> TrackedVehicle:
    """Helper to generate synthetic TrackedVehicle instances at specific bottom-center coordinates."""
    x1 = x_center - (width / 2.0)
    x2 = x_center + (width / 2.0)
    y1 = y_bottom - height
    y2 = y_bottom
    return TrackedVehicle(
        track_id=tid,
        bbox=(x1, y1, x2, y2),
        class_id=2,
        class_name=cls_name,
        confidence=0.90
    )


# Standard 1000x1000 frame setup with horizontal line at y=500
FRAME_W = 1000
FRAME_H = 1000
LINE_NORMALIZED = (0.1, 0.5, 0.9, 0.5)  # y = 500, x from 100 to 900
# Side A: y > 500 (bottom), Side B: y < 500 (top)
# With entry_direction='A_to_B', bottom -> top (y 700 -> y 300) is ENTRY


def test_case_1_stationary_one_side():
    """Case 1: Vehicle appears and remains on one side: zero counts."""
    print("\n[TEST] 1. Vehicle appears and remains on one side...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    for f in range(1, 10):
        veh = make_vehicle(tid=1, x_center=500, y_bottom=700)
        events = counter.update([veh], frame_idx=f, frame_width=FRAME_W, frame_height=FRAME_H)
        assert len(events) == 0, f"Expected 0 events, got {len(events)} at frame {f}"

    assert counter.total_entries == 0
    assert counter.total_exits == 0
    print("  [PASS] 0 counts when vehicle remains on one side.")


def test_case_2_entry_crossing():
    """Case 2: Vehicle crosses in the configured ENTRY direction: one entry."""
    print("\n[TEST] 2. Vehicle crosses in configured ENTRY direction...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Frame 1: On Side A (bottom, y=700)
    v1 = make_vehicle(tid=1, x_center=500, y_bottom=700)
    ev1 = counter.update([v1], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev1) == 0

    # Frame 2: Moves across to Side B (top, y=300)
    v2 = make_vehicle(tid=1, x_center=500, y_bottom=300)
    ev2 = counter.update([v2], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)

    assert len(ev2) == 1, f"Expected 1 crossing event, got {len(ev2)}"
    assert ev2[0].direction == "ENTRY"
    assert ev2[0].tracking_id == 1
    assert counter.total_entries == 1
    assert counter.total_exits == 0
    print("  [PASS] Exactly 1 ENTRY detected.")


def test_case_3_exit_crossing():
    """Case 3: Vehicle crosses in the EXIT direction: one exit."""
    print("\n[TEST] 3. Vehicle crosses in EXIT direction...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Frame 1: On Side B (top, y=300)
    v1 = make_vehicle(tid=2, x_center=500, y_bottom=300)
    ev1 = counter.update([v1], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev1) == 0

    # Frame 2: Moves across to Side A (bottom, y=700)
    v2 = make_vehicle(tid=2, x_center=500, y_bottom=700)
    ev2 = counter.update([v2], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)

    assert len(ev2) == 1, f"Expected 1 crossing event, got {len(ev2)}"
    assert ev2[0].direction == "EXIT"
    assert ev2[0].tracking_id == 2
    assert counter.total_entries == 0
    assert counter.total_exits == 1
    print("  [PASS] Exactly 1 EXIT detected.")


def test_case_4_no_duplicates_on_destination():
    """Case 4: Vehicle remains across the line for multiple frames: no duplicate count."""
    print("\n[TEST] 4. Vehicle remains across the line: no duplicate count...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Cross from y=700 to y=300
    counter.update([make_vehicle(tid=1, x_center=500, y_bottom=700)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    counter.update([make_vehicle(tid=1, x_center=500, y_bottom=300)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert counter.total_entries == 1

    # Keep vehicle in destination zone for 10 frames
    for f in range(3, 13):
        veh = make_vehicle(tid=1, x_center=500, y_bottom=280 - f)
        evs = counter.update([veh], frame_idx=f, frame_width=FRAME_W, frame_height=FRAME_H)
        assert len(evs) == 0, f"Duplicate count detected at frame {f}"

    assert counter.total_entries == 1
    assert counter.total_exits == 0
    print("  [PASS] No duplicate counts across subsequent frames.")


def test_case_5_jitter_rejection():
    """Case 5: Vehicle jitters around the line: no repeated false counts."""
    print("\n[TEST] 5. Jitter rejection around the boundary...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Jitter within ±5px of y=500 (hysteresis is 10px, so [-10, +10] is neutral band)
    jitter_y = [502, 498, 503, 497, 501, 499, 504, 496]
    for f, y in enumerate(jitter_y, 1):
        veh = make_vehicle(tid=3, x_center=500, y_bottom=y)
        evs = counter.update([veh], frame_idx=f, frame_width=FRAME_W, frame_height=FRAME_H)
        assert len(evs) == 0, f"False count during jitter at frame {f}"

    assert counter.total_entries == 0
    assert counter.total_exits == 0
    print("  [PASS] All boundary jitter rejected by hysteresis.")


def test_case_6_parallel_movement():
    """Case 6: Vehicle moves parallel to the line: zero counts."""
    print("\n[TEST] 6. Vehicle moves parallel to the line: zero counts...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Move along y=700 horizontally from x=200 to x=800
    for f, x in enumerate(range(200, 800, 50), 1):
        veh = make_vehicle(tid=4, x_center=x, y_bottom=700)
        evs = counter.update([veh], frame_idx=f, frame_width=FRAME_W, frame_height=FRAME_H)
        assert len(evs) == 0

    assert counter.total_entries == 0
    assert counter.total_exits == 0
    print("  [PASS] Parallel movement produced 0 counts.")


def test_case_7_occlusion_gap():
    """Case 7: Vehicle disappears briefly during movement: state handled safely."""
    print("\n[TEST] 7. Temporary tracking loss / occlusion gap...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Frame 1: Solidly in Zone A
    counter.update([make_vehicle(tid=5, x_center=500, y_bottom=750)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)

    # Frames 2-4: Occluded (track lost)
    counter.update([], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    counter.update([], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    counter.update([], frame_idx=4, frame_width=FRAME_W, frame_height=FRAME_H)

    # Frame 5: Reappears in Zone B
    evs = counter.update([make_vehicle(tid=5, x_center=500, y_bottom=250)], frame_idx=5, frame_width=FRAME_W, frame_height=FRAME_H)

    assert len(evs) == 1, "Expected crossing recognized upon reappearance"
    assert evs[0].direction == "ENTRY"
    assert counter.total_entries == 1
    print("  [PASS] Occlusion gap safely resolved with single confirmed count.")


def test_case_8_multiple_vehicles_crossing():
    """Case 8: Two different tracked vehicles cross: each counted independently."""
    print("\n[TEST] 8. Multiple independent vehicle crossings...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0)

    # Frame 1: Vehicle A at y=700 (Side A), Vehicle B at y=300 (Side B)
    vA1 = make_vehicle(tid=10, x_center=300, y_bottom=700, cls_name="car")
    vB1 = make_vehicle(tid=20, x_center=700, y_bottom=300, cls_name="bus")
    ev1 = counter.update([vA1, vB1], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev1) == 0

    # Frame 2: Vehicle A crosses to y=300 (ENTRY), Vehicle B crosses to y=700 (EXIT)
    vA2 = make_vehicle(tid=10, x_center=300, y_bottom=300, cls_name="car")
    vB2 = make_vehicle(tid=20, x_center=700, y_bottom=700, cls_name="bus")
    ev2 = counter.update([vA2, vB2], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)

    assert len(ev2) == 2, f"Expected 2 events, got {len(ev2)}"
    directions = {e.tracking_id: e.direction for e in ev2}
    assert directions[10] == "ENTRY"
    assert directions[20] == "EXIT"
    assert counter.total_entries == 1
    assert counter.total_exits == 1
    print("  [PASS] Both independent vehicles counted correctly (1 ENTRY, 1 EXIT).")


def test_case_9_reentry_policy():
    """Case 9: Tracked vehicle crosses again in opposite direction: follows configured policy."""
    print("\n[TEST] 9. Re-entry policy verification...")

    # Sub-case 9A: allow_reentry = True
    counter_allow = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0, allow_reentry=True)
    # 1. Entry: y=700 -> y=200
    counter_allow.update([make_vehicle(tid=7, x_center=500, y_bottom=700)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_in = counter_allow.update([make_vehicle(tid=7, x_center=500, y_bottom=200)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_in) == 1 and ev_in[0].direction == "ENTRY"
    assert counter_allow.total_entries == 1 and counter_allow.total_exits == 0

    # 2. Re-cross in opposite direction (Exit): y=200 -> y=700
    ev_out = counter_allow.update([make_vehicle(tid=7, x_center=500, y_bottom=700)], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_out) == 1 and ev_out[0].direction == "EXIT"
    assert counter_allow.total_entries == 1 and counter_allow.total_exits == 1

    # Sub-case 9B: allow_reentry = False
    counter_deny = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B", hysteresis_px=10.0, allow_reentry=False)
    counter_deny.update([make_vehicle(tid=8, x_center=500, y_bottom=700)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_in2 = counter_deny.update([make_vehicle(tid=8, x_center=500, y_bottom=200)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_in2) == 1
    # Try crossing back
    ev_out2 = counter_deny.update([make_vehicle(tid=8, x_center=500, y_bottom=700)], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_out2) == 0, "Second crossing should be rejected when allow_reentry=False"
    assert counter_deny.total_entries == 1 and counter_deny.total_exits == 0

    print("  [PASS] Re-entry policy strictly observed (allowed when True, suppressed when False).")


def test_case_10_empty_frame():
    """Case 10: Empty frame produces no event."""
    print("\n[TEST] 10. Empty frame produces no event...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B")
    events = counter.update([], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    assert isinstance(events, list) and len(events) == 0
    print("  [PASS] Empty frame returned [] cleanly.")


def test_case_11_reset_state():
    """Case 11: Track is reset at the start of a new video."""
    print("\n[TEST] 11. State reset between video sequences...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="A_to_B")
    counter.update([make_vehicle(tid=1, x_center=500, y_bottom=700)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    counter.update([make_vehicle(tid=1, x_center=500, y_bottom=300)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert counter.total_entries == 1
    assert len(counter.all_events) == 1

    counter.reset()
    assert counter.total_entries == 0
    assert counter.total_exits == 0
    assert len(counter.all_events) == 0
    assert len(counter._tracks) == 0
    print("  [PASS] Counter state fully reset.")


def test_case_12_invalid_inputs_safety():
    """Case 12: Invalid line coordinates or malformed input are handled safely."""
    print("\n[TEST] 12. Invalid line coordinates and input safety...")

    # Identical endpoints
    try:
        VirtualLine(0.5, 0.5, 0.5, 0.5, normalized=True)
        assert False, "Should raise ValueError on identical endpoints"
    except ValueError:
        pass

    # Out-of-bounds normalized coordinates
    try:
        VirtualLine(-0.1, 0.5, 0.9, 1.5, normalized=True)
        assert False, "Should raise ValueError on out-of-range normalized coords"
    except ValueError:
        pass

    # Unsupported ref_point
    try:
        EntryExitCounter(LINE_NORMALIZED, ref_point="invalid_point")
        assert False, "Should raise ValueError on unsupported ref_point"
    except ValueError:
        pass

    # TrackedVehicle with None track_id is skipped safely
    counter = EntryExitCounter(LINE_NORMALIZED)
    unassigned_veh = TrackedVehicle(
        track_id=None,
        bbox=(450, 450, 550, 550),
        class_id=2,
        class_name="car",
        confidence=0.85
    )
    events = counter.update([unassigned_veh], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(events) == 0

    print("  [PASS] Malformed and invalid input cases handled safely.")


def test_case_13_both_crossing_directions_b_to_a():
    """Case 13: Verify both crossing directions under B_to_A direction mapping (Gate-to-Campus = ENTRY)."""
    print("\n[TEST] 13. Both crossing directions under B_to_A (Gate-to-Campus = ENTRY)...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="B_to_A", hysteresis_px=10.0)

    # 1. Inward movement (Gate to Campus): top (y=300, Side B) -> bottom (y=700, Side A)
    counter.update([make_vehicle(tid=101, x_center=500, y_bottom=300)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_in = counter.update([make_vehicle(tid=101, x_center=500, y_bottom=700)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_in) == 1, f"Expected 1 ENTRY event, got {len(ev_in)}"
    assert ev_in[0].direction == "ENTRY"
    assert ev_in[0].tracking_id == 101

    # 2. Outward movement (Campus to Gate): bottom (y=700, Side A) -> top (y=300, Side B)
    counter.update([make_vehicle(tid=102, x_center=600, y_bottom=700)], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_out = counter.update([make_vehicle(tid=102, x_center=600, y_bottom=300)], frame_idx=4, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_out) == 1, f"Expected 1 EXIT event, got {len(ev_out)}"
    assert ev_out[0].direction == "EXIT"
    assert ev_out[0].tracking_id == 102

    assert counter.total_entries == 1
    assert counter.total_exits == 1
    print("  [PASS] Both directions verified under B_to_A (Inward: ENTRY, Outward: EXIT).")


def test_case_14_boundary_oscillation_rejection():
    """Case 14: Vehicle crosses once and oscillates tightly around the boundary: no repeated false counts."""
    print("\n[TEST] 14. Boundary oscillation rejection around virtual line...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="B_to_A", hysteresis_px=10.0, allow_reentry=True)

    # Step 1: Initial crossing: y=450 (Side B, -50px) -> y=515 (Side A, +15px)
    counter.update([make_vehicle(tid=103, x_center=500, y_bottom=450)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_cross = counter.update([make_vehicle(tid=103, x_center=500, y_bottom=515)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_cross) == 1, "Initial crossing should be confirmed"
    assert ev_cross[0].direction == "ENTRY"
    assert counter.total_entries == 1
    assert counter.total_exits == 0

    # Step 2: Vehicle oscillates tightly across boundary (+12px and -12px, barely crossing hysteresis but not clearing 25px buffer)
    oscillation_y = [488, 512, 487, 513, 489, 511, 488, 512]
    for i, y in enumerate(oscillation_y, 3):
        evs = counter.update([make_vehicle(tid=103, x_center=500, y_bottom=y)], frame_idx=i, frame_width=FRAME_W, frame_height=FRAME_H)
        assert len(evs) == 0, f"Spurious count detected during boundary oscillation at frame {i}: {evs}"

    # Counts must remain strictly 1 ENTRY, 0 EXITS
    assert counter.total_entries == 1, f"Expected 1 total entry, got {counter.total_entries}"
    assert counter.total_exits == 0, f"Expected 0 total exits, got {counter.total_exits}"
    print("  [PASS] Boundary oscillation across hysteresis threshold completely suppressed.")


def test_case_15_endpoint_and_lateral_margin_behavior():
    """Case 15: Virtual line endpoint constraints and lateral bounds behavior."""
    print("\n[TEST] 15. Endpoint constraints and lateral bounds...")
    # Driveway-like line: normalized 0.08 to 0.72 at y=0.52 (lateral margin 0.10)
    counter = EntryExitCounter((0.08, 0.52, 0.72, 0.52), entry_direction="B_to_A", lateral_margin=0.10)

    # Inside driveway: x=400 (norm_x = 0.40), y moves 300 -> 700
    counter.update([make_vehicle(tid=201, x_center=400, y_bottom=300)], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_inside = counter.update([make_vehicle(tid=201, x_center=400, y_bottom=700)], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_inside) == 1, "Vehicle inside driveway segment must be counted"
    assert ev_inside[0].direction == "ENTRY"

    # Outside driveway to the right (walkway): x=900 (norm_x = 0.90, t_proj > 1.10)
    counter.update([make_vehicle(tid=202, x_center=900, y_bottom=300)], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_outside_right = counter.update([make_vehicle(tid=202, x_center=900, y_bottom=700)], frame_idx=4, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_outside_right) == 0, "Crossing outside lateral bounds must NOT be counted"

    # Outside driveway to the far left: x=10 (norm_x = 0.01, t_proj < -0.10)
    counter.update([make_vehicle(tid=203, x_center=10, y_bottom=300)], frame_idx=5, frame_width=FRAME_W, frame_height=FRAME_H)
    ev_outside_left = counter.update([make_vehicle(tid=203, x_center=10, y_bottom=700)], frame_idx=6, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_outside_left) == 0, "Crossing outside left endpoint margin must NOT be counted"

    assert counter.total_entries == 1
    assert counter.total_exits == 0
    print("  [PASS] Endpoint constraints and lateral margins strictly enforce driveway bounds.")


def test_case_16_pedestrian_and_non_motor_exclusion():
    """Case 16: Ensure pedestrians, bicycles, and non-motor detections do not trigger counts."""
    print("\n[TEST] 16. Pedestrian and non-motor detection exclusion...")
    counter = EntryExitCounter(LINE_NORMALIZED, entry_direction="B_to_A")

    # Pedestrian crossing the line: class_name="person", class_id=0
    ped = TrackedVehicle(track_id=301, bbox=(480, 200, 520, 300), class_id=0, class_name="person", confidence=0.92)
    counter.update([ped], frame_idx=1, frame_width=FRAME_W, frame_height=FRAME_H)
    ped_crossed = TrackedVehicle(track_id=301, bbox=(480, 600, 520, 700), class_id=0, class_name="person", confidence=0.92)
    ev_ped = counter.update([ped_crossed], frame_idx=2, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_ped) == 0, f"Pedestrian triggered false crossing: {ev_ped}"

    # Bicycle crossing the line: class_name="bicycle", class_id=1
    bike = TrackedVehicle(track_id=302, bbox=(480, 200, 520, 300), class_id=1, class_name="bicycle", confidence=0.88)
    counter.update([bike], frame_idx=3, frame_width=FRAME_W, frame_height=FRAME_H)
    bike_crossed = TrackedVehicle(track_id=302, bbox=(480, 600, 520, 700), class_id=1, class_name="bicycle", confidence=0.88)
    ev_bike = counter.update([bike_crossed], frame_idx=4, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_bike) == 0, f"Bicycle triggered false crossing: {ev_bike}"

    # Genuine motorcycle crossing the line: class_name="motorcycle", class_id=3
    moto = TrackedVehicle(track_id=303, bbox=(480, 200, 520, 300), class_id=3, class_name="motorcycle", confidence=0.90)
    counter.update([moto], frame_idx=5, frame_width=FRAME_W, frame_height=FRAME_H)
    moto_crossed = TrackedVehicle(track_id=303, bbox=(480, 600, 520, 700), class_id=3, class_name="motorcycle", confidence=0.90)
    ev_moto = counter.update([moto_crossed], frame_idx=6, frame_width=FRAME_W, frame_height=FRAME_H)
    assert len(ev_moto) == 1, f"Motorcycle should be counted, got {len(ev_moto)}"
    assert ev_moto[0].vehicle_class == "motorcycle"
    assert ev_moto[0].direction == "ENTRY"

    assert counter.total_entries == 1
    assert counter.total_exits == 0
    print("  [PASS] Pedestrians and bicycles excluded; motor vehicles successfully counted.")


def run_all_tests():
    print("=" * 65)
    print(" CampusSecurityAI - Entry/Exit Counting Synthetic Test Suite")
    print("=" * 65)

    test_case_1_stationary_one_side()
    test_case_2_entry_crossing()
    test_case_3_exit_crossing()
    test_case_4_no_duplicates_on_destination()
    test_case_5_jitter_rejection()
    test_case_6_parallel_movement()
    test_case_7_occlusion_gap()
    test_case_8_multiple_vehicles_crossing()
    test_case_9_reentry_policy()
    test_case_10_empty_frame()
    test_case_11_reset_state()
    test_case_12_invalid_inputs_safety()
    test_case_13_both_crossing_directions_b_to_a()
    test_case_14_boundary_oscillation_rejection()
    test_case_15_endpoint_and_lateral_margin_behavior()
    test_case_16_pedestrian_and_non_motor_exclusion()

    print("\n" + "=" * 65)
    print(">> All 16 Synthetic Entry/Exit Test Cases PASSED.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(run_all_tests())
