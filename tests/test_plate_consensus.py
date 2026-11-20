"""
test_plate_consensus.py - Phase 3 Multi-Frame ANPR Unit & Regression Test Suite
Tests:
1. Several consistent readings of one plate.
2. Low-quality reading followed by clear readings.
3. Conflicting OCR candidates.
4. Misaligned strings and insertion/deletion errors.
5. A false plate candidate appearing in only one frame.
6. Track fragmentation and duplicate suppression.
7. Unreadable plates and raw-text preservation.
8. Database idempotency and backward compatibility.
"""

import unittest
from pathlib import Path
import tempfile
import sqlite3
import numpy as np

from recognition.plate_ocr import LicensePlateOCR, OCRResult
from recognition.plate_consensus import (
    PlateCandidateObservation,
    ConsensusPlateResult,
    MultiFramePlateConsensus,
    is_valid_plate_candidate,
    compute_crop_sharpness,
    needleman_wunsch_align,
)
from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord,
)


class TestMultiFrameANPRConsensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize OCR engine once (CPU mode, dummy init if needed or actual engine)
        cls.ocr = LicensePlateOCR(use_gpu=False)

    def test_01_several_consistent_readings(self):
        """1. Several consistent readings of one plate should reinforce agreement and confidence."""
        consensus = MultiFramePlateConsensus(max_candidates=15)
        # 3 observations of TN00AA0000
        for f_idx in [303, 306, 309]:
            consensus.add_observation(
                PlateCandidateObservation(
                    frame_index=f_idx,
                    timestamp_sec=f_idx / 20.0,
                    raw_text="TN00AA0000",
                    normalized_text="TN00AA0000",
                    detector_confidence=0.55,
                    ocr_confidence=0.85,
                    is_valid_format=True,
                    state_code="TN",
                    state_name="Tamil Nadu",
                    crop_width=120,
                    crop_height=35,
                    aspect_ratio=3.43,
                    crop_sharpness=220.0
                )
            )

        res = consensus.compute_consensus(self.ocr)
        self.assertEqual(res.consensus_text, "TN00AA0000")
        self.assertTrue(res.is_valid_format)
        self.assertFalse(res.needs_review)
        self.assertEqual(res.observation_count, 3)
        self.assertAlmostEqual(res.char_agreement_rates[0], 1.0, delta=0.01)

    def test_02_low_quality_followed_by_clear_readings(self):
        """2. A low-quality/blurry reading followed by clear readings should resolve correctly."""
        consensus = MultiFramePlateConsensus(max_candidates=15)
        # Frame 1: blurry, low confidence
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=10,
                timestamp_sec=0.5,
                raw_text="TN33BY369O",
                normalized_text="TN33BY369O",
                detector_confidence=0.30,
                ocr_confidence=0.20,
                is_valid_format=False,
                crop_sharpness=35.0
            )
        )
        # Frames 2 and 3: sharp, high confidence
        for f_idx, txt in [(15, "TN00AA0000"), (20, "TN00AA0000")]:
            consensus.add_observation(
                PlateCandidateObservation(
                    frame_index=f_idx,
                    timestamp_sec=f_idx / 20.0,
                    raw_text=txt,
                    normalized_text=txt,
                    detector_confidence=0.60,
                    ocr_confidence=0.88,
                    is_valid_format=True,
                    crop_sharpness=310.0
                )
            )

        res = consensus.compute_consensus(self.ocr)
        self.assertEqual(res.consensus_text, "TN00AA0000")
        self.assertTrue(res.is_valid_format)
        self.assertFalse(res.needs_review)

    def test_03_conflicting_ocr_candidates(self):
        """3. Conflicting OCR candidates without clear majority should be flagged needs_review."""
        consensus = MultiFramePlateConsensus(max_candidates=15)
        # Observation A
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=10,
                timestamp_sec=0.5,
                raw_text="KA05MB1111",
                normalized_text="KA05MB1111",
                detector_confidence=0.50,
                ocr_confidence=0.50,
                is_valid_format=True,
                crop_sharpness=100.0
            )
        )
        # Observation B (conflicting completely)
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=15,
                timestamp_sec=0.75,
                raw_text="MH12CD9999",
                normalized_text="MH12CD9999",
                detector_confidence=0.50,
                ocr_confidence=0.50,
                is_valid_format=True,
                crop_sharpness=100.0
            )
        )

        res = consensus.compute_consensus(self.ocr)
        # Due to strong conflict, needs_review must be True
        self.assertTrue(res.needs_review)

    def test_04_misaligned_strings_and_indels(self):
        """4. Misaligned strings and insertion/deletion errors should align via Needleman-Wunsch."""
        # Align a partial candidate to a full candidate
        a1, a2 = needleman_wunsch_align("TN12BF3360", "12BF3360")
        self.assertEqual(a1, "TN12BF3360")
        self.assertEqual(a2, "--12BF3360")

        # Consensus with an indel / partial read
        consensus = MultiFramePlateConsensus()
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=147,
                timestamp_sec=7.35,
                raw_text="TM128F3360",
                normalized_text="TM128F3360",
                detector_confidence=0.51,
                ocr_confidence=0.65,
                is_valid_format=False,
                crop_sharpness=180.0
            )
        )
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=150,
                timestamp_sec=7.50,
                raw_text="T0128F3360",
                normalized_text="T0128F3360",
                detector_confidence=0.52,
                ocr_confidence=0.84,
                is_valid_format=False,
                crop_sharpness=210.0
            )
        )
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=160,
                timestamp_sec=8.0,
                raw_text="12BF3360",
                normalized_text="12BF3360",
                detector_confidence=0.45,
                ocr_confidence=0.40,
                is_valid_format=False,
                crop_sharpness=90.0
            )
        )
        res = consensus.compute_consensus(self.ocr)
        # T0/TM resolved to TN, 128F resolved to 12BF, 3360 -> TN12BF3360
        self.assertEqual(res.consensus_text, "TN12BF3360")
        self.assertTrue(res.is_valid_format)

    def test_05_false_plate_candidate_filter(self):
        """5. False plate candidates (window reflection, extreme aspect ratio) rejected."""
        # Cabin reflection: upper body (y_rel < 0.38)
        veh_box = (100.0, 100.0, 500.0, 600.0)  # h = 500
        upper_reflection = (200.0, 150.0, 300.0, 180.0)  # cy = 165, rel_y = (165-100)/500 = 0.13 < 0.38
        valid, reason = is_valid_plate_candidate(upper_reflection, veh_box, "car")
        self.assertFalse(valid)
        self.assertIn("upper_cabin_reflection", reason)

        # Genuine bumper plate: lower body (rel_y > 0.65)
        bumper_plate = (220.0, 480.0, 380.0, 530.0)  # cy = 505, rel_y = (505-100)/500 = 0.81
        valid, reason = is_valid_plate_candidate(bumper_plate, veh_box, "car")
        self.assertTrue(valid)

        # Extreme aspect ratio: tall vertical stripe (ar = 0.25)
        tall_box = (100.0, 100.0, 120.0, 180.0)
        valid, reason = is_valid_plate_candidate(tall_box, veh_box, "car")
        self.assertFalse(valid)
        self.assertIn("invalid_aspect_ratio", reason)

    def test_06_track_fragmentation_and_duplicate_suppression(self):
        """6. Redundant nearly identical crops should be skipped to conserve OCR compute."""
        consensus = MultiFramePlateConsensus(max_candidates=15)
        # First crop observed
        obs = PlateCandidateObservation(
            frame_index=1,
            timestamp_sec=0.05,
            raw_text="TN00AA0000",
            normalized_text="TN00AA0000",
            detector_confidence=0.55,
            ocr_confidence=0.85,
            is_valid_format=True,
            crop_width=100,
            crop_height=30,
            crop_sharpness=150.0
        )
        consensus.add_observation(obs)

        # Identical crop geometry and sharpness: should be skipped
        self.assertTrue(consensus.should_skip_redundant_crop(crop_w=100, crop_h=30, sharpness=151.0))
        # Significantly different crop: should not be skipped
        self.assertFalse(consensus.should_skip_redundant_crop(crop_w=125, crop_h=38, sharpness=210.0))

    def test_07_unreadable_plates_and_raw_text_preservation(self):
        """7. Unreadable plates preserve raw text and flag needs_review without fabricating chars."""
        consensus = MultiFramePlateConsensus()
        # Single unreadable reading with garbage characters
        consensus.add_observation(
            PlateCandidateObservation(
                frame_index=50,
                timestamp_sec=2.5,
                raw_text="??#--99!",
                normalized_text="99",
                detector_confidence=0.30,
                ocr_confidence=0.15,
                is_valid_format=False
            )
        )
        res = consensus.compute_consensus(self.ocr)
        self.assertTrue(res.needs_review)
        self.assertFalse(res.is_valid_format)
        self.assertEqual(res.raw_text, "??#--99!")
        self.assertEqual(res.consensus_text, "99")

        # Empty crop test
        empty_consensus = MultiFramePlateConsensus()
        res_empty = empty_consensus.compute_consensus(self.ocr)
        self.assertEqual(res_empty.consensus_text, "")
        self.assertTrue(res_empty.needs_review)

    def test_08_database_idempotency_and_backward_compatibility(self):
        """8. Database insertion idempotency and backwards-compatible OCRResult conversion."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_p = Path(tmp_dir) / "test_safety.db"
            db_mgr = DatabaseManager(db_p)
            repo = EventRepository(db_mgr)

            evt_id = "test_run_cam_gate_main_PLATE_RECOGNITION_track_2_f0_AP00AA0000"
            rec = SecurityEventRecord(
                event_id=evt_id,
                event_type=EventType.PLATE_RECOGNITION.value,
                timestamp="2026-10-29T09:00:00Z",
                camera_id="cam_gate_main",
                processing_run_id="test_run",
                track_id=2,
                vehicle_class="car",
                raw_ocr_text="AP26BH3LL]",
                normalized_plate="AP00AA0000",
                plate_confidence=0.55,
                ocr_confidence=0.88,
                is_valid_format=True,
                state_code="AP",
                state_name="Andhra Pradesh",
                needs_review=False,
                review_status=ReviewStatus.CONFIRMED.value
            )

            # First insertion: succeeds
            ins1, msg1 = repo.insert_event(rec)
            self.assertTrue(ins1)

            # Second insertion with same event_id: idempotent (returns False, event_id)
            ins2, returned_id = repo.insert_event(rec)
            self.assertFalse(ins2)
            self.assertEqual(returned_id, evt_id)

            # Backward compatibility check of ConsensusPlateResult.to_ocr_result()
            c_res = ConsensusPlateResult(
                consensus_text="AP00AA0000",
                raw_text="AP26BH3LL]",
                confidence=0.85,
                is_valid_format=True,
                needs_review=False,
                state_code="AP",
                state_name="Andhra Pradesh"
            )
            ocr_res = c_res.to_ocr_result()
            self.assertIsInstance(ocr_res, OCRResult)
            self.assertEqual(ocr_res.normalized_text, "AP00AA0000")
            self.assertEqual(ocr_res.raw_text, "AP26BH3LL]")


if __name__ == "__main__":
    unittest.main()
