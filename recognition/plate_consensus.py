"""
plate_consensus.py - Multi-Frame Temporal ANPR Consensus for CampusSecurityAI
Combines repeated OCR observations across frames for a tracked vehicle,
aligns candidate strings using Needleman-Wunsch global alignment,
weights evidence by detector confidence, OCR confidence, and crop sharpness,
and applies conservative validation without character fabrication.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set
import re
import cv2
import numpy as np

from recognition.plate_ocr import (
    INDIAN_STATE_CODES,
    CHAR_TO_DIGIT,
    CHAR_TO_LETTER,
    PATTERN_STANDARD,
    PATTERN_VINTAGE,
    PATTERN_BHARAT,
    OCRResult,
    LicensePlateOCR,
)


@dataclass
class PlateCandidateObservation:
    """Represents a single-frame OCR observation of a licence plate crop."""
    frame_index: int
    timestamp_sec: float
    raw_text: str
    normalized_text: str
    detector_confidence: float
    ocr_confidence: float
    is_valid_format: bool
    state_code: Optional[str] = None
    state_name: Optional[str] = None
    crop_width: int = 0
    crop_height: int = 0
    aspect_ratio: float = 0.0
    crop_sharpness: float = 0.0       # Laplacian variance
    raw_tokens: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        """
        Composite quality score weighting detector confidence, OCR confidence,
        crop sharpness, and format validity bonus.
        """
        # Crop sharpness normalization (Laplacian variance typically 30 to 500+)
        sharp_factor = min(1.5, max(0.2, self.crop_sharpness / 150.0))
        # Format validity bonus: small prior boost for valid registration syntax
        valid_bonus = 1.25 if self.is_valid_format else 1.0
        # Text length plausibility: standard Indian plates are 8-10 chars
        clean_len = len(re.sub(r"[^A-Z0-9]", "", self.normalized_text))
        len_factor = 1.1 if 8 <= clean_len <= 10 else (0.8 if clean_len < 5 else 1.0)
        
        return self.detector_confidence * max(0.05, self.ocr_confidence) * sharp_factor * valid_bonus * len_factor

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "detector_confidence": round(self.detector_confidence, 4),
            "ocr_confidence": round(self.ocr_confidence, 4),
            "is_valid_format": self.is_valid_format,
            "state_code": self.state_code,
            "state_name": self.state_name,
            "crop_width": self.crop_width,
            "crop_height": self.crop_height,
            "aspect_ratio": round(self.aspect_ratio, 2),
            "crop_sharpness": round(self.crop_sharpness, 1),
        }


@dataclass
class ConsensusPlateResult:
    """Represents the multi-frame consolidated plate recognition outcome."""
    consensus_text: str                          # Final agreed plate candidate
    raw_text: str                                # Most representative raw OCR string
    confidence: float                            # Aggregate consensus confidence
    is_valid_format: bool                        # Format validity against Indian standards
    needs_review: bool                           # True if ambiguous, weak, or unverified
    state_code: Optional[str] = None
    state_name: Optional[str] = None
    observation_count: int = 0                   # Total observations considered
    char_agreement_rates: List[float] = field(default_factory=list)  # Agreement per character column
    evidence_frame_indices: List[int] = field(default_factory=list)

    def to_ocr_result(self) -> OCRResult:
        """Convert consensus outcome into standard OCRResult for backward compatibility."""
        return OCRResult(
            raw_text=self.raw_text,
            normalized_text=self.consensus_text,
            confidence=self.confidence,
            is_valid_format=self.is_valid_format,
            needs_review=self.needs_review,
            state_code=self.state_code,
            state_name=self.state_name,
            raw_tokens=[]
        )


def compute_crop_sharpness(crop: Optional[np.ndarray]) -> float:
    """Calculates focus/sharpness measure via Laplacian variance."""
    if crop is None or crop.size == 0:
        return 0.0
    try:
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return 0.0


def is_valid_plate_candidate(
    plate_bbox: Tuple[float, float, float, float],
    vehicle_bbox: Optional[Tuple[float, float, float, float]] = None,
    vehicle_class: Optional[str] = None,
    min_aspect_ratio: float = 0.6,
    max_aspect_ratio: float = 6.5,
) -> Tuple[bool, str]:
    """
    False-positive filter based on vehicle geometry, aspect ratio, and location.
    
    Prevents window reflections and non-plate graphics from polluting OCR pipeline:
    - Rejects boxes with abnormal aspect ratio (e.g. tall vertical slivers or ultra-wide banners).
    - For 4-wheel vehicles (cars, buses, trucks), ensures candidate lies in lower bumper/grille region,
      rejecting passenger cabin/window reflections.
    """
    px1, py1, px2, py2 = plate_bbox
    pw = max(0.0, px2 - px1)
    ph = max(0.0, py2 - py1)

    if pw < 5.0 or ph < 5.0:
        return False, "crop_too_small"

    ar = pw / ph
    if ar < min_aspect_ratio or ar > max_aspect_ratio:
        return False, f"invalid_aspect_ratio_{ar:.2f}"

    # Vehicle spatial region prior
    if vehicle_bbox is not None and vehicle_class in ("car", "bus", "truck"):
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vh = max(1.0, vy2 - vy1)
        plate_cy = (py1 + py2) / 2.0
        rel_y = (plate_cy - vy1) / vh

        # Genuine car/truck bumper plates are mounted in the lower body (rel_y >= 0.38)
        # Window/roof reflections typically occur in rel_y < 0.38
        if rel_y < 0.38:
            return False, f"upper_cabin_reflection_y_{rel_y:.2f}"

    return True, "valid_candidate"


def needleman_wunsch_align(seq1: str, seq2: str) -> Tuple[str, str]:
    """
    Global sequence alignment between two strings with character-class affinity.
    Handles differing string lengths, insertions, and deletions explainably.
    """
    n, m = len(seq1), len(seq2)
    if n == 0:
        return "-" * m, seq2
    if m == 0:
        return seq1, "-" * n

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    gap_penalty = -2.0

    for i in range(n + 1):
        dp[i][0] = gap_penalty * i
    for j in range(m + 1):
        dp[0][j] = gap_penalty * j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c1, c2 = seq1[i - 1], seq2[j - 1]
            if c1 == c2:
                score = 3.0
            elif (c1.isdigit() and c2.isdigit()) or (c1.isalpha() and c2.isalpha()):
                # Same character class penalty is milder
                score = -0.5
            elif (c1 in CHAR_TO_DIGIT and CHAR_TO_DIGIT[c1] == c2) or (c2 in CHAR_TO_DIGIT and CHAR_TO_DIGIT[c2] == c1):
                # Known OCR confusion pair (e.g. 8/B, Z/2, L/4, ]/7)
                score = 1.0
            elif (c1 in CHAR_TO_LETTER and CHAR_TO_LETTER[c1] == c2) or (c2 in CHAR_TO_LETTER and CHAR_TO_LETTER[c2] == c1):
                score = 1.0
            else:
                score = -2.0

            dp[i][j] = max(
                dp[i - 1][j - 1] + score,
                dp[i - 1][j] + gap_penalty,
                dp[i][j - 1] + gap_penalty
            )

    # Traceback
    a1, a2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c1, c2 = seq1[i - 1], seq2[j - 1]
            match_score = 3.0 if c1 == c2 else (-0.5 if (c1.isdigit() == c2.isdigit()) else -2.0)
            if (c1 in CHAR_TO_DIGIT and CHAR_TO_DIGIT[c1] == c2) or (c2 in CHAR_TO_DIGIT and CHAR_TO_DIGIT[c2] == c1):
                match_score = 1.0
            if abs(dp[i][j] - (dp[i - 1][j - 1] + match_score)) < 1e-4:
                a1.append(c1)
                a2.append(c2)
                i -= 1
                j -= 1
                continue
        if i > 0 and abs(dp[i][j] - (dp[i - 1][j] + gap_penalty)) < 1e-4:
            a1.append(seq1[i - 1])
            a2.append("-")
            i -= 1
        else:
            a1.append("-")
            a2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(a1)), "".join(reversed(a2))


class MultiFramePlateConsensus:
    """
    Manages bounded multi-frame OCR observation history for a tracked vehicle
    and computes confidence-weighted character consensus.
    """

    def __init__(self, max_candidates: int = 15):
        self.max_candidates = max_candidates
        self.observations: List[PlateCandidateObservation] = []
        self._last_crop_dim: Tuple[int, int] = (0, 0)
        self._last_crop_sharpness: float = 0.0

    def should_skip_redundant_crop(self, crop_w: int, crop_h: int, sharpness: float) -> bool:
        """
        Detects whether a newly proposed crop is nearly identical in geometry and focus
        to the immediately preceding observation, preventing redundant OCR inference.
        """
        if not self.observations:
            return False
        prev_w, prev_h = self._last_crop_dim
        dw = abs(crop_w - prev_w)
        dh = abs(crop_h - prev_h)
        ds = abs(sharpness - self._last_crop_sharpness)
        # Skip if dimensions shifted by <= 2px and sharpness variation < 5%
        if dw <= 2 and dh <= 2 and ds < (0.05 * max(1.0, self._last_crop_sharpness)):
            return True
        return False

    def add_observation(self, obs: PlateCandidateObservation) -> None:
        """Adds a new observation and maintains bounded capacity."""
        self._last_crop_dim = (obs.crop_width, obs.crop_height)
        self._last_crop_sharpness = obs.crop_sharpness
        self.observations.append(obs)

        # Enforce memory bounds: retain highest-quality observations if capacity exceeded
        if len(self.observations) > self.max_candidates:
            # Sort by composite score and keep top max_candidates
            self.observations.sort(key=lambda o: o.composite_score, reverse=True)
            self.observations = self.observations[:self.max_candidates]
            # Restore frame index ordering
            self.observations.sort(key=lambda o: o.frame_index)

    def compute_consensus(self, ocr_engine: Optional[LicensePlateOCR] = None) -> ConsensusPlateResult:
        """
        Computes conservative character-level consensus across all recorded observations.
        
        Algorithm:
        1. Filters out empty OCR strings.
        2. Selects highest-composite-score candidate as the anchor string.
        3. Pairwise aligns all other candidates to anchor via Needleman-Wunsch.
        4. Accumulates confidence-weighted character votes per column.
        5. Prunes columns dominated by insertion artifacts / gaps.
        6. Applies conservative Indian registration syntax disambiguation.
        7. If evidence is contradictory or weak, sets needs_review = True without fabricating characters.
        """
        # Filter non-empty alphanumeric readings
        valid_obs = [o for o in self.observations if re.sub(r"[^A-Z0-9]", "", o.normalized_text)]
        if not valid_obs:
            # Handle empty / unreadable observations safely
            best_raw = self.observations[0].raw_text if self.observations else ""
            return ConsensusPlateResult(
                consensus_text="",
                raw_text=best_raw,
                confidence=0.0,
                is_valid_format=False,
                needs_review=True,
                observation_count=len(self.observations)
            )

        # Single observation shortcut
        if len(valid_obs) == 1:
            o = valid_obs[0]
            return ConsensusPlateResult(
                consensus_text=o.normalized_text,
                raw_text=o.raw_text,
                confidence=o.ocr_confidence,
                is_valid_format=o.is_valid_format,
                needs_review=(not o.is_valid_format or o.ocr_confidence < 0.50),
                state_code=o.state_code,
                state_name=o.state_name,
                observation_count=1,
                char_agreement_rates=[1.0] * len(o.normalized_text),
                evidence_frame_indices=[o.frame_index]
            )

        # 1. Select anchor candidate (highest composite score)
        valid_obs.sort(key=lambda o: o.composite_score, reverse=True)
        anchor_obs = valid_obs[0]
        anchor_clean = re.sub(r"[^A-Z0-9]", "", anchor_obs.normalized_text)

        # 2. Align all candidates against anchor
        aligned_candidates: List[Tuple[str, float, int]] = [(anchor_clean, anchor_obs.composite_score, anchor_obs.frame_index)]
        max_aligned_len = len(anchor_clean)

        for obs in valid_obs[1:]:
            cand_clean = re.sub(r"[^A-Z0-9]", "", obs.normalized_text)
            if not cand_clean:
                continue
            a_anchor, a_cand = needleman_wunsch_align(anchor_clean, cand_clean)
            aligned_candidates.append((a_cand, obs.composite_score, obs.frame_index))
            if len(a_cand) > max_aligned_len:
                max_aligned_len = len(a_cand)

        # 3. Column-wise confidence-weighted character voting
        columns_votes: List[Dict[str, float]] = [{} for _ in range(max_aligned_len)]
        total_col_weight: List[float] = [0.0] * max_aligned_len

        for cand_str, weight, _ in aligned_candidates:
            # Pad string with gaps if shorter than max_aligned_len
            padded = cand_str.ljust(max_aligned_len, "-")
            for col_idx, ch in enumerate(padded):
                columns_votes[col_idx][ch] = columns_votes[col_idx].get(ch, 0.0) + weight
                total_col_weight[col_idx] += weight

        # 4. Resolve character consensus per column
        consensus_chars: List[str] = []
        agreement_rates: List[float] = []

        for col_idx, col in enumerate(columns_votes):
            tot = max(1e-6, total_col_weight[col_idx])
            gap_weight = col.get("-", 0.0)
            char_votes = {k: v for k, v in col.items() if k != "-"}

            if not char_votes:
                continue  # Pure gap column

            best_char, best_wt = max(char_votes.items(), key=lambda item: item[1])
            # Prune gap-dominated column (insertion artifact)
            if gap_weight > (0.60 * tot) and best_wt < (0.35 * tot):
                continue

            consensus_chars.append(best_char)
            agreement_rates.append(round(best_wt / tot, 3))

        raw_consensus = "".join(consensus_chars)

        # 5. Apply conservative validation & positional correction
        final_text = raw_consensus
        is_valid = False
        state_code = None
        state_name = None

        if ocr_engine is not None:
            norm_res, norm_valid, norm_st, norm_st_name, _ = ocr_engine.normalize_plate_positional(raw_consensus)
            if norm_valid:
                final_text = norm_res
                is_valid = True
                state_code = norm_st
                state_name = norm_st_name
            else:
                v, st, st_n = ocr_engine.validate_indian_registration(raw_consensus)
                if v:
                    final_text = raw_consensus
                    is_valid = True
                    state_code = st
                    state_name = st_n
        else:
            # Direct regex validation if engine not passed
            m = PATTERN_STANDARD.match(raw_consensus) or PATTERN_VINTAGE.match(raw_consensus)
            if m:
                st = m.group(1)
                if st in INDIAN_STATE_CODES:
                    is_valid = True
                    state_code = st
                    state_name = INDIAN_STATE_CODES[st]

        # 6. Quality & Review Determination
        # Calculate aggregate confidence
        mean_agreement = float(np.mean(agreement_rates)) if agreement_rates else 0.0
        anchor_conf = anchor_obs.ocr_confidence
        consensus_conf = round(float(np.clip(anchor_conf * 0.5 + mean_agreement * 0.5, 0.0, 1.0)), 4)

        # Flag for review if:
        # - Format is invalid, OR
        # - Mean agreement < 0.65, OR
        # - Confidence is low (< 0.40), OR
        # - Number of observations < 2 for an unvalidated plate
        needs_review = (not is_valid) or (mean_agreement < 0.60) or (consensus_conf < 0.40)

        # Pick best raw text for evidence
        best_raw_obs = max(valid_obs, key=lambda o: o.ocr_confidence)

        return ConsensusPlateResult(
            consensus_text=final_text,
            raw_text=best_raw_obs.raw_text,
            confidence=consensus_conf,
            is_valid_format=is_valid,
            needs_review=needs_review,
            state_code=state_code,
            state_name=state_name,
            observation_count=len(self.observations),
            char_agreement_rates=agreement_rates,
            evidence_frame_indices=[o.frame_index for o in valid_obs]
        )
