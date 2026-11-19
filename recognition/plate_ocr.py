"""
plate_ocr.py - Modular Pretrained Licence Plate OCR for CampusSecurityAI
Extracts text characters from licence plate crops using local EasyOCR.
Implements conservative Indian vehicle registration normalization and audit tracking.
Supports GPU acceleration and CPU fallback.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union, Dict, Any
import re
import cv2
import numpy as np
import torch
import easyocr


# Standard Indian State and Union Territory 2-letter codes
INDIAN_STATE_CODES = {
    "AN": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Daman and Diu",
    "DL": "Delhi",
    "DN": "Dadra and Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu and Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Regex patterns for Indian vehicle registration formats
# Standard: 2 letters (state) + 1-2 digits (RTO) + 1-3 letters (series) + 1-4 digits (number)
# Example: TN38AB1234, TN01CD5678, CH039359, DL4CAF1234
PATTERN_STANDARD = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})$")

# Older / Vintage / 2-letter + RTO + digits (without alphabetic series)
# Example: TN011234, CH039359
PATTERN_VINTAGE = re.compile(r"^([A-Z]{2})(\d{1,2})(\d{1,4})$")

# Bharat Series (BH): Year (2 digits) + BH + 4 digits + 1-2 letters
# Example: 22BH1234AA
PATTERN_BHARAT = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")

# Position-aware character confusion mappings for conservative Indian registration correction
CHAR_TO_DIGIT: Dict[str, str] = {
    'O': '0', 'I': '1', 'L': '4', 'Z': '2', 'G': '6',
    'S': '5', 'B': '8', 'T': '7', ']': '7', '}': '7',
    ')': '7', '|': '1', '/': '1'
}

CHAR_TO_LETTER: Dict[str, str] = {
    '0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B'
}


@dataclass
class OCRResult:
    """Represents the complete result of an OCR inference on a licence plate crop."""
    raw_text: str                          # Original verbatim text returned by OCR engine
    normalized_text: str                   # Cleaned uppercase alphanumeric candidate text
    confidence: float                      # Aggregate OCR confidence in [0.0, 1.0]
    is_valid_format: bool = False          # True if normalized text conforms to Indian plate pattern
    needs_review: bool = True              # True if reading is uncertain, low confidence, or unverified
    state_code: Optional[str] = None       # Recognized 2-letter state code (e.g. 'TN')
    state_name: Optional[str] = None       # State/UT name (e.g. 'Tamil Nadu')
    raw_tokens: List[Dict[str, Any]] = field(default_factory=list)  # Individual word/token details

    def to_dict(self) -> Dict[str, Any]:
        """Convert OCR result to serializable dictionary."""
        return {
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "confidence": round(self.confidence, 4),
            "is_valid_format": self.is_valid_format,
            "needs_review": self.needs_review,
            "state_code": self.state_code,
            "state_name": self.state_name,
            "raw_tokens": self.raw_tokens,
        }


class LicensePlateOCR:
    """
    Reusable OCR engine for reading characters from vehicle licence plate crops.
    Integrates local EasyOCR inference with conservative Indian plate normalization.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        use_gpu: Optional[bool] = None,
        min_confidence: float = 0.50,
        model_storage_directory: Optional[str] = None
    ):
        """
        Initialize the OCR engine.

        Args:
            languages: List of OCR language codes. Defaults to ['en'].
            use_gpu: True for GPU (CUDA), False for CPU, None for auto-detect.
            min_confidence: Minimum confidence threshold below which plate is flagged for human review.
            model_storage_directory: Optional directory where EasyOCR weights are stored.
        """
        self.languages = languages or ["en"]
        self.min_confidence = float(min_confidence)

        # Resolve compute device
        if use_gpu is None:
            self.use_gpu = torch.cuda.is_available()
        else:
            self.use_gpu = bool(use_gpu and torch.cuda.is_available())

        # Initialize EasyOCR reader
        self.reader = easyocr.Reader(
            self.languages,
            gpu=self.use_gpu,
            model_storage_directory=model_storage_directory,
            verbose=False
        )

    @property
    def device_name(self) -> str:
        """Returns readable name of current OCR inference device."""
        if self.use_gpu and torch.cuda.is_available():
            try:
                return f"GPU ({torch.cuda.get_device_name(0)})"
            except Exception:
                return "GPU (CUDA)"
        return "CPU (Host)"

    def preprocess_plate(self, crop: np.ndarray, upscale: bool = True) -> np.ndarray:
        """
        Preprocess a licence plate crop to enhance character clarity.

        Applies:
        1. Bicubic upscaling if the crop is smaller than typical character recognition heights.
        2. Contrast Limited Adaptive Histogram Equalization (CLAHE) on the luminance channel.
        3. Edge-preserving bilateral smoothing to reduce noise while maintaining character sharpness.

        Args:
            crop: BGR licence plate crop.
            upscale: Whether to upscale small crops.

        Returns:
            Preprocessed BGR numpy image.
        """
        if crop is None or crop.size == 0:
            return crop

        h, w = crop.shape[:2]
        processed = crop.copy()

        # 1. Upscale if crop is too small
        if upscale and (h < 64 or w < 160):
            scale = max(64.0 / max(h, 1), 160.0 / max(w, 1))
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # 2. Contrast Enhancement via CLAHE in LAB color space
        try:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            merged_lab = cv2.merge((cl, a, b))
            enhanced = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
        except Exception:
            enhanced = processed

        # 3. Bilateral filter for edge-preserving denoising
        try:
            denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)
            return denoised
        except Exception:
            return enhanced

    def normalize_plate_text(self, text: str) -> str:
        """
        Conservatively normalize raw OCR text for registration matching.

        Rules:
        - Uppercase all ASCII characters.
        - Remove whitespace, dashes, colons, dots, slashes, and decorative symbols.
        - Strip common high-security plate country identifiers (e.g. leading 'IND' if followed by valid state).
        - DO NOT blindly replace 'O' with '0' or 'I' with '1'.
        - DO NOT fabricate missing characters.

        Args:
            text: Raw OCR string.

        Returns:
            Cleaned alphanumeric uppercase string.
        """
        if not text:
            return ""

        # Convert to uppercase
        normalized = text.upper()

        # Remove whitespace and common punctuation delimiters
        normalized = re.sub(r"[\s\-_.:/\\,;'\"`~|]", "", normalized)

        # Remove non-alphanumeric noise characters (e.g., currency symbols, bullets, brackets)
        normalized = re.sub(r"[^A-Z0-9]", "", normalized)

        # Strip high-security registration plate country watermark 'IND' if prefixing a state code
        # e.g., 'INDTN38AB1234' -> 'TN38AB1234'
        if normalized.startswith("IND") and len(normalized) > 5:
            potential_state = normalized[3:5]
            if potential_state in INDIAN_STATE_CODES:
                normalized = normalized[3:]

        return normalized

    def validate_indian_registration(self, text: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Validate whether a normalized string conforms to recognized Indian vehicle registration patterns.

        Args:
            text: Normalized alphanumeric uppercase string.

        Returns:
            (is_valid, state_code, state_name)
        """
        if not text:
            return False, None, None

        # Check standard pattern: e.g. TN38AB1234
        m_std = PATTERN_STANDARD.match(text)
        if m_std:
            state = m_std.group(1)
            if state in INDIAN_STATE_CODES:
                return True, state, INDIAN_STATE_CODES[state]

        # Check vintage / 2-digit without alpha series: e.g. CH039359, TN011234
        m_vint = PATTERN_VINTAGE.match(text)
        if m_vint:
            state = m_vint.group(1)
            if state in INDIAN_STATE_CODES:
                return True, state, INDIAN_STATE_CODES[state]

        # Check Bharat Series: e.g. 22BH1234AA
        m_bh = PATTERN_BHARAT.match(text)
        if m_bh:
            return True, "BH", "Bharat Series (Pan-India)"

        return False, None, None

    def normalize_plate_positional(self, text: str) -> Tuple[str, bool, Optional[str], Optional[str], bool]:
        """
        Position-aware conservative normalizer for Indian vehicle registration plates.
        Applies letter/digit substitutions strictly by character position only when
        the evidence justifies the correction (e.g. valid state prefix).
        Does NOT invent missing characters or force arbitrary text into plates.

        Returns:
            (normalized_text, is_valid, state_code, state_name, was_corrected)
        """
        if not text:
            return "", False, None, None, False

        cleaned = self.normalize_plate_text(text)
        if not cleaned:
            return "", False, None, None, False

        # 1. Check if already valid without any substitutions
        is_valid, state_code, state_name = self.validate_indian_registration(cleaned)
        if is_valid:
            return cleaned, True, state_code, state_name, False

        # 2. Position-aware conservative correction for standard pattern (LL DD LL DDDD or LL DD L DDDD)
        # Allow glyphs present in CHAR_TO_DIGIT (like ']', '}', ')') to participate in position matching
        allowed_extra = "".join(re.escape(k) for k in CHAR_TO_DIGIT.keys() if not k.isalnum())
        raw_candidate = re.sub(rf"[^A-Z0-9{allowed_extra}]", "", text.upper()) if text else ""
        if len(raw_candidate) not in (9, 10):
            raw_candidate = re.sub(r"[^A-Z0-9]", "", cleaned)

        if len(raw_candidate) in (9, 10):
            st0 = raw_candidate[0]
            st1 = raw_candidate[1]

            # Fix state code letters if needed (e.g. '0L' -> 'DL', 'TM'/'T0' -> 'TN', '4P' -> 'AP')
            if st0 == '0' and st1 == 'L':
                fixed_st0, fixed_st1 = 'D', 'L'
            elif st0 == 'T' and st1 in ('M', '0', 'O', 'H', 'W'):
                fixed_st0, fixed_st1 = 'T', 'N'
            elif st0 == '4' and st1 == 'P':
                fixed_st0, fixed_st1 = 'A', 'P'
            else:
                fixed_st0 = CHAR_TO_LETTER.get(st0, st0) if st0.isdigit() else st0
                fixed_st1 = CHAR_TO_LETTER.get(st1, st1) if st1.isdigit() else st1
            cand_state = fixed_st0 + fixed_st1

            if cand_state in INDIAN_STATE_CODES:
                candidates = []
                # Hypotheses based on candidate length:
                if len(raw_candidate) == 10:
                    # Pos 0..1: State (2 letters)
                    # Pos 2..3: RTO (2 digits)
                    # Pos 4..5: Series (2 letters)
                    # Pos 6..9: Number (4 digits)
                    c = list(raw_candidate)
                    c[0], c[1] = fixed_st0, fixed_st1
                    corr = (1 if (c[0] != st0 or c[1] != st1) else 0)
                    for i in [2, 3]:
                        if c[i] in CHAR_TO_DIGIT:
                            c[i] = CHAR_TO_DIGIT[c[i]]
                            corr += 1
                    for i in [4, 5]:
                        if c[i].isdigit() and c[i] in CHAR_TO_LETTER:
                            c[i] = CHAR_TO_LETTER[c[i]]
                            corr += 1
                    for i in [6, 7, 8, 9]:
                        if c[i] in CHAR_TO_DIGIT:
                            c[i] = CHAR_TO_DIGIT[c[i]]
                            corr += 1
                    res = "".join(c)
                    if PATTERN_STANDARD.match(res):
                        candidates.append((corr, res))
                elif len(raw_candidate) == 9:
                    # Hyp A: 2 series letters (pos 4, 5) + 3 digits (pos 6, 7, 8)
                    c = list(raw_candidate)
                    c[0], c[1] = fixed_st0, fixed_st1
                    corr = (1 if (c[0] != st0 or c[1] != st1) else 0)
                    for i in [2, 3]:
                        if c[i] in CHAR_TO_DIGIT:
                            c[i] = CHAR_TO_DIGIT[c[i]]
                            corr += 1
                    for i in [4, 5]:
                        if c[i].isdigit() and c[i] in CHAR_TO_LETTER:
                            c[i] = CHAR_TO_LETTER[c[i]]
                            corr += 1
                    for i in [6, 7, 8]:
                        if c[i] in CHAR_TO_DIGIT:
                            c[i] = CHAR_TO_DIGIT[c[i]]
                            corr += 1
                    res = "".join(c)
                    if PATTERN_STANDARD.match(res):
                        candidates.append((corr, res))

                    # Hyp B: 1 series letter (pos 4) + 4 digits (pos 5, 6, 7, 8)
                    c2 = list(raw_candidate)
                    c2[0], c2[1] = fixed_st0, fixed_st1
                    corr2 = (1 if (c2[0] != st0 or c2[1] != st1) else 0)
                    for i in [2, 3]:
                        if c2[i] in CHAR_TO_DIGIT:
                            c2[i] = CHAR_TO_DIGIT[c2[i]]
                            corr2 += 1
                    if c2[4].isdigit() and c2[4] in CHAR_TO_LETTER:
                        c2[4] = CHAR_TO_LETTER[c2[4]]
                        corr2 += 1
                    for i in [5, 6, 7, 8]:
                        if c2[i] in CHAR_TO_DIGIT:
                            c2[i] = CHAR_TO_DIGIT[c2[i]]
                            corr2 += 1
                    res2 = "".join(c2)
                    if PATTERN_STANDARD.match(res2):
                        candidates.append((corr2, res2))

                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    best_corr, best_res = candidates[0]
                    # Only accept if conservative (at most 4 character corrections)
                    if best_corr <= 4:
                        return best_res, True, cand_state, INDIAN_STATE_CODES[cand_state], (best_corr > 0)

        # Retain raw candidate without fabricating missing/arbitrary chars
        return cleaned, False, None, None, False


    def read_plate(
        self,
        crop_input: Union[np.ndarray, str, Path],
        preprocess: bool = False
    ) -> OCRResult:
        """
        Perform OCR on a licence plate crop.

        Args:
            crop_input: BGR numpy array or file path to plate crop.
            preprocess: Whether to apply contrast and edge enhancement before OCR.

        Returns:
            Structured OCRResult containing raw text, normalized candidate,
            confidence scores, and validation flags.
        """
        # Validate crop input
        if crop_input is None:
            return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)

        if isinstance(crop_input, (str, Path)):
            path = Path(crop_input)
            if not path.is_file():
                return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)
            crop = cv2.imread(str(path))
            if crop is None or crop.size == 0:
                return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)
        elif isinstance(crop_input, np.ndarray):
            if crop_input.size == 0 or crop_input.ndim != 3:
                return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)
            crop = crop_input
        else:
            return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)

        # Degenerate size check (e.g. tiny crops with width or height < 5 px)
        if crop.shape[0] < 5 or crop.shape[1] < 5:
            return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)

        # Apply preprocessing if requested
        img_for_ocr = self.preprocess_plate(crop) if preprocess else crop

        # Run OCR
        try:
            detections = self.reader.readtext(img_for_ocr)
        except Exception:
            return OCRResult(raw_text="", normalized_text="", confidence=0.0, is_valid_format=False, needs_review=True)

        if not detections:
            # If initial run with raw image returned nothing and preprocessing was not enabled, try preprocessing fallback
            if not preprocess:
                try:
                    preprocessed_crop = self.preprocess_plate(crop)
                    detections = self.reader.readtext(preprocessed_crop)
                except Exception:
                    pass

        if not detections:
            return OCRResult(
                raw_text="",
                normalized_text="",
                confidence=0.0,
                is_valid_format=False,
                needs_review=True,
                raw_tokens=[]
            )

        # Parse token results
        raw_tokens: List[Dict[str, Any]] = []
        token_texts: List[str] = []
        token_confs: List[float] = []

        # Sort tokens top-to-bottom, left-to-right based on bounding box
        def get_sort_key(item):
            # item[0] is polygon [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            poly = item[0]
            try:
                min_y = float(poly[0][1])
                min_x = float(poly[0][0])
                return (min_y // 30, min_x)  # Group by approximate text line
            except Exception:
                return (0, 0)

        sorted_detections = sorted(detections, key=get_sort_key)

        for poly, text, conf in sorted_detections:
            t = str(text).strip()
            c = float(conf)
            if not t:
                continue

            token_texts.append(t)
            token_confs.append(c)

            # Convert polygon coords to serializable list of [x, y] ints
            try:
                poly_list = [[int(round(pt[0])), int(round(pt[1]))] for pt in poly]
            except Exception:
                poly_list = []

            raw_tokens.append({
                "text": t,
                "confidence": round(c, 4),
                "polygon": poly_list
            })

        if not token_texts:
            return OCRResult(
                raw_text="",
                normalized_text="",
                confidence=0.0,
                is_valid_format=False,
                needs_review=True,
                raw_tokens=[]
            )

        # Construct raw verbatim text preserving spaces and punctuation
        raw_text = " ".join(token_texts)

        # Calculate average confidence
        avg_confidence = float(np.mean(token_confs)) if token_confs else 0.0

        # Construct normalized candidate text
        # 1. First, try standard normalization and direct validation
        candidate_normalized = self.normalize_plate_text(raw_text)
        is_valid, state_code, state_name = self.validate_indian_registration(candidate_normalized)
        was_substituted = False

        # 2. If not valid directly, apply conservative position-aware normalization
        if not is_valid:
            pos_norm, pos_valid, pos_state, pos_name, was_corr = self.normalize_plate_positional(candidate_normalized)
            if pos_valid:
                candidate_normalized = pos_norm
                is_valid = True
                state_code = pos_state
                state_name = pos_name
                was_substituted = was_corr

        # 3. If combined normalization didn't match directly, check if individual tokens match
        # (common when tiny IND hologram token is prepended: e.g. ['tnTn', 'CH-03-9359'])
        if not is_valid and len(token_texts) > 1:
            for t, c in zip(token_texts, token_confs):
                norm_single = self.normalize_plate_text(t)
                val_single, s_code, s_name = self.validate_indian_registration(norm_single)
                if not val_single:
                    pos_norm_s, val_single, s_code, s_name, was_c = self.normalize_plate_positional(norm_single)
                    if val_single:
                        norm_single = pos_norm_s
                        was_substituted = was_c

                if val_single:
                    candidate_normalized = norm_single
                    is_valid = True
                    state_code = s_code
                    state_name = s_name
                    avg_confidence = c
                    break

        # Mark whether reading requires human verification
        # Needs review if:
        # 1. Normalized text does not match a valid Indian format, OR
        # 2. OCR confidence is below threshold, OR
        # 3. Text length is too short (< 6 characters), OR
        # 4. Any character was substituted by position-aware correction
        needs_review = (
            not is_valid
            or (avg_confidence < self.min_confidence)
            or (len(candidate_normalized) < 6)
            or was_substituted
        )

        return OCRResult(
            raw_text=raw_text,
            normalized_text=candidate_normalized,
            confidence=avg_confidence,
            is_valid_format=is_valid,
            needs_review=needs_review,
            state_code=state_code,
            state_name=state_name,
            raw_tokens=raw_tokens
        )
