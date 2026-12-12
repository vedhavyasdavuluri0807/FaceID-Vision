"""SFace CPU facial embedding extractor and cosine matcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from faceid_vision.config import SFACE_MODEL
from faceid_vision.storage.database import DecryptedProfileEmbeddings


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Result of matching a facial embedding against enrolled profiles."""

    matched: bool
    profile_id: str | None
    display_name: str
    similarity: float


class SFaceRecognizer:
    """Wrapper around OpenCV FaceRecognizerSF (SFace) for 128-D embeddings."""

    def __init__(self, model_path: Path, model_version: str = SFACE_MODEL.version_tag) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SFace model not found at {self.model_path}")
        self.model_version = model_version
        self._recognizer = cv2.FaceRecognizerSF.create(
            str(self.model_path),
            "",
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def extract_embedding(self, frame_bgr: np.ndarray, raw_yunet_row: np.ndarray) -> np.ndarray:
        """Align face via YuNet landmarks, normalize extreme lighting, and extract 128-D embedding."""
        aligned = self._recognizer.alignCrop(frame_bgr, raw_yunet_row)
        # Apply gentle CLAHE luminance normalization only under dim or harsh lighting
        gray_mean = float(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).mean())
        if gray_mean < 60.0 or gray_mean > 215.0:
            lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
            l_norm = clahe.apply(l_chan)
            aligned = cv2.cvtColor(cv2.merge((l_norm, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        feature = self._recognizer.feature(aligned)
        vec = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32, copy=False)

    @staticmethod
    def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """Compute cosine similarity between two facial embeddings."""
        a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
        b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    @classmethod
    def match_gallery(
        cls,
        embedding: np.ndarray,
        gallery: list[DecryptedProfileEmbeddings],
        threshold: float,
        ambiguity_margin: float = 0.04,
    ) -> MatchResult:
        """Find best matching profile above threshold with margin-based unknown rejection."""
        if not gallery:
            return MatchResult(matched=False, profile_id=None, display_name="Unknown", similarity=0.0)

        probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
        probe_norm = float(np.linalg.norm(probe))
        if probe_norm <= 1e-8:
            return MatchResult(matched=False, profile_id=None, display_name="Unknown", similarity=0.0)
        probe = probe / probe_norm

        scored_profiles: list[tuple[float, DecryptedProfileEmbeddings]] = []

        for profile in gallery:
            if not profile.embeddings:
                continue
            matrix = np.vstack(profile.embeddings).astype(np.float32, copy=False)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            normalized = matrix / norms
            sims = np.sort(normalized @ probe)[::-1]
            max_sim = float(sims[0])
            if len(sims) >= 2:
                top2_mean = float(np.mean(sims[:2]))
                profile_score = 0.65 * max_sim + 0.35 * top2_mean
            else:
                profile_score = max_sim
            scored_profiles.append((profile_score, profile))

        if not scored_profiles:
            return MatchResult(matched=False, profile_id=None, display_name="Unknown", similarity=0.0)

        scored_profiles.sort(key=lambda item: item[0], reverse=True)
        best_score, best_profile = scored_profiles[0]
        second_score = scored_profiles[1][0] if len(scored_profiles) > 1 else -1.0

        if best_score >= threshold:
            # Reject ambiguous borderline matches between two close profiles unless clearly high confidence
            if (
                len(scored_profiles) > 1
                and (best_score - second_score) < ambiguity_margin
                and best_score < (threshold + 0.12)
            ):
                return MatchResult(
                    matched=False,
                    profile_id=None,
                    display_name="Unknown",
                    similarity=max(0.0, best_score),
                )
            return MatchResult(
                matched=True,
                profile_id=best_profile.profile_id,
                display_name=best_profile.display_name,
                similarity=best_score,
            )

        return MatchResult(
            matched=False,
            profile_id=None,
            display_name="Unknown",
            similarity=max(0.0, best_score),
        )
