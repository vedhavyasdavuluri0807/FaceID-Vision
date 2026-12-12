"""Tests for YuNet + SFace + FastFaceTracker + FaceRecognitionPipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from faceid_vision.config import PROJECT_ROOT, AppConfig
from faceid_vision.storage.database import DecryptedProfileEmbeddings
from faceid_vision.vision.detector import DetectedFace
from faceid_vision.vision.pipeline import FaceRecognitionPipeline
from faceid_vision.vision.recognizer import SFaceRecognizer
from faceid_vision.vision.tracker import FastFaceTracker


def test_sface_gallery_matching_and_unknown_rejection() -> None:
    sface_path = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
    assert sface_path.exists(), "Run scripts/download_models.py before tests."

    rng = np.random.default_rng(42)
    alice_1 = rng.normal(size=128).astype(np.float32)
    alice_1 /= np.linalg.norm(alice_1)
    alice_probe = alice_1 + rng.normal(scale=0.05, size=128).astype(np.float32)
    alice_probe /= np.linalg.norm(alice_probe)

    unknown_probe = rng.normal(size=128).astype(np.float32)
    unknown_probe /= np.linalg.norm(unknown_probe)

    gallery = [
        DecryptedProfileEmbeddings(
            profile_id="uuid-alice",
            display_name="Alice",
            model_version="sface_2021dec",
            embeddings=[alice_1],
        )
    ]

    match = SFaceRecognizer.match_gallery(alice_probe, gallery, threshold=0.38)
    assert match.matched is True
    assert match.profile_id == "uuid-alice"
    assert match.display_name == "Alice"
    assert match.similarity > 0.8

    no_match = SFaceRecognizer.match_gallery(unknown_probe, gallery, threshold=0.38)
    assert no_match.matched is False
    assert no_match.profile_id is None
    assert no_match.display_name == "Unknown"


def test_fast_face_tracker_handles_rapid_movement_and_multiple_faces() -> None:
    tracker = FastFaceTracker(max_age_frames=5, iou_threshold=0.25)

    def _det(x: int, y: int, w: int = 120, h: int = 120) -> DetectedFace:
        row = np.zeros(15, dtype=np.float32)
        row[0:4] = [x, y, w, h]
        row[14] = 0.95
        return DetectedFace(
            bbox=(x, y, w, h),
            score=0.95,
            landmarks=np.zeros((5, 2), dtype=np.float32),
            raw_yunet_row=row,
        )

    # Frame 1: two faces
    p1 = tracker.update([_det(100, 100), _det(600, 120)])
    assert len(p1) == 2
    t_left, _ = p1[0]
    t_right, _ = p1[1]
    assert t_left.track_id != t_right.track_id

    # Frame 2: rapid horizontal shift (65px jump) -> center-distance gating preserves track IDs
    p2 = tracker.update([_det(165, 102), _det(655, 125)])
    assert p2[0][0].track_id == t_left.track_id
    assert p2[1][0].track_id == t_right.track_id
    # Immediate coordinate snap (no laggy smoothing)
    assert p2[0][0].bbox == (165, 102, 120, 120)


def test_tracker_anti_flicker_and_multi_face_exclusivity(tmp_path: Path) -> None:
    cfg = AppConfig.from_env(base_dir=PROJECT_ROOT)
    cfg.data_dir = tmp_path
    pipeline = FaceRecognitionPipeline(cfg)

    # Anti-flicker: known track ignores single transient Unknown frame
    tracker = FastFaceTracker()
    row = np.zeros(15, dtype=np.float32)
    row[0:4] = [100, 100, 120, 120]
    row[14] = 0.95
    det = DetectedFace(
        bbox=(100, 100, 120, 120),
        score=0.95,
        landmarks=np.zeros((5, 2), dtype=np.float32),
        raw_yunet_row=row,
    )
    track, _ = tracker.update([det])[0]
    track.record_identity(
        frame_idx=1,
        profile_id="p-alice",
        display_name="Alice",
        similarity=0.65,
        threshold=0.38,
    )
    assert track.is_known is True and track.display_name == "Alice"

    # Single blurred miss does not immediately flicker to Unknown
    track.record_identity(
        frame_idx=2,
        profile_id=None,
        display_name="Unknown",
        similarity=0.25,
        threshold=0.38,
    )
    assert track.is_known is True and track.display_name == "Alice"

    # Ambiguity margin rejects borderline match between two close profiles
    rng = np.random.default_rng(7)
    base = rng.normal(size=128).astype(np.float32)
    base /= np.linalg.norm(base)
    orth = rng.normal(size=128).astype(np.float32)
    orth -= np.dot(orth, base) * base
    orth /= np.linalg.norm(orth)
    # Create two profiles ~0.43 and ~0.41 cosine similarity with probe (margin < 0.05 and < 0.38+0.12)
    p_a = (0.43 * base + np.sqrt(1 - 0.43**2) * orth).astype(np.float32)
    p_b = (0.41 * base + np.sqrt(1 - 0.41**2) * orth).astype(np.float32)
    gallery = [
        DecryptedProfileEmbeddings("p1", "Person1", "sface_2021dec", [p_a]),
        DecryptedProfileEmbeddings("p2", "Person2", "sface_2021dec", [p_b]),
    ]
    ambiguous = SFaceRecognizer.match_gallery(base, gallery, threshold=0.38, ambiguity_margin=0.05)
    assert ambiguous.matched is False and ambiguous.display_name == "Unknown"
    assert pipeline is not None


def test_pipeline_runs_720p_frame_and_extracts_sface_feature(tmp_path: Path) -> None:
    cfg = AppConfig.from_env(base_dir=PROJECT_ROOT)
    cfg.data_dir = tmp_path
    pipeline = FaceRecognitionPipeline(cfg)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = pipeline.process_frame(frame)
    assert res.detected_count == 0
    assert res.inference_ms >= 0.0

    # Direct SFace feature extraction on aligned crop input
    row = np.array(
        [400, 200, 160, 180, 445, 260, 515, 260, 480, 295, 450, 335, 510, 335, 0.99],
        dtype=np.float32,
    )
    emb = pipeline.recognizer.extract_embedding(frame, row)
    assert emb.shape == (128,)
    assert emb.dtype == np.float32
