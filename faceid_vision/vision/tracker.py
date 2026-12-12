"""Low-latency multi-face tracker tuned for rapid head movements without lag."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from faceid_vision.vision.detector import DetectedFace


@dataclass(slots=True)
class FaceTrack:
    """Tracked face state across consecutive video frames."""

    track_id: int
    bbox: tuple[int, int, int, int]
    velocity: tuple[float, float] = (0.0, 0.0)
    score: float = 0.0
    age_frames: int = 0
    missed_frames: int = 0
    last_embed_frame: int = -1000
    last_embed_bbox: tuple[int, int, int, int] | None = None

    profile_id: str | None = None
    display_name: str = "Analyzing..."
    similarity: float = 0.0
    is_known: bool = False
    unknown_streak: int = 0
    candidate_switch_id: str | None = None
    candidate_switch_streak: int = 0
    label_history: deque[tuple[str | None, str, float]] = field(
        default_factory=lambda: deque(maxlen=5)
    )

    def predicted_center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        cx = x + w * 0.5 + self.velocity[0] * 0.5
        cy = y + h * 0.5 + self.velocity[1] * 0.5
        return cx, cy

    def predicted_bbox(self) -> tuple[int, int, int, int]:
        x, y, w, h = self.bbox
        return (
            int(round(x + self.velocity[0] * 0.5)),
            int(round(y + self.velocity[1] * 0.5)),
            w,
            h,
        )

    def needs_embedding(self, frame_idx: int, interval_frames: int) -> bool:
        if self.last_embed_frame < 0:
            return True
        if (frame_idx - self.last_embed_frame) >= interval_frames:
            return True
        if self.last_embed_bbox is not None:
            lx, ly, lw, lh = self.last_embed_bbox
            cx, cy, cw, ch = self.bbox
            dx = abs((cx + cw * 0.5) - (lx + lw * 0.5))
            dy = abs((cy + ch * 0.5) - (ly + lh * 0.5))
            if dx > max(18.0, lw * 0.22) or dy > max(18.0, lh * 0.22):
                return True
            if abs(cw - lw) > max(15.0, lw * 0.20):
                return True
        return False

    def record_identity(
        self,
        *,
        frame_idx: int,
        profile_id: str | None,
        display_name: str,
        similarity: float,
        threshold: float,
    ) -> None:
        self.last_embed_frame = frame_idx
        self.last_embed_bbox = self.bbox
        self.label_history.append((profile_id, display_name, similarity))

        # Prevent sudden single-frame identity switches between two different known profiles
        if self.is_known and self.profile_id is not None:
            if profile_id is None:
                self.unknown_streak += 1
                self.candidate_switch_id = None
                self.candidate_switch_streak = 0
                # Hold known label across a single transient blurred frame
                if self.unknown_streak < 2:
                    return
                self.profile_id = None
                self.display_name = "Unknown"
                self.similarity = similarity
                self.is_known = False
                return

            if profile_id != self.profile_id:
                self.unknown_streak = 0
                if self.candidate_switch_id == profile_id:
                    self.candidate_switch_streak += 1
                else:
                    self.candidate_switch_id = profile_id
                    self.candidate_switch_streak = 1
                # Require 2 consecutive frames (or very high confidence) to switch known identities
                if self.candidate_switch_streak < 2 and similarity < (threshold + 0.14):
                    return
                self.profile_id = profile_id
                self.display_name = display_name
                self.similarity = similarity
                self.is_known = True
                self.candidate_switch_id = None
                self.candidate_switch_streak = 0
                return

            # Same known profile confirmed
            self.unknown_streak = 0
            self.candidate_switch_id = None
            self.candidate_switch_streak = 0
            self.display_name = display_name
            self.similarity = similarity
            return

        # Currently Unknown / Analyzing: lock in immediately on strong match
        if profile_id is not None and similarity >= (threshold + 0.05):
            self.unknown_streak = 0
            self.profile_id = profile_id
            self.display_name = display_name
            self.similarity = similarity
            self.is_known = True
            return

        # Weighted majority vote over short window for borderline observations
        scores: dict[str | None, float] = {}
        for pid, _, sim in self.label_history:
            weight = max(0.2, sim) if pid is not None else 0.45
            scores[pid] = scores.get(pid, 0.0) + weight
        winner_pid = max(scores, key=lambda k: scores[k])

        if winner_pid is None:
            self.profile_id = None
            self.display_name = "Unknown"
            self.similarity = similarity
            self.is_known = False
        else:
            matching = [item for item in self.label_history if item[0] == winner_pid]
            self.profile_id = winner_pid
            self.display_name = matching[-1][1]
            self.similarity = max(item[2] for item in matching)
            self.is_known = True


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


class FastFaceTracker:
    """Predictive IoU + center-distance tracker with zero bbox smoothing lag."""

    def __init__(self, max_age_frames: int = 12, iou_threshold: float = 0.25) -> None:
        self.max_age_frames = max_age_frames
        self.iou_threshold = iou_threshold
        self._next_track_id = 1
        self._tracks: dict[int, FaceTrack] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def update(self, detections: list[DetectedFace]) -> list[tuple[FaceTrack, DetectedFace]]:
        """Associate detections with active tracks using predictive IoU + distance fallback."""
        active_ids = list(self._tracks.keys())
        unmatched_tracks = set(active_ids)
        unmatched_dets = set(range(len(detections)))
        matches: list[tuple[int, int]] = []

        if active_ids and detections:
            # Build candidate pairs scored by predicted IoU and normalized center distance
            candidates: list[tuple[float, int, int]] = []
            for tid in active_ids:
                track = self._tracks[tid]
                pred_box = track.predicted_bbox()
                pcx, pcy = track.predicted_center()
                diag = max(32.0, (track.bbox[2] ** 2 + track.bbox[3] ** 2) ** 0.5)

                for d_idx, det in enumerate(detections):
                    iou = _bbox_iou(pred_box, det.bbox)
                    dcx = det.bbox[0] + det.bbox[2] * 0.5
                    dcy = det.bbox[1] + det.bbox[3] * 0.5
                    dist = ((dcx - pcx) ** 2 + (dcy - pcy) ** 2) ** 0.5
                    norm_dist = dist / diag

                    # Allow rapid-movement recovery via normalized center proximity + scale consistency
                    area_a = max(1.0, float(track.bbox[2] * track.bbox[3]))
                    area_b = max(1.0, float(det.bbox[2] * det.bbox[3]))
                    area_ratio = area_b / area_a
                    if (iou >= self.iou_threshold or norm_dist <= 1.25) and (0.35 <= area_ratio <= 2.8):
                        score = iou * 2.2 + max(0.0, 1.3 - norm_dist)
                        candidates.append((score, tid, d_idx))

            candidates.sort(key=lambda item: item[0], reverse=True)
            for _, tid, d_idx in candidates:
                if tid in unmatched_tracks and d_idx in unmatched_dets:
                    unmatched_tracks.remove(tid)
                    unmatched_dets.remove(d_idx)
                    matches.append((tid, d_idx))

        paired: list[tuple[FaceTrack, DetectedFace]] = []

        # Update matched tracks immediately (no laggy coordinate smoothing)
        for tid, d_idx in matches:
            track = self._tracks[tid]
            det = detections[d_idx]
            old_cx = track.bbox[0] + track.bbox[2] * 0.5
            old_cy = track.bbox[1] + track.bbox[3] * 0.5
            new_cx = det.bbox[0] + det.bbox[2] * 0.5
            new_cy = det.bbox[1] + det.bbox[3] * 0.5

            track.velocity = (
                (new_cx - old_cx) * 0.7 + track.velocity[0] * 0.3,
                (new_cy - old_cy) * 0.7 + track.velocity[1] * 0.3,
            )
            track.bbox = det.bbox
            track.score = det.score
            track.age_frames += 1
            track.missed_frames = 0
            paired.append((track, det))

        # Spawn tracks for new faces
        for d_idx in sorted(unmatched_dets):
            det = detections[d_idx]
            tid = self._next_track_id
            self._next_track_id += 1
            track = FaceTrack(
                track_id=tid,
                bbox=det.bbox,
                score=det.score,
                age_frames=1,
            )
            self._tracks[tid] = track
            paired.append((track, det))

        # Age out missed tracks
        for tid in list(unmatched_tracks):
            track = self._tracks[tid]
            track.missed_frames += 1
            if track.missed_frames > self.max_age_frames:
                del self._tracks[tid]

        paired.sort(key=lambda pair: pair[0].track_id)
        return paired
