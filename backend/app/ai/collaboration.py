"""
Collaboration Analyzer
──────────────────────────────────────────────────────────────────────────────
Rule-based gaze-geometry collaboration detection for pairs of tracked students.
No new ML models — uses gaze predictions already produced by UniGaze.

Public API
----------
cfg    = CollabConfig()
pairs  = {}                                          # Dict[Tuple[int,int], PairState]
pairs, focus_pts = analyze_collaboration(students, bboxes, pairs, now, cfg)
draw_collab_overlay(frame, students, bboxes, pairs, focus_pts, now)
result = analyze_video_with_collaboration(path, models)  # full pipeline
"""
import gc
import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort

from app.ai.video_attention import (
    AttentionModels,
    CFG as _VCFG,
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    StudentState,
    _batch_gaze_inference,
    estimate_head_pose,
    extract_face_crop,
    eye_aspect_ratio,
)

logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class CollabConfig:
    mutual_gaze_threshold: float  = 0.35   # radians — angle from gaze dir to peer dir
    shared_focus_threshold: float = 80.0   # pixels  — gaze-ray convergence distance
    proximity_threshold: float    = 300.0  # pixels  — bbox-centre distance
    collab_threshold: float       = 0.45   # score to count as collaborating
    collab_confirm_seconds: float = 1.5    # seconds above threshold before confirmed
    collab_drop_seconds: float    = 2.0    # seconds below threshold before dropped


# ── Pair state ─────────────────────────────────────────────────────────────────

class PairState:
    """Tracks collaboration state for one (sid_a, sid_b) pair where sid_a < sid_b."""

    __slots__ = (
        "collab_score",
        "is_collaborating",
        "collaborating_since",
        "not_collaborating_since",
        "collab_frames",
        "total_pair_frames",
    )

    def __init__(self) -> None:
        self.collab_score: float = 0.0
        self.is_collaborating: bool = False
        self.collaborating_since: Optional[float] = None
        self.not_collaborating_since: Optional[float] = None
        self.collab_frames: int = 0
        self.total_pair_frames: int = 0

    def collab_pct(self) -> float:
        if self.total_pair_frames == 0:
            return 0.0
        return 100.0 * self.collab_frames / self.total_pair_frames


# ── Geometry helpers ────────────────────────────────────────────────────────────

def _normalize_2d(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n + 1e-9)


def _ray_intersect_2d(
    o_a: np.ndarray, d_a: np.ndarray,
    o_b: np.ndarray, d_b: np.ndarray,
) -> Tuple[Optional[np.ndarray], float]:
    """
    Intersect two 2-D rays (origin + unit direction).

    Returns (intersection_point, distance).
    - If rays converge (both parameter values > 0): distance = 0.0
    - If rays are parallel or diverge: returns (None, inf).
    """
    dx = float(o_b[0] - o_a[0])
    dy = float(o_b[1] - o_a[1])
    da_x = float(d_a[0]);  da_y = float(d_a[1])
    db_x = float(d_b[0]);  db_y = float(d_b[1])

    # Cramer's rule for: t*d_a - s*d_b = (o_b - o_a)
    det = -da_x * db_y + db_x * da_y
    if abs(det) < 1e-9:
        return None, float("inf")

    t = (-dx * db_y + db_x * dy) / det
    s = (da_x * dy - da_y * dx) / det

    if t <= 0.0 or s <= 0.0:
        return None, float("inf")

    pt = o_a + t * d_a
    return pt, 0.0


# ── Temporal helper ─────────────────────────────────────────────────────────────

def _update_pair_temporal(ps: PairState, now: float, cfg: CollabConfig) -> None:
    above = ps.collab_score >= cfg.collab_threshold
    if above:
        ps.not_collaborating_since = None
        if not ps.is_collaborating:
            if ps.collaborating_since is None:
                ps.collaborating_since = now
            elif now - ps.collaborating_since >= cfg.collab_confirm_seconds:
                ps.is_collaborating = True
                ps.collaborating_since = None
    else:
        ps.collaborating_since = None
        if ps.is_collaborating:
            if ps.not_collaborating_since is None:
                ps.not_collaborating_since = now
            elif now - ps.not_collaborating_since >= cfg.collab_drop_seconds:
                ps.is_collaborating = False
                ps.not_collaborating_since = None


# ── Core per-frame collaboration scoring ────────────────────────────────────────

def analyze_collaboration(
    students:  Dict[int, "StudentState"],
    bboxes:    Dict[int, Tuple[int, int, int, int]],
    pairs:     Dict[Tuple[int, int], PairState],
    now:       float,
    cfg:       CollabConfig,
) -> Tuple[Dict[Tuple[int, int], PairState], Dict[Tuple[int, int], Tuple[int, int]]]:
    """
    Compute per-pair collaboration scores for the current frame and update
    temporal confirmation state.

    Parameters
    ----------
    students : dict mapping int student-id → StudentState
    bboxes   : dict mapping int student-id → (x1, y1, x2, y2) in this frame
    pairs    : mutable dict mapping (sid_a, sid_b) → PairState (updated in-place)
    now      : video timestamp in seconds
    cfg      : CollabConfig

    Returns
    -------
    (pairs, shared_focus_points)
        shared_focus_points : dict (sid_a, sid_b) → (px, py) pixel coordinate
    """
    active_sids = sorted(bboxes.keys())
    shared_focus_points: Dict[Tuple[int, int], Tuple[int, int]] = {}

    for i in range(len(active_sids)):
        for j in range(i + 1, len(active_sids)):
            sid_a = active_sids[i]
            sid_b = active_sids[j]
            pair_key = (sid_a, sid_b)   # sid_a < sid_b guaranteed by sorted()

            st_a = students.get(sid_a)
            st_b = students.get(sid_b)
            if st_a is None or st_b is None:
                continue

            if pair_key not in pairs:
                pairs[pair_key] = PairState()
            ps = pairs[pair_key]
            ps.total_pair_frames += 1

            # Both need a valid gaze prediction
            if st_a.last_pred is None or st_b.last_pred is None:
                ps.collab_score = 0.0
                _update_pair_temporal(ps, now, cfg)
                continue

            x1a, y1a, x2a, y2a = bboxes[sid_a]
            x1b, y1b, x2b, y2b = bboxes[sid_b]
            cx_a = float(x1a + x2a) / 2.0
            cy_a = float(y1a + y2a) / 2.0
            cx_b = float(x1b + x2b) / 2.0
            cy_b = float(y1b + y2b) / 2.0

            yaw_a, pitch_a = st_a.last_pred
            yaw_b, pitch_b = st_b.last_pred

            # UniGaze convention: negative yaw=left, positive=right
            #                     negative pitch=up,  positive=down
            gaze_vec_a = _normalize_2d(
                np.array([math.sin(yaw_a), math.sin(pitch_a)], dtype=np.float64)
            )
            gaze_vec_b = _normalize_2d(
                np.array([math.sin(yaw_b), math.sin(pitch_b)], dtype=np.float64)
            )

            # ── 1. Mutual gaze  (weight 0.50) ──────────────────────────────
            peer_vec_a = _normalize_2d(
                np.array([cx_b - cx_a, cy_b - cy_a], dtype=np.float64)
            )
            peer_vec_b = _normalize_2d(
                np.array([cx_a - cx_b, cy_a - cy_b], dtype=np.float64)
            )
            angle_a = float(np.arccos(np.clip(np.dot(gaze_vec_a, peer_vec_a), -1.0, 1.0)))
            angle_b = float(np.arccos(np.clip(np.dot(gaze_vec_b, peer_vec_b), -1.0, 1.0)))
            mutual = (
                1.0 if (angle_a < cfg.mutual_gaze_threshold
                        and angle_b < cfg.mutual_gaze_threshold)
                else 0.0
            )

            # ── 2. Shared focus via ray intersection (weight 0.35) ──────────
            o_a = np.array([cx_a, cy_a], dtype=np.float64)
            o_b = np.array([cx_b, cy_b], dtype=np.float64)
            intersect_pt, ray_dist = _ray_intersect_2d(o_a, gaze_vec_a, o_b, gaze_vec_b)
            shared_focus = 1.0 if ray_dist < cfg.shared_focus_threshold else 0.0
            if intersect_pt is not None and shared_focus > 0.0:
                shared_focus_points[pair_key] = (
                    int(round(intersect_pt[0])),
                    int(round(intersect_pt[1])),
                )

            # ── 3. Proximity + joint attention (weight 0.15) ────────────────
            dist_ab = float(np.linalg.norm([cx_b - cx_a, cy_b - cy_a]))
            proximity_joint = (
                1.0 if (dist_ab < cfg.proximity_threshold
                        and st_a.is_attentive
                        and st_b.is_attentive)
                else 0.0
            )

            score = 0.50 * mutual + 0.35 * shared_focus + 0.15 * proximity_joint
            ps.collab_score = score
            if score >= cfg.collab_threshold:
                ps.collab_frames += 1
            _update_pair_temporal(ps, now, cfg)

    return pairs, shared_focus_points


# ── Drawing overlay ─────────────────────────────────────────────────────────────

def draw_collab_overlay(
    frame: np.ndarray,
    students: Dict[int, "StudentState"],
    bboxes: Dict[int, Tuple[int, int, int, int]],
    pairs: Dict[Tuple[int, int], PairState],
    shared_focus_points: Dict[Tuple[int, int], Tuple[int, int]],
    now: float,  # noqa: ARG001 — reserved for future time-based effects
) -> None:
    """Draw collaboration overlay on a BGR frame (in-place)."""
    _CYAN   = (255, 255, 0)    # BGR
    _GREEN  = (0,   255, 0)
    _GRAY   = (128, 128, 128)
    _YELLOW = (0,   255, 255)

    for (sid_a, sid_b), ps in pairs.items():
        if sid_a not in bboxes or sid_b not in bboxes:
            continue

        x1a, y1a, x2a, y2a = bboxes[sid_a]
        x1b, y1b, x2b, y2b = bboxes[sid_b]
        ca = ((x1a + x2a) // 2, (y1a + y2a) // 2)
        cb = ((x1b + x2b) // 2, (y1b + y2b) // 2)

        if ps.is_collaborating:
            cv2.line(frame, ca, cb, _GREEN, 2)
            for x1, y1 in [(x1a, y1a), (x1b, y1b)]:
                cv2.putText(
                    frame, "COLLAB", (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _CYAN, 1, cv2.LINE_AA,
                )
        elif ps.collab_score > 0.2:
            # Dashed gray line approximated as short segments
            steps = np.linspace(0.0, 1.0, 20)
            for k in range(0, len(steps) - 1, 2):
                p1 = (
                    int(ca[0] + steps[k]     * (cb[0] - ca[0])),
                    int(ca[1] + steps[k]     * (cb[1] - ca[1])),
                )
                p2 = (
                    int(ca[0] + steps[k + 1] * (cb[0] - ca[0])),
                    int(ca[1] + steps[k + 1] * (cb[1] - ca[1])),
                )
                cv2.line(frame, p1, p2, _GRAY, 1)

        focus_pt = shared_focus_points.get((sid_a, sid_b))
        if focus_pt is not None:
            cv2.circle(frame, focus_pt, 8, _YELLOW, -1)


# ── Full combined pipeline ──────────────────────────────────────────────────────

def analyze_video_with_collaboration(
    file_path: str,
    models: AttentionModels,
    sample_fps: int = 1,
    cfg: Optional[CollabConfig] = None,
) -> dict:
    """
    Run the standard attention pipeline AND collaboration analysis on a video.

    Reuses the same models (YOLO / UniGaze / MediaPipe) from `models`.
    Creates its own fresh DeepSORT tracker instance so as not to pollute
    any shared tracker state.

    Returns
    -------
    {
      "frames":            list[dict],          # same schema as analyze_video_file
      "student_summaries": dict[int, dict],     # same schema as analyze_video_file
      "collaboration": {
          "pairs": [...],
          "collab_timeline": [...],
          "most_collaborative_pair": [sid_a, sid_b] | null
      }
    }
    """
    if cfg is None:
        cfg = CollabConfig()

    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {file_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(video_fps / sample_fps)))

    device     = models.device
    yolo       = models.yolo
    face_mesh  = models.face_mesh
    gaze_model = models.gaze_model

    # Own tracker so we don't interfere with the shared one in model_runner
    tracker = DeepSort(
        max_age=_VCFG.deepsort_max_age,
        n_init=2,
        nms_max_overlap=0.7,
        max_cosine_distance=0.4,
        nn_budget=100,
    )

    students: Dict[int, StudentState] = {}
    student_best_crops: Dict[int, Tuple[Optional[np.ndarray], float]] = {}
    pairs: Dict[Tuple[int, int], PairState] = {}
    frame_results = []
    # collab_timeline[second] = list of avg pair collab scores for frames in that second
    collab_tl_buckets: Dict[int, list] = {}

    sampled   = 0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            now       = timestamp_ms / 1000.0
            second_bk = int(now)
            frame_h, frame_w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── YOLO person detection ─────────────────────────────────────────
            yolo_out = yolo(
                frame, conf=_VCFG.yolo_conf,
                classes=[_VCFG.yolo_person_class], verbose=False,
            )[0]
            raw_dets = []
            for box in yolo_out.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                if (bx2 - bx1) < _VCFG.min_box_w or (by2 - by1) < _VCFG.min_box_h:
                    continue
                raw_dets.append((
                    [bx1, by1, bx2 - bx1, by2 - by1],
                    float(box.conf[0]),
                    "person",
                ))

            # ── DeepSORT tracking ─────────────────────────────────────────────
            tracks = tracker.update_tracks(raw_dets, frame=frame)

            # ── Full-frame face detection ─────────────────────────────────────
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            face_result = face_mesh.detect(mp_img)
            detected_faces = []
            for flms in face_result.face_landmarks:
                fcx = float(np.mean([lm.x for lm in flms])) * frame_w
                fcy = float(np.mean([lm.y for lm in flms])) * frame_h
                detected_faces.append((fcx, fcy, flms))

            # ── Match faces → tracks, build inference queue ───────────────────
            track_data = []
            frame_bboxes: Dict[int, Tuple[int, int, int, int]] = {}

            for track in tracks:
                if not track.is_confirmed():
                    continue
                str_sid = track.track_id
                sid = int(str_sid)

                tx1, ty1, tx2, ty2 = map(int, track.to_ltrb())
                tx1, ty1 = max(0, tx1), max(0, ty1)
                tx2, ty2 = min(frame_w, tx2), min(frame_h, ty2)
                if tx2 <= tx1 or ty2 <= ty1:
                    continue
                if ((tx2 - tx1) * (ty2 - ty1)) / (frame_w * frame_h) < _VCFG.min_box_area_ratio:
                    continue

                if sid not in students:
                    students[sid] = StudentState(sid)
                st = students[sid]
                frame_bboxes[sid] = (tx1, ty1, tx2, ty2)

                matched_face = None
                for (fcx, fcy, flms) in detected_faces:
                    if tx1 <= fcx <= tx2 and ty1 <= fcy <= ty2:
                        matched_face = flms
                        break

                if matched_face is None:
                    if st.no_face_since is None:
                        st.no_face_since = now
                    elapsed = now - st.no_face_since
                    if elapsed >= _VCFG.sleep_threshold_sec:
                        track_data.append({
                            "sid": sid, "st": st,
                            "face_crop": None, "landmarks": None,
                            "rw": frame_w, "rh": frame_h, "is_sleeping": True,
                        })
                    elif elapsed >= _VCFG.face_lost_grace_period:
                        st.update(0.2, "Face occluded", now)
                    continue

                st.no_face_since = None
                face_crop = extract_face_crop(frame_rgb, matched_face)
                track_data.append({
                    "sid": sid, "st": st,
                    "face_crop": face_crop, "landmarks": matched_face,
                    "rw": frame_w, "rh": frame_h, "is_sleeping": False,
                })

            # ── Batched UniGaze inference ─────────────────────────────────────
            infer_idx, infer_crops = [], []
            for i, d in enumerate(track_data):
                if not d["is_sleeping"] and d["face_crop"] is not None:
                    infer_idx.append(i)
                    infer_crops.append(d["face_crop"])

            gaze_preds = _batch_gaze_inference(gaze_model, infer_crops, device)
            for idx, pred in zip(infer_idx, gaze_preds):
                track_data[idx]["st"].last_pred = pred

            # ── Attention confidence per student ──────────────────────────────
            student_results = []
            for d in track_data:
                sid, st = d["sid"], d["st"]
                lms, rw, rh = d["landmarks"], d["rw"], d["rh"]

                if d["is_sleeping"]:
                    st.update(0.0, "Sleeping", now)
                else:
                    ear_l    = eye_aspect_ratio(lms, LEFT_EYE_IDX,  rw, rh)
                    ear_r    = eye_aspect_ratio(lms, RIGHT_EYE_IDX, rw, rh)
                    avg_ear  = (ear_l + ear_r) / 2.0

                    if avg_ear < _VCFG.ear_threshold:
                        if st.eye_closed_since is None:
                            st.eye_closed_since = now
                        eyes_open = (now - st.eye_closed_since) < _VCFG.ear_closed_seconds
                    else:
                        st.eye_closed_since = None
                        eyes_open = True

                    head_yaw, head_pitch, _ = estimate_head_pose(lms, rw, rh)
                    gaze_yaw = gaze_pitch = 0.0
                    if st.last_pred is not None:
                        gaze_yaw, gaze_pitch = st.smooth_gaze(*st.last_pred)

                    if not eyes_open:
                        confidence, reason = 0.05, "Drowsy (eyes closed)"
                    else:
                        confidence = st.compute_confidence(
                            gaze_yaw, gaze_pitch, head_yaw, head_pitch, avg_ear
                        )
                        if (abs(head_yaw) > _VCFG.head_yaw_threshold
                                or abs(head_pitch) > _VCFG.head_pitch_threshold):
                            reason = "Head turned away"
                        elif (abs(gaze_yaw) > _VCFG.yaw_threshold
                              or abs(gaze_pitch) > _VCFG.pitch_threshold):
                            reason = "Looking away"
                            if st.last_pred is not None:
                                confidence = min(confidence, 0.20)
                        else:
                            reason = ""

                    st.update(confidence, reason, now)

                student_results.append({
                    "id":            st.id,
                    "is_attentive":  st.is_attentive,
                    "confidence":    round(st.confidence, 4),
                    "reason":        st.reason,
                    "attention_pct": round(st.attention_pct(), 1),
                })

            # Update best face crop
            for d in track_data:
                crop = d.get("face_crop")
                if crop is not None:
                    _, prev_best = student_best_crops.get(d["sid"], (None, -1.0))
                    if d["st"].confidence > prev_best:
                        student_best_crops[d["sid"]] = (crop.copy(), d["st"].confidence)

            # ── Collaboration scoring for this frame ──────────────────────────
            if len(frame_bboxes) >= 2:
                pairs, _ = analyze_collaboration(students, frame_bboxes, pairs, now, cfg)

            # Build per-second collab timeline
            pair_scores = [ps.collab_score for ps in pairs.values()] if pairs else []
            avg_collab  = float(np.mean(pair_scores)) if pair_scores else 0.0
            collab_tl_buckets.setdefault(second_bk, []).append(avg_collab)

            frame_results.append({
                "frame_number":    frame_idx,
                "timestamp_ms":    timestamp_ms,
                "student_results": student_results,
            })
            sampled += 1

            if sampled % 60 == 0:
                gc.collect()

            frame_idx += 1

    finally:
        cap.release()

    logger.info(
        "Collaboration analysis complete: %d frames sampled, "
        "%d students, %d pairs",
        sampled, len(students), len(pairs),
    )

    # ── Student summaries ─────────────────────────────────────────────────────
    student_summaries: Dict[int, dict] = {}
    for sid, st in students.items():
        best_crop, _ = student_best_crops.get(sid, (None, 0.0))
        student_summaries[sid] = {
            "track_id":           sid,
            "total_frames":       st.total_frames,
            "attentive_frames":   st.attentive_frames,
            "sleeping_frames":    st.sleeping_frames,
            "distraction_events": st.distraction_events,
            "attention_pct":      round(st.attention_pct(), 1),
            "avg_confidence":     (
                round(st.confidence_sum / st.total_frames, 4)
                if st.total_frames > 0 else 0.0
            ),
            "face_crop_rgb": best_crop,
        }

    # ── Collaboration output ──────────────────────────────────────────────────
    pairs_out = []
    most_collab_pair = None
    best_pct = -1.0
    for (sid_a, sid_b), ps in pairs.items():
        pct = ps.collab_pct()
        pairs_out.append({
            "student_a":         sid_a,
            "student_b":         sid_b,
            "collab_pct":        round(pct, 1),
            "total_pair_frames": ps.total_pair_frames,
            "is_collaborating":  ps.is_collaborating,
        })
        if pct > best_pct:
            best_pct = pct
            most_collab_pair = [sid_a, sid_b]

    max_sec = max(collab_tl_buckets.keys()) + 1 if collab_tl_buckets else 0
    collab_timeline = [
        round(float(np.mean(collab_tl_buckets[s])), 4)
        if s in collab_tl_buckets else 0.0
        for s in range(max_sec)
    ]

    return {
        "frames":            frame_results,
        "student_summaries": student_summaries,
        "collaboration": {
            "pairs":                   pairs_out,
            "collab_timeline":         collab_timeline,
            "most_collaborative_pair": most_collab_pair,
        },
    }
