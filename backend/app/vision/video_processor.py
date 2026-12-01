from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.config import logger, settings
from app.schemas.models import DetectionRecord
from app.vision.before_after import BeforeAfterResult, compare_before_after
from app.vision.detector import VisionDetector, detector_singleton, draw_annotated_frame
from app.vision.exif_geo import extract_exif_metadata
from app.vision.flood_segmenter import FloodSegmenter, polygons_px_to_geojson


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}


@dataclass
class VisionPipelineOutput:
    media_type: str
    model_used: str
    image_width: int
    image_height: int
    detections: List[DetectionRecord]
    unique_object_counts: Dict[str, int]
    flood_coverage_pct: float
    water_polygon_count: int
    segmentation_confidence: float
    road_overlap_pct: float
    building_proximity_count: int
    before_after_delta_pct: Optional[float]
    before_after_new_inundation_pct: Optional[float]
    before_after_receded_pct: Optional[float]
    before_after_ssim: Optional[float]
    frame_trend: List[Dict[str, Any]]
    flood_geojson: Dict[str, Any]
    exif_metadata: Dict[str, Any]
    annotated_filename: str
    before_after_filename: Optional[str]


def _compute_road_and_building_exposure(
    detections: List[DetectionRecord],
    flood_mask: np.ndarray,
) -> Tuple[float, int]:
    """Measure overlap of detected roads/bridges with floodwater and proximity of buildings."""
    road_boxes = [d for d in detections if d.category in ("road", "bridge")]
    building_boxes = [d for d in detections if d.category == "building"]

    road_overlap_pct = 0.0
    if road_boxes and np.any(flood_mask > 0):
        overlaps: List[float] = []
        for rb in road_boxes:
            x1, y1, x2, y2 = [int(v) for v in rb.bbox]
            roi = flood_mask[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            if roi.size > 0:
                overlaps.append((np.count_nonzero(roi) / float(roi.size)) * 100.0)
        if overlaps:
            road_overlap_pct = round(sum(overlaps) / len(overlaps), 2)

    building_prox = sum(1 for b in building_boxes if b.near_floodwater)
    return road_overlap_pct, building_prox


def _summarize_unique_counts(detections: List[DetectionRecord], is_video: bool) -> Dict[str, int]:
    """Count unique tracked IDs in video (preventing double counts across frames) or raw boxes in images."""
    counts = {
        "person": 0,
        "vehicle": 0,
        "building": 0,
        "road": 0,
        "bridge": 0,
        "debris": 0,
        "total": 0,
    }
    if not is_video:
        for d in detections:
            if d.category in counts:
                counts[d.category] += 1
        counts["total"] = len(detections)
        return counts

    # For video: deduplicate by (category, track_id) when track_id is present;
    # for untracked detections, take peak per-frame count per category.
    seen_tracks: Dict[str, set[int]] = {k: set() for k in counts if k != "total"}
    per_frame_untracked: Dict[int, Dict[str, int]] = {}

    for d in detections:
        cat = d.category if d.category in seen_tracks else "debris"
        if d.track_id is not None:
            seen_tracks[cat].add(d.track_id)
        else:
            fmap = per_frame_untracked.setdefault(d.frame_index, {})
            fmap[cat] = fmap.get(cat, 0) + 1

    for cat in list(seen_tracks.keys()):
        tracked_n = len(seen_tracks[cat])
        peak_untracked = max((fmap.get(cat, 0) for fmap in per_frame_untracked.values()), default=0)
        counts[cat] = max(tracked_n, peak_untracked)
    counts["total"] = sum(v for k, v in counts.items() if k != "total")
    return counts


def _write_browser_mp4(frames_bgr: List[np.ndarray], out_path: Path, fps: float) -> None:
    """Write H.264 MP4 via imageio-ffmpeg so HTML5 <video> plays smoothly in all browsers."""
    if not frames_bgr:
        raise ValueError("No frames provided for video export")
    h, w = frames_bgr[0].shape[:2]
    # H.264 requires even dimensions
    even_w = w if w % 2 == 0 else w - 1
    even_h = h if h % 2 == 0 else h - 1

    writer = imageio_ffmpeg.write_frames(
        str(out_path),
        size=(even_w, even_h),
        fps=max(1.0, fps),
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for fr in frames_bgr:
            cropped = fr[:even_h, :even_w]
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            writer.send(rgb)
    finally:
        writer.close()


def process_media_file(
    job_id: str,
    file_path: Path,
    *,
    before_path: Optional[Path] = None,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    aoi_radius_m: float = 1200.0,
    location_provenance_override: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    detector: Optional[VisionDetector] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> VisionPipelineOutput:
    """Run full vision + flood segmentation + optional before/after pipeline on image or video."""
    det_engine = detector or detector_singleton
    segmenter = FloodSegmenter()
    suffix = file_path.suffix.lower()

    if suffix not in IMAGE_EXTENSIONS and suffix not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: JPG, PNG, MP4, MOV.")

    exif_meta = extract_exif_metadata(file_path)
    lat = exif_meta["latitude"] if exif_meta["has_gps"] else user_lat
    lon = exif_meta["longitude"] if exif_meta["has_gps"] else user_lon
    provenance = location_provenance_override or (
        "exif_gps" if exif_meta["has_gps"] else ("user_aoi" if (lat is not None and lon is not None) else "unlocated_pixel_space")
    )

    if suffix in IMAGE_EXTENSIONS:
        if progress_cb:
            progress_cb(20, "Running floodwater segmentation")
        img_bgr = cv2.imread(str(file_path))
        if img_bgr is None:
            raise ValueError("Unable to decode uploaded image file.")
        h, w = img_bgr.shape[:2]

        seg_res = segmenter.segment(img_bgr)

        if progress_cb:
            progress_cb(35, "Running YOLO object detection")
        detections, model_used = det_engine.detect_frame(
            img_bgr,
            job_id,
            frame_index=0,
            timestamp_sec=0.0,
            flood_mask=seg_res.mask,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            track=False,
        )

        annotated_bgr = draw_annotated_frame(
            seg_res.overlay_bgr,
            detections,
            seg_res.flood_coverage_pct,
            f"IMG {w}x{h}",
        )
        annotated_filename = f"{job_id}_annotated.jpg"
        cv2.imwrite(str(settings.outputs_path / annotated_filename), annotated_bgr)

        before_after_filename: Optional[str] = None
        ba_delta: Optional[float] = None
        ba_new: Optional[float] = None
        ba_receded: Optional[float] = None
        ba_ssim: Optional[float] = None
        if before_path is not None and before_path.exists():
            before_bgr = cv2.imread(str(before_path))
            if before_bgr is not None:
                ba_res: BeforeAfterResult = compare_before_after(before_bgr, img_bgr, segmenter)
                before_after_filename = f"{job_id}_before_after.jpg"
                cv2.imwrite(str(settings.outputs_path / before_after_filename), ba_res.comparison_bgr)
                ba_delta = ba_res.flood_delta_pct
                ba_new = ba_res.new_inundation_pct
                ba_receded = ba_res.receded_pct
                ba_ssim = ba_res.ssim_score

        road_overlap_pct, building_prox = _compute_road_and_building_exposure(detections, seg_res.mask)
        unique_counts = _summarize_unique_counts(detections, is_video=False)
        geojson = polygons_px_to_geojson(
            seg_res.polygons_px,
            w,
            h,
            lat,
            lon,
            aoi_radius_m,
            provenance,
        )

        return VisionPipelineOutput(
            media_type="image",
            model_used=model_used,
            image_width=w,
            image_height=h,
            detections=detections,
            unique_object_counts=unique_counts,
            flood_coverage_pct=seg_res.flood_coverage_pct,
            water_polygon_count=seg_res.water_polygon_count,
            segmentation_confidence=seg_res.segmentation_confidence,
            road_overlap_pct=road_overlap_pct,
            building_proximity_count=building_prox,
            before_after_delta_pct=ba_delta,
            before_after_new_inundation_pct=ba_new,
            before_after_receded_pct=ba_receded,
            before_after_ssim=ba_ssim,
            frame_trend=[
                {
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "flood_coverage_pct": seg_res.flood_coverage_pct,
                    "detections_count": len(detections),
                }
            ],
            flood_geojson=geojson,
            exif_metadata=exif_meta,
            annotated_filename=annotated_filename,
            before_after_filename=before_after_filename,
        )

    # Video pipeline (MP4 / MOV)
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError("Unable to decode uploaded video file.")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if native_fps <= 0 or native_fps > 120:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_interval = max(1, int(round(native_fps / settings.video_sample_fps)))

        all_detections: List[DetectionRecord] = []
        annotated_frames: List[np.ndarray] = []
        frame_trend: List[Dict[str, Any]] = []
        model_used = ""
        peak_seg = None
        peak_coverage = -1.0
        peak_detections: List[DetectionRecord] = []
        frame_w, frame_h = 0, 0

        idx = 0
        sampled = 0
        while sampled < settings.max_video_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % sample_interval != 0:
                idx += 1
                continue

            frame_h, frame_w = frame.shape[:2]
            t_sec = round(idx / native_fps, 2)
            seg_res = segmenter.segment(frame)
            frame_dets, model_used = det_engine.detect_frame(
                frame,
                job_id,
                frame_index=sampled,
                timestamp_sec=t_sec,
                flood_mask=seg_res.mask,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                track=True,
            )

            all_detections.extend(frame_dets)
            frame_trend.append(
                {
                    "frame_index": sampled,
                    "timestamp_sec": t_sec,
                    "flood_coverage_pct": seg_res.flood_coverage_pct,
                    "detections_count": len(frame_dets),
                }
            )
            if seg_res.flood_coverage_pct > peak_coverage:
                peak_coverage = seg_res.flood_coverage_pct
                peak_seg = seg_res
                peak_detections = frame_dets

            annotated = draw_annotated_frame(
                seg_res.overlay_bgr,
                frame_dets,
                seg_res.flood_coverage_pct,
                f"FRAME {sampled + 1} ({t_sec:.1f}s)",
            )
            annotated_frames.append(annotated)
            sampled += 1
            idx += 1

            if progress_cb and total_frames > 0:
                pct = 15 + int(min(30, (idx / max(1, total_frames)) * 30))
                progress_cb(pct, f"Analyzing video frame {sampled}")
    finally:
        cap.release()

    if not annotated_frames or peak_seg is None:
        raise ValueError("Video contained no readable frames.")

    annotated_filename = f"{job_id}_annotated.mp4"
    out_video_path = settings.outputs_path / annotated_filename
    try:
        _write_browser_mp4(annotated_frames, out_video_path, fps=min(4.0, max(2.0, settings.video_sample_fps * 2.0)))
    except Exception as exc:
        logger.warning("H.264 ffmpeg write failed (%s), falling back to OpenCV mp4v", exc)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_video_path), fourcc, 2.0, (frame_w, frame_h))
        for fr in annotated_frames:
            vw.write(fr)
        vw.release()

    avg_coverage = round(
        sum(f["flood_coverage_pct"] for f in frame_trend) / max(1, len(frame_trend)), 2
    )
    road_overlap_pct, building_prox = _compute_road_and_building_exposure(peak_detections, peak_seg.mask)
    unique_counts = _summarize_unique_counts(all_detections, is_video=True)
    geojson = polygons_px_to_geojson(
        peak_seg.polygons_px,
        frame_w,
        frame_h,
        lat,
        lon,
        aoi_radius_m,
        provenance,
    )

    return VisionPipelineOutput(
        media_type="video",
        model_used=model_used,
        image_width=frame_w,
        image_height=frame_h,
        detections=all_detections,
        unique_object_counts=unique_counts,
        flood_coverage_pct=avg_coverage,
        water_polygon_count=peak_seg.water_polygon_count,
        segmentation_confidence=peak_seg.segmentation_confidence,
        road_overlap_pct=road_overlap_pct,
        building_proximity_count=building_prox,
        before_after_delta_pct=None,
        before_after_new_inundation_pct=None,
        before_after_receded_pct=None,
        before_after_ssim=None,
        frame_trend=frame_trend,
        flood_geojson=geojson,
        exif_metadata=exif_meta,
        annotated_filename=annotated_filename,
        before_after_filename=None,
    )
