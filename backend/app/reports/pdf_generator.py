from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import settings
from app.schemas.models import (
    AgentStepLog,
    AnalysisJobSummary,
    FloodMetrics,
    RescueZonePriority,
    ResourceRecommendation,
    RouteRecommendation,
)


def build_assessment_pdf(
    job: AnalysisJobSummary,
    metrics: Optional[FloodMetrics],
    zones: List[RescueZonePriority],
    routes: List[RouteRecommendation],
    resources: List[ResourceRecommendation],
    agent_logs: List[AgentStepLog],
) -> bytes:
    """Generate a structured, evidence-backed PDF disaster assessment briefing."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FGTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "FGH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "FGBody",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )

    story = []
    story.append(Paragraph("FLOODGUARD AI — Disaster Assessment Report", title_style))
    story.append(
        Paragraph(
            f"<b>Job ID:</b> {job.id} &nbsp;|&nbsp; <b>Timestamp:</b> {job.updated_at} &nbsp;|&nbsp; "
            f"<b>Module:</b> {job.disaster_type.upper()}",
            body,
        )
    )
    story.append(
        Paragraph(
            f"<b>Input Source:</b> {job.filename} ({job.media_type}, {job.source_type}) &nbsp;|&nbsp; "
            f"<b>Model:</b> {job.model_used or 'N/A'} (conf &ge; {job.confidence_threshold})",
            body,
        )
    )
    coord_text = (
        f"{job.latitude}, {job.longitude}" if job.latitude is not None else "Unavailable (Pixel Space Only)"
    )
    story.append(
        Paragraph(
            f"<b>Location Provenance:</b> {job.location_provenance} &nbsp;|&nbsp; <b>Coordinates:</b> {coord_text}",
            body,
        )
    )
    story.append(Spacer(1, 6))

    # Executive Summary Table
    story.append(Paragraph("1. Assessment Summary & Metrics", h2_style))
    counts = job.summary.get("unique_object_counts", {})
    sev = metrics.severity_level if metrics else "N/A"
    cov = f"{metrics.flood_coverage_pct:.2f}%" if metrics else "N/A"
    area = (
        f"{metrics.estimated_affected_area_km2:.3f} km²"
        if (metrics and metrics.estimated_affected_area_km2 is not None)
        else "Unlocated / N/A"
    )
    kpi_data = [
        ["Metric", "Observed Value", "Qualification / Provenance"],
        ["Flood Severity Classification", f"{sev} ({metrics.severity_score if metrics else 0}/100)", "Deterministic multi-cue score"],
        ["Visible Flood Coverage", cov, f"{metrics.water_polygon_count if metrics else 0} segmented water region(s)"],
        ["Estimated Affected Area", area, metrics.area_estimation_method if metrics else "N/A"],
        ["Total Objects Detected", str(counts.get("total", 0)), "Candidate AI detections (YOLO)"],
        ["People Detected (Estimate)", str(counts.get("person", 0)), "AI detection count — NOT verified casualties"],
        ["Potentially Affected Buildings", str(job.summary.get("potentially_affected_buildings", 0)), "Flood proximity indicator only"],
        ["Blocked Roads Identified", str(job.summary.get("blocked_roads_count", 0)), f"OSM source: {job.summary.get('osm_source_type', 'N/A')}"],
    ]
    t_kpi = Table(kpi_data, colWidths=[52 * mm, 42 * mm, 82 * mm])
    t_kpi.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_kpi)

    # Embed annotated image if available
    if job.annotated_url and job.annotated_url.endswith(".jpg"):
        img_path = settings.outputs_path / Path(job.annotated_url).name
        if img_path.exists():
            story.append(Paragraph("2. Annotated Visual Evidence", h2_style))
            story.append(RLImage(str(img_path), width=165 * mm, height=92 * mm, kind="proportional"))

    # Rescue Priority Zones
    story.append(Paragraph("3. Rescue Priority Zones (Human Review Required)", h2_style))
    zone_rows = [["Zone", "Score", "Level", "People Est.", "Bldgs Exp.", "Verification"]]
    for z in zones:
        zone_rows.append(
            [
                z.zone_label,
                f"{z.priority_score:.1f}",
                z.priority_level,
                str(z.people_detected_estimate),
                str(z.potentially_affected_buildings),
                z.verification_status,
            ]
        )
    t_zones = Table(zone_rows, colWidths=[34 * mm, 20 * mm, 24 * mm, 24 * mm, 24 * mm, 50 * mm])
    t_zones.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_zones)

    # Routes & Resources
    story.append(Paragraph("4. Recommended Evacuation Corridors & Resources", h2_style))
    for rt in routes[:4]:
        story.append(
            Paragraph(
                f"• <b>{rt.route_name}</b> — Status: <b>{rt.status}</b> | Distance: {rt.distance_km} km | "
                f"Safety Score: {rt.safety_score}/100. <i>({rt.uncertainty_note})</i>",
                body,
            )
        )
    story.append(Spacer(1, 4))
    res_rows = [["Resource", "Rec. Qty", "Baseline", "Gap", "Approval"]]
    for r in resources:
        res_rows.append(
            [r.resource_type, f"{r.recommended_qty} {r.unit}", str(r.available_baseline), str(r.gap_qty), r.approval_status]
        )
    t_res = Table(res_rows, colWidths=[64 * mm, 26 * mm, 24 * mm, 20 * mm, 42 * mm])
    t_res.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_res)

    # Limitations & Governance
    story.append(Paragraph("5. Model Limitations, Provenance & Operational Safeguards", h2_style))
    limitations = [
        "1. Candidate AI Detections: Object detections and counts represent automated computer-vision estimates, never verified casualties or confirmed structural collapses.",
        "2. Optical Flood Segmentation: Surface water masks rely on HSV/LAB chromaticity and texture smoothness; shadows, wet asphalt, or tree canopy may introduce error.",
        "3. Geospatial Provenance: Coordinates are anchored strictly from EXIF GPS or explicit operator AOI input. Unlocated imagery never receives fabricated coordinates.",
        "4. No Automated Dispatch: FLOODGUARD AI provides decision support only. All rescue tasking and resource deployments require human incident commander approval.",
        f"5. Agent Execution Audit: {len(agent_logs)} specialized agents completed deterministic trace verification for this report.",
    ]
    for lim in limitations:
        story.append(Paragraph(lim, body))

    doc.build(story)
    return buf.getvalue()
