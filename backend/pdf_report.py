import io
import os
import json
import qrcode
from PIL import Image as PILImage
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    KeepTogether,
    HRFlowable,
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and print 'Page X of Y'.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header rule & title (pages after page 1)
        if self._pageNumber > 1:
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, letter[1] - 30, letter[0] - 36, letter[1] - 30)
            self.drawString(36, letter[1] - 25, "CataractAI — Automated Clinical Screening Report")
            self.drawRightString(letter[0] - 36, letter[1] - 25, f"Page {self._pageNumber} of {page_count}")

        # Footer
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 36, letter[0] - 36, 36)
        
        footer_text = "CONFIDENTIAL MEDICAL SCREENING • NOT A CLINICAL DIAGNOSIS • CONSULT AN OPHTHALMOLOGIST"
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawString(36, 25, footer_text)
        self.drawRightString(letter[0] - 36, 25, page_str)
        self.restoreState()


def generate_qr_image(data_text):
    """Generate in-memory QR code flowable image."""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=4,
        border=1,
    )
    qr.add_data(data_text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0F172A", back_color="white")
    
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=0.9 * inch, height=0.9 * inch)


def get_image_flowable(file_path, width=1.8 * inch, height=1.8 * inch):
    """Safely returns an RLImage or placeholder table if image missing."""
    if file_path and os.path.exists(file_path):
        try:
            return RLImage(file_path, width=width, height=height)
        except Exception:
            pass
    # Placeholder
    t = Table([["[Image\nNot Available]"]], colWidths=[width], rowHeights=[height])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#94A3B8")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
    ]))
    return t


def build_screening_pdf(scan_data, static_folder, output_stream):
    """
    Builds a professional clinical PDF report from scan_data dictionary.
    """
    doc = SimpleDocTemplate(
        output_stream,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=26,
        bottomMargin=32
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Typography
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A")
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569")
    )
    section_h2 = ParagraphStyle(
        "SectionH2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=8,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#334155")
    )
    body_bold = ParagraphStyle(
        "BodyDarkBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1E293B")
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#64748B")
    )
    
    story = []
    
    # Header: Brand & QR Code
    scan_id = scan_data.get("scan_id", "SCAN-UNKNOWN")
    qr_data = f"CataractAI-Scan:{scan_id}|Verdict:{scan_data.get('verdict')}|Conf:{scan_data.get('confidence')}"
    qr_flowable = generate_qr_image(qr_data)
    
    header_left = [
        Paragraph("<b>CataractAI</b> Screening Laboratory", title_style),
        Paragraph("Deep-Learning Slit-Lamp & Ocular Screening System • EfficientNetB0 Engine", subtitle_style),
        Spacer(1, 4),
        Paragraph(f"<b>Scan Reference:</b> <font color='#0284C7'>{scan_id}</font>", body_style),
        Paragraph(f"<b>Evaluation Timestamp:</b> {scan_data.get('timestamp', 'N/A')}", body_style)
    ]
    
    header_table = Table([[header_left, qr_flowable]], colWidths=[5.4 * inch, 1.8 * inch])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284C7"), spaceBefore=2, spaceAfter=8))
    
    # Diagnostic Verdict Banner
    verdict = scan_data.get("verdict", "inconclusive").lower()
    p_cataract = float(scan_data.get("cataract_probability", scan_data.get("confidence", 0.5)))
    confidence = float(scan_data.get("confidence", 0.5))
    unc_score = scan_data.get("uncertainty_score", 0.02)
    unc_level = scan_data.get("uncertainty_level", "Low")
    
    if verdict == "cataract":
        bg_col = colors.HexColor("#FEF2F2")
        border_col = colors.HexColor("#DC2626")
        banner_title = "SCREENING RESULT: CATARACT DETECTED (POSITIVE)"
        banner_sub = f"Calibrated Cataract Risk: <b>{p_cataract*100:.1f}%</b> • Confidence: <b>{confidence*100:.1f}%</b> • Uncertainty: <b>{unc_level} ({unc_score:.3f})</b>"
    elif verdict == "normal":
        bg_col = colors.HexColor("#F0FDF4")
        border_col = colors.HexColor("#16A34A")
        banner_title = "SCREENING RESULT: NORMAL OCULAR FINDING (NEGATIVE)"
        banner_sub = f"Normal Probability: <b>{(1.0 - p_cataract)*100:.1f}%</b> • Confidence: <b>{confidence*100:.1f}%</b> • Uncertainty: <b>{unc_level} ({unc_score:.3f})</b>"
    else:
        bg_col = colors.HexColor("#FEFCE8")
        border_col = colors.HexColor("#CA8A04")
        banner_title = "SCREENING RESULT: INCONCLUSIVE / RETAKE SUGGESTED"
        banner_sub = f"Borderline Prediction: <b>{confidence*100:.1f}%</b> • Attention/Clarity Outside Standard Acceptance Gate"
        
    banner_p = [
        Paragraph(f"<font size=12 color='{border_col.hexval()}'><b>{banner_title}</b></font>", body_bold),
        Spacer(1, 2),
        Paragraph(banner_sub, body_style)
    ]
    banner_tbl = Table([[banner_p]], colWidths=[7.2 * inch])
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg_col),
        ("BOX", (0, 0), (-1, -1), 1.5, border_col),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 8))
    
    # Visual Evidence Triad (Original, Crop, Grad-CAM)
    story.append(Paragraph("Visual Screening Evidence & Explainability Heatmap", section_h2))
    
    orig_path = os.path.join(static_folder, f"original_{scan_id}.jpg")
    crop_path = os.path.join(static_folder, f"scan_{scan_id}.jpg")
    cam_path = os.path.join(static_folder, f"gradcam_{scan_id}.jpg")
    
    img_orig = get_image_flowable(orig_path, width=2.25 * inch, height=1.45 * inch)
    img_crop = get_image_flowable(crop_path, width=2.25 * inch, height=1.45 * inch)
    img_cam = get_image_flowable(cam_path, width=2.25 * inch, height=1.45 * inch)
    
    img_captions = [
        [
            Paragraph("<b>1. Original Capture</b><br/><font size=7 color='#64748B'>Raw field of view</font>", body_style),
            Paragraph(f"<b>2. Ocular Crop</b><br/><font size=7 color='#64748B'>{scan_data.get('detection_method', 'centered')}</font>", body_style),
            Paragraph(f"<b>3. Grad-CAM Layer</b><br/><font size=7 color='#64748B'>Focus: {scan_data.get('lens_focus_pct', 0)}%</font>", body_style),
        ]
    ]
    
    triad_table = Table([[img_orig, img_crop, img_cam]], colWidths=[2.4 * inch, 2.4 * inch, 2.4 * inch])
    triad_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(triad_table)
    
    cap_table = Table(img_captions, colWidths=[2.4 * inch, 2.4 * inch, 2.4 * inch])
    cap_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(cap_table)
    story.append(Spacer(1, 6))
    
    # Clinical Metrics & Patient Metadata Table
    story.append(Paragraph("Biometric Quality & Model Calibration Parameters", section_h2))
    
    symptom_score = scan_data.get("symptom_score", 0)
    symptom_desc = f"{symptom_score}/6 positive indicators" if symptom_score is not None else "Not assessed"
    
    meta_rows = [
        [
            Paragraph("<b>Patient Identifier:</b>", body_style),
            Paragraph(str(scan_data.get("patient_id", "Anonymous Screening")), body_style),
            Paragraph("<b>Ocular Clarity (Laplacian):</b>", body_style),
            Paragraph(f"{scan_data.get('blur_score', 0):.1f} ({scan_data.get('quality_status', 'OK')})", body_style),
        ],
        [
            Paragraph("<b>Threshold Applied:</b>", body_style),
            Paragraph(f"{scan_data.get('calibration_threshold', 0.446):.4f} (Validation J-opt)", body_style),
            Paragraph("<b>Uncertainty Assessment:</b>", body_style),
            Paragraph(f"{unc_level} (std: {scan_data.get('tta_std', 0.01):.4f})", body_style),
        ],
        [
            Paragraph("<b>Symptom Checklist:</b>", body_style),
            Paragraph(symptom_desc, body_style),
            Paragraph("<b>Heatmap Lens Concordance:</b>", body_style),
            Paragraph(f"{scan_data.get('lens_focus_pct', 0)}% mass on lens disc", body_style),
        ],
    ]
    
    meta_tbl = Table(meta_rows, colWidths=[1.8 * inch, 1.8 * inch, 1.8 * inch, 1.8 * inch])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 8))
    
    # Clinical Observations & Next Steps
    obs_text = scan_data.get("observation", "Automated image feature screening completed.")
    sug_text = scan_data.get("suggestion", "Consult an ophthalmologist for comprehensive examination.")
    
    notes_rows = [
        [Paragraph("<b>Observation:</b>", body_bold), Paragraph(obs_text, body_style)],
        [Paragraph("<b>Clinical Suggestion:</b>", body_bold), Paragraph(sug_text, body_style)],
    ]
    notes_tbl = Table(notes_rows, colWidths=[1.5 * inch, 5.7 * inch])
    notes_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(notes_tbl)
    story.append(Spacer(1, 8))
    
    # Referral Facilities (Up to 3 nearby eye clinics / hospitals)
    hospitals = scan_data.get("hospitals", [])
    if not hospitals:
        # Standard verified ophthalmic referral centers
        hospitals = [
            {"name": "Aravind Eye Hospital", "address": "1 Anna Nagar, Madurai, Tamil Nadu", "distance_km": "Referral Center", "phone": "+91 452 435 6100"},
            {"name": "Sankara Nethralaya", "address": "College Road, Nungambakkam, Chennai", "distance_km": "Tertiary Eye Hospital", "phone": "+91 44 4227 1500"},
            {"name": "Local District Ophthalmology Clinic", "address": "Consult nearest government or private eye department", "distance_km": "Community Referral", "phone": "108 / Emergency"}
        ]
        
    story.append(Paragraph("Recommended Clinical Referral Centers", section_h2))
    hosp_rows = [
        [
            Paragraph("<b>Facility Name</b>", body_bold),
            Paragraph("<b>Address / Location</b>", body_bold),
            Paragraph("<b>Distance / Phone</b>", body_bold)
        ]
    ]
    for h in hospitals[:3]:
        dist_str = f"{h.get('distance_km')} km" if isinstance(h.get('distance_km'), (int, float)) else str(h.get('distance_km', ''))
        phone_str = f" • {h.get('phone')}" if h.get("phone") else ""
        hosp_rows.append([
            Paragraph(f"<b>{h.get('name', 'Eye Care Center')}</b>", body_style),
            Paragraph(h.get("address", "Nearby Eye Facility"), body_style),
            Paragraph(f"{dist_str}{phone_str}", body_style)
        ])
        
    hosp_tbl = Table(hosp_rows, colWidths=[2.4 * inch, 3.2 * inch, 1.6 * inch])
    hosp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(hosp_tbl)
    story.append(Spacer(1, 10))
    
    # Prominent Screening Disclaimer
    disclaimer_text = (
        "<b>STATUTORY CLINICAL DISCLAIMER:</b> This document was produced automatically by CataractAI "
        "using computer vision and deep convolutional neural networks (EfficientNetB0). It is designed solely "
        "for preliminary screening, triage prioritization, and community awareness. <b>It does NOT constitute an "
        "official medical diagnosis, treatment plan, or surgical indication.</b> Visual artifacts, lighting "
        "variations, or unmodeled corneal pathologies can impact prediction confidence. Any individual experiencing "
        "blurry vision, glare, halos, or suspected ocular deterioration should undergo a formal biomicroscopic "
        "slit-lamp and dilated fundus examination by a licensed ophthalmologist or optometrist."
    )
    disc_tbl = Table([[Paragraph(disclaimer_text, disclaimer_style)]], colWidths=[7.2 * inch])
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(disc_tbl)
    
    doc.build(story, canvasmaker=NumberedCanvas)
    return True
