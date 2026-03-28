"""
Generates the sample domain PDF:
  furnace_vibration_maintenance_guide.pdf

Contains text, tables, and matplotlib charts (images) —
satisfying the assignment's three-modality requirement.
"""

import io
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY


def chart_to_image(fig, width_cm=14, height_cm=8):
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_cm * cm, height=height_cm * cm)


def make_fft_chart():
    np.random.seed(42)
    freq = np.linspace(0, 500, 2000)
    amp = np.random.uniform(0.01, 0.05, len(freq))
    for h in [1, 2, 3, 4]:
        idx = np.argmin(np.abs(freq - 25 * h))
        amp[idx - 3 : idx + 4] += 0.5 / h
    bpfo_idx = np.argmin(np.abs(freq - 87))
    amp[bpfo_idx - 2 : bpfo_idx + 3] += 1.8
    for sb in [-25, 25]:
        si = np.argmin(np.abs(freq - (87 + sb)))
        amp[si - 2 : si + 3] += 0.6
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(freq, amp, color="#1f77b4", linewidth=0.8)
    ax.axvline(87, color="red", linestyle="--", linewidth=1.2, label="BPFO = 87 Hz (Outer Race Defect)")
    ax.axvline(25, color="green", linestyle=":", linewidth=1.0, label="1× Running Speed = 25 Hz")
    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel("Amplitude (mm/s)", fontsize=11)
    ax.set_title("FFT Spectrum — Quench Fan Motor (Bearing Position DE)\nDate: 2024-10-12  |  Speed: 1500 RPM  |  RMS = 9.4 mm/s", fontsize=11)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 2.5)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.annotate(
        "BPFO\nAmplitude: 1.89 mm/s\n(ISO Zone D — DANGER)",
        xy=(87, 1.9), xytext=(130, 2.1),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=8.5, color="red",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="red"),
    )
    fig.tight_layout()
    return fig


def make_trend_chart():
    np.random.seed(42)
    dates = np.arange(0, 90)
    baseline = 2.5
    trend = baseline + 0.04 * dates + 0.8 * np.exp((dates - 75) / 10)
    noise = np.random.normal(0, 0.15, len(dates))
    rms = trend + noise
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dates, rms, "b-o", markersize=3, linewidth=1.2, label="RMS Velocity (mm/s)")
    ax.axhline(4.5, color="orange", linestyle="--", linewidth=1.5, label="ISO Zone B/C Boundary (4.5 mm/s) — ALERT")
    ax.axhline(7.1, color="red", linestyle="--", linewidth=1.5, label="ISO Zone C/D Boundary (7.1 mm/s) — ALARM")
    ax.fill_between(dates, 0, 4.5, alpha=0.07, color="green")
    ax.fill_between(dates, 4.5, 7.1, alpha=0.07, color="orange")
    ax.fill_between(dates, 7.1, 12, alpha=0.07, color="red")
    ax.set_xlabel("Days from Baseline Measurement", fontsize=11)
    ax.set_ylabel("Vibration RMS Velocity (mm/s)", fontsize=11)
    ax.set_title("Circulation Fan Motor — Vibration Trend (90-Day History)\nEquipment: CF-02  |  Location: Furnace Zone 2 NDE Bearing", fontsize=11)
    ax.set_ylim(0, 12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_temp_profile():
    np.random.seed(42)
    time_h = np.linspace(0, 8, 500)
    temp = np.zeros_like(time_h)
    for i, t in enumerate(time_h):
        if t < 1.5:
            temp[i] = 25 + (950 - 25) * (t / 1.5)
        elif t < 5.0:
            temp[i] = 950 + np.random.normal(0, 2)
        elif t < 6.0:
            temp[i] = 950 - 20 * (t - 5.0)
        else:
            temp[i] = 830 + np.random.normal(0, 1.5)
    carbon = np.zeros_like(time_h)
    for i, t in enumerate(time_h):
        if t < 1.5:
            carbon[i] = 0.2
        elif t < 5.0:
            carbon[i] = 0.2 + 0.6 * min(1, (t - 1.5) / 1.0)
        else:
            carbon[i] = 0.8
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax2 = ax1.twinx()
    ax1.plot(time_h, temp, "r-", linewidth=2, label="Furnace Temperature (°C)")
    ax2.plot(time_h, carbon, "b--", linewidth=1.5, label="Carbon Potential (%C)")
    ax1.axhline(950, color="darkred", linestyle=":", alpha=0.5)
    ax1.set_xlabel("Time (hours)", fontsize=11)
    ax1.set_ylabel("Temperature (°C)", color="red", fontsize=11)
    ax2.set_ylabel("Carbon Potential (%C)", color="blue", fontsize=11)
    ax1.set_title("Carburizing Cycle Profile — Gear Batch GR-2024-1045\nFurnace: SQF-03  |  Load: 48 Gears (Module 4, 18CrNiMo7-6)", fontsize=11)
    ax1.set_ylim(0, 1100)
    ax2.set_ylim(0, 1.2)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="lower right")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def build_pdf(out_path: str):
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title", parent=styles["Title"], fontSize=16, spaceAfter=10, textColor=colors.HexColor("#1a3a5c")
    )
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13, textColor=colors.HexColor("#1a3a5c"), spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#2e5e8e"), spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
    caption = ParagraphStyle("Caption", parent=styles["Normal"], fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=12)

    doc = BaseDocTemplate(out_path, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm,
                           leftMargin=2.2 * cm, rightMargin=2.2 * cm)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame)])

    story = []

    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("Vibration-Based Predictive Maintenance Guide", title_style))
    story.append(Paragraph("Heat Treatment Carburizing Furnace Plant", styles["Heading2"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "Document No.: HT-PdM-VIB-001 &nbsp;|&nbsp; Revision: 03 &nbsp;|&nbsp; Date: November 2024<br/>"
        "Prepared by: Maintenance Engineering Department",
        body,
    ))
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("1. Introduction and Scope", h1))
    story.append(Paragraph(
        "This document establishes the vibration monitoring and predictive maintenance (PdM) "
        "procedures for all rotating equipment installed in the Heat Treatment Carburizing "
        "Furnace Plant. The plant operates sealed-quench batch furnaces (SQF-01 through SQF-04) "
        "and continuous mesh-belt furnaces (CMB-01, CMB-02) for carburizing of automotive "
        "transmission components including gears (module 2-8), shafts, crown wheels, and pinions "
        "for gearbox and rear axle assemblies.",
        body,
    ))
    story.append(Paragraph(
        "The furnaces operate continuously at process temperatures of 920-950 degrees C in an "
        "endothermic atmosphere (carbon potential 0.7-0.9 %C). Rotating equipment includes "
        "atmosphere circulation fans, quench oil pumps, conveyor drive motors, and blower "
        "motors for the gas generator. Any unplanned failure of these components during an "
        "active carburizing cycle results in rejection of the entire batch, wasted energy, "
        "and production downtime typically exceeding 4-8 hours.",
        body,
    ))

    story.append(Paragraph("2. Critical Equipment Register and Monitoring Parameters", h1))
    story.append(Paragraph(
        "Table 1 lists all critical rotating equipment subject to this PdM program, "
        "their nominal operating parameters, bearing configurations, and assigned monitoring priority level.",
        body,
    ))

    table1_data = [
        ["Equipment Tag", "Description", "Power (kW)", "Speed (RPM)", "Bearing (DE)", "Priority"],
        ["CF-01/02/03", "Atmosphere Circulation Fan", "5.5", "1500", "6208-2RS", "P1 - Critical"],
        ["QP-01/02", "Quench Oil Pump Motor", "11", "2900", "6309-2Z", "P1 - Critical"],
        ["CD-01/02", "Conveyor Drive Motor", "3.0", "960", "6206-2RS", "P2 - High"],
        ["BM-01", "Endogas Blower Motor", "2.2", "2900", "6205-2RS", "P2 - High"],
        ["EF-01/02", "Exhaust/Vent Fan", "1.5", "1450", "6204-2RS", "P3 - Medium"],
        ["OP-01", "Oil Cooler Pump", "4.0", "1450", "6207-2RS", "P2 - High"],
    ]
    t1 = Table(table1_data, colWidths=[2.6*cm, 4.2*cm, 2.0*cm, 2.2*cm, 2.4*cm, 3.0*cm])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#aaaaaa")),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)
    story.append(Paragraph("Table 1: Critical Equipment Register", caption))

    story.append(Paragraph("3. Vibration Severity Criteria (ISO 20816-3)", h1))
    story.append(Paragraph(
        "ISO 20816-3 defines four severity zones (A, B, C, D) based on broadband "
        "RMS vibration velocity measured on bearing housings. Table 2 provides the applicable alarm thresholds.",
        body,
    ))

    table2_data = [
        ["ISO Zone", "Velocity RMS (mm/s)\nGroup 2 (15-300 kW)", "Velocity RMS (mm/s)\nGroup 3 (P < 15 kW)", "Condition", "Action"],
        ["A", "0 - 2.3", "0 - 1.4", "New machine acceptance", "Continue normal operation"],
        ["B", "2.3 - 4.5", "1.4 - 2.8", "Normal operation", "Schedule inspection"],
        ["C", "4.5 - 7.1", "2.8 - 4.5", "Alert - bearing degradation", "Increase monitoring frequency"],
        ["D", "> 7.1", "> 4.5", "DANGER - imminent failure", "Plan immediate shutdown"],
    ]
    t2 = Table(table2_data, colWidths=[2.0*cm, 3.5*cm, 3.5*cm, 3.5*cm, 4.1*cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e5e8e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#888888")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t2)
    story.append(Paragraph("Table 2: ISO 20816-3 Vibration Severity Zones", caption))

    story.append(Paragraph("4. Bearing Fault Frequency Reference", h1))
    story.append(Paragraph(
        "Ball bearing defects generate characteristic frequencies in the FFT spectrum. "
        "Table 3 provides pre-calculated fault frequencies for critical bearings.",
        body,
    ))

    table3_data = [
        ["Bearing", "Application", "Speed (RPM)", "BPFO (Hz)", "BPFI (Hz)", "BSF (Hz)", "FTF (Hz)"],
        ["6208-2RS", "CF-01/02/03 DE", "1500", "87.2", "112.8", "57.9", "5.8"],
        ["6309-2Z", "QP-01/02 DE", "2900", "189.4", "244.1", "124.3", "10.5"],
        ["6206-2RS", "CD-01/02 DE", "960", "49.3", "63.7", "32.2", "3.3"],
        ["6205-2RS", "BM-01 DE", "2900", "162.7", "207.3", "104.1", "9.0"],
        ["6207-2RS", "OP-01 DE", "1450", "82.3", "106.2", "53.5", "5.1"],
    ]
    t3 = Table(table3_data, colWidths=[2.2*cm, 3.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.4*cm])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#aaaaaa")),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t3)
    story.append(Paragraph("Table 3: Bearing Fault Frequency Reference", caption))

    story.append(Paragraph("5. Case Study: Bearing Defect Detection - Quench Fan CF-02", h1))
    story.append(Paragraph(
        "On 12 October 2024, the routine vibration route measurement on Quench Fan CF-02 "
        "recorded an overall RMS velocity of 9.4 mm/s, placing the machine in ISO Zone D. "
        "The FFT spectrum in Figure 1 shows a dominant peak at 87 Hz matching the BPFO for "
        "bearing 6208-2RS at 1500 RPM, confirming outer race defect.",
        body,
    ))
    story.append(chart_to_image(make_fft_chart(), width_cm=15, height_cm=7.5))
    story.append(Paragraph("Figure 1: FFT Spectrum - CF-02 Drive End Bearing, 12 Oct 2024. BPFO at 87 Hz confirmed outer race defect.", caption))

    story.append(Paragraph("6. Vibration Trend Analysis - Circulation Fan CF-01", h1))
    story.append(Paragraph(
        "Online monitoring of CF-01 NDE bearing over 90 days shows the classic exponential "
        "degradation curve. The machine crossed Zone B/C alert at Day 68 and Zone C/D alarm "
        "at Day 82. Bearing replacement on Day 85 prevented catastrophic failure.",
        body,
    ))
    story.append(chart_to_image(make_trend_chart(), width_cm=15, height_cm=6.5))
    story.append(Paragraph("Figure 2: 90-Day Vibration Trend - CF-01 NDE Bearing.", caption))

    story.append(Paragraph("7. Carburizing Process Cycle", h1))
    story.append(Paragraph(
        "Figure 3 shows a representative 8-hour carburizing cycle. Circulation fans operate "
        "at constant full load throughout. Vibration measurements must NOT be taken during "
        "quench - take readings during steady-state soak phase only (Hours 1.5 to 5.0).",
        body,
    ))
    story.append(chart_to_image(make_temp_profile(), width_cm=15, height_cm=6.0))
    story.append(Paragraph("Figure 3: Carburizing Cycle Profile - Temperature and Carbon Potential.", caption))

    story.append(Paragraph("8. Corrective Action Decision Matrix", h1))
    table4_data = [
        ["ISO Zone", "Trend", "Spectral Evidence", "Recommended Action", "Response Time"],
        ["A", "Stable", "None", "Continue normal monitoring", "Next scheduled route"],
        ["B", "Stable", "1x harmonics only", "Inspect coupling/alignment", "Next planned shutdown"],
        ["B to C", "Rising", "BPFO/BPFI onset", "Plan bearing replacement", "Within 7 days"],
        ["C", "Any", "Clear BPFO/BPFI peaks", "Authorise planned outage", "Within 48 hours"],
        ["D", "Any", "Any pattern", "STOP MACHINE immediately", "IMMEDIATE"],
    ]
    t4 = Table(table4_data, colWidths=[1.8*cm, 2.0*cm, 3.2*cm, 5.0*cm, 2.6*cm])
    t4.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e5e8e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#888888")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, -1), (-1, -1), colors.HexColor("#cc0000")),
    ]))
    story.append(t4)
    story.append(Paragraph("Table 4: Corrective Action Decision Matrix", caption))

    doc.build(story)
    print(f"PDF created: {out_path}  ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    os.makedirs("sample_documents", exist_ok=True)
    build_pdf("sample_documents/furnace_vibration_maintenance_guide.pdf")