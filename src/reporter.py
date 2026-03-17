"""
PDF Report Generation Module for AutoPostureCV.
Generates professional ergonomic assessment reports with RULA, REBA, and RAMP results.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added research metrics section (HIPE study compliance)
- Added action level flags to executive summary
- Added arm elevation time above thresholds tables
- Added trunk flexion time above thresholds tables
- Added velocity categories visualization
- Added neutral recovery metrics display
- Enhanced recommendations with research-based action levels
- Added research appendices with threshold definitions
- All original functionality preserved unchanged
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import logging
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether, Flowable
)
from reportlab.graphics.shapes import Drawing, Line
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.widgets.grids import Grid
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from .utils import setup_logging

# ======================================================================
# NEW: Import research thresholds for consistency
# ======================================================================
try:
    from .constants import (
        ARM_ELEVATION_THRESHOLDS, TRUNK_FLEXION_THRESHOLDS,
        ARM_NEUTRAL_MAX, TRUNK_NEUTRAL_MAX,
        VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN, VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )
    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    # Define fallback values if constants not available
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ARM_NEUTRAL_MAX = 20
    TRUNK_NEUTRAL_MAX = 20
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


class PDFGenerator:
    """
    Professional PDF report generator for ergonomic assessments.

    Generates comprehensive reports including:
    - Executive summary with key findings
    - Methodology description
    - Joint-by-joint analysis with tables and charts
    - RULA, REBA, and RAMP scores with interpretations
    - Exposure analysis with risk levels
    - Movement analysis with velocity metrics
    - Prioritized recommendations
    - Appendices with detailed data

    NEW: Also includes research-aligned metrics for HIPE study compliance:
    - Arm elevation time above thresholds (30°, 60°, 90°)
    - Trunk flexion time above thresholds (30°, 45°, 60°, 90°)
    - Velocity categories (low/medium/high)
    - Neutral recovery frequency
    - Action level flags from literature
    """

    def __init__(self, config: Dict):
        """
        Initialize the PDF generator.

        Args:
            config: Configuration dictionary containing report settings
        """
        self.config = config
        report_config = config.get('report', {})
        pdf_config = report_config.get('pdf', {})

        # Report settings
        self.title = pdf_config.get('title', 'AutoPostureCV Ergonomic Assessment Report')
        self.author = pdf_config.get('author', 'AutoPostureCV System')
        self.subject = pdf_config.get('subject', 'Automated Posture Analysis')
        self.keywords = pdf_config.get('keywords', ['ergonomics', 'posture', 'RULA', 'REBA', 'RAMP'])
        self.page_size = self._get_page_size(pdf_config.get('page_size', 'A4'))
        self.font_family = pdf_config.get('font_family', 'Helvetica')

        # Section flags
        self.sections = report_config.get('sections', [
            'executive_summary',
            'methodology',
            'results_by_joint',
            'rula_analysis',
            'reba_analysis',
            'ramp_analysis',
            'exposure_analysis',
            'movement_analysis',
            'research_metrics',  # NEW: Added research metrics section
            'recommendations',
            'appendices'
        ])

        # Color scheme
        self.colors = {
            'primary': colors.HexColor('#2C3E50'),      # Dark blue-gray
            'secondary': colors.HexColor('#3498DB'),    # Blue
            'accent': colors.HexColor('#E74C3C'),       # Red
            'success': colors.HexColor('#27AE60'),      # Green
            'warning': colors.HexColor('#F39C12'),      # Orange
            'danger': colors.HexColor('#C0392B'),       # Dark red
            'neutral': colors.HexColor('#7F8C8D'),      # Gray
            'light': colors.HexColor('#ECF0F1'),        # Light gray
            'white': colors.white,
            'black': colors.black
        }

        # Risk level colors
        self.risk_colors = {
            'negligible': colors.HexColor('#27AE60'),    # Green
            'low': colors.HexColor('#2ECC71'),           # Light green
            'moderate': colors.HexColor('#F39C12'),       # Orange
            'high': colors.HexColor('#E67E22'),           # Dark orange
            'very_high': colors.HexColor('#C0392B'),      # Dark red
            'acceptable': colors.HexColor('#27AE60'),     # Green
            'investigation_needed': colors.HexColor('#F39C12'),  # Orange
            'investigation_and_changes_needed': colors.HexColor('#C0392B'),  # Dark red
            'level_1': colors.HexColor('#27AE60'),        # Green
            'level_2': colors.HexColor('#F1C40F'),        # Yellow
            'level_3': colors.HexColor('#F39C12'),        # Orange
            'level_4': colors.HexColor('#E67E22'),        # Dark orange
            'level_5': colors.HexColor('#C0392B')         # Dark red
        }

        # NEW: Action level colors
        self.action_level_colors = {
            'exceeded': colors.HexColor('#C0392B'),  # Red for exceeded
            'warning': colors.HexColor('#F39C12'),   # Orange for warning
            'acceptable': colors.HexColor('#27AE60') # Green for acceptable
        }

        # Styles
        self.styles = self._create_styles()

        logger.info(f"PDFGenerator initialized with page size {self.page_size}")

    def _get_page_size(self, size_name: str) -> Tuple:
        """
        Get page size tuple from name.

        Args:
            size_name: Page size name ('A4', 'letter', etc.)

        Returns:
            Page size tuple (width, height)
        """
        size_map = {
            'A4': A4,
            'letter': letter,
            'legal': (8.5 * inch, 14 * inch),
            'tabloid': (11 * inch, 17 * inch)
        }
        return size_map.get(size_name.lower(), A4)

    def _create_styles(self) -> Dict:
        """
        Create paragraph styles for the report.

        Returns:
            Dictionary of paragraph styles
        """
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
        from reportlab.lib import colors

        # Get base styles
        styles = getSampleStyleSheet()

        # Create a new dictionary for custom styles
        custom_styles = {}

        # Custom styles
        custom_styles['Title'] = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=24,
            textColor=colors.HexColor('#2C3E50'),
            alignment=TA_CENTER,
            spaceAfter=30,
            fontName='Helvetica'
        )

        custom_styles['Heading1'] = ParagraphStyle(
            'CustomHeading1',
            parent=styles['Heading1'],
            fontSize=18,
            textColor=colors.HexColor('#2C3E50'),
            spaceAfter=12,
            spaceBefore=24,
            fontName='Helvetica'
        )

        custom_styles['Heading2'] = ParagraphStyle(
            'CustomHeading2',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#3498DB'),
            spaceAfter=8,
            spaceBefore=16,
            fontName='Helvetica'
        )

        custom_styles['Heading3'] = ParagraphStyle(
            'CustomHeading3',
            parent=styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#7F8C8D'),
            spaceAfter=6,
            spaceBefore=12,
            fontName='Helvetica'
        )

        custom_styles['Normal'] = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=10,
            leading=14,
            spaceAfter=6,
            fontName='Helvetica'
        )

        custom_styles['Small'] = ParagraphStyle(
            'Small',
            parent=styles['Normal'],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor('#7F8C8D'),
            fontName='Helvetica'
        )

        custom_styles['RiskHigh'] = ParagraphStyle(
            'RiskHigh',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors.HexColor('#C0392B'),
            fontName='Helvetica',
            alignment=TA_CENTER
        )

        custom_styles['RiskMedium'] = ParagraphStyle(
            'RiskMedium',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors.HexColor('#F39C12'),
            fontName='Helvetica',
            alignment=TA_CENTER
        )

        custom_styles['RiskLow'] = ParagraphStyle(
            'RiskLow',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors.HexColor('#27AE60'),
            fontName='Helvetica',
            alignment=TA_CENTER
        )

        custom_styles['Footer'] = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.HexColor('#7F8C8D'),
            alignment=TA_CENTER,
            fontName='Helvetica'
        )

        # Update the styles dictionary
        for key, style in custom_styles.items():
            styles.add(style)

        return styles

    def generate_report(self, results: Dict, output_path: str,
                        video_name: str = None) -> str:
        """
        Generate comprehensive PDF report.

        Args:
            results: Analysis results from ErgonomicAnalyzer
            output_path: Directory to save the report
            video_name: Name of the analyzed video (optional)

        Returns:
            Path to generated PDF file
        """
        # Create output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if video_name:
            base_name = os.path.splitext(os.path.basename(video_name))[0]
            filename = f"{base_name}_ergonomic_report_{timestamp}.pdf"
        else:
            filename = f"ergonomic_report_{timestamp}.pdf"

        filepath = os.path.join(output_path, filename)

        # Create PDF document
        doc = SimpleDocTemplate(
            filepath,
            pagesize=self.page_size,
            title=self.title,
            author=self.author,
            subject=self.subject,
            keywords=', '.join(self.keywords),
            topMargin=1.5 * cm,  # Increased top margin for header
            bottomMargin=1.5 * cm,  # Increased bottom margin for footer
            leftMargin=2 * cm,
            rightMargin=2 * cm
        )

        # Build story (content)
        story = []

        # Add cover page
        story.extend(self._create_cover_page(video_name, results))
        story.append(PageBreak())

        # Add table of contents
        story.extend(self._create_table_of_contents())
        story.append(PageBreak())

        # Add sections based on configuration
        if 'executive_summary' in self.sections:
            story.extend(self._create_executive_summary(results))
            story.append(PageBreak())

        if 'methodology' in self.sections:
            story.extend(self._create_methodology_section())
            story.append(PageBreak())

        if 'results_by_joint' in self.sections:
            story.extend(self._create_joint_results_section(results))
            story.append(PageBreak())

        if 'rula_analysis' in self.sections and 'rula_analysis' in results:
            story.extend(self._create_rula_section(results['rula_analysis']))
            story.append(PageBreak())

        if 'reba_analysis' in self.sections and 'reba_analysis' in results:
            story.extend(self._create_reba_section(results['reba_analysis']))
            story.append(PageBreak())

        if 'ramp_analysis' in self.sections and 'ramp_analysis' in results:
            story.extend(self._create_ramp_section(results['ramp_analysis']))
            story.append(PageBreak())

        if 'exposure_analysis' in self.sections and 'exposure_analysis' in results:
            story.extend(self._create_exposure_section(results['exposure_analysis']))
            story.append(PageBreak())

        if 'movement_analysis' in self.sections and 'movement_analysis' in results:
            story.extend(self._create_movement_section(results['movement_analysis']))
            story.append(PageBreak())

        # NEW: Research metrics section
        if 'research_metrics' in self.sections and 'research_analysis' in results:
            story.extend(self._create_research_metrics_section(results))
            story.append(PageBreak())

        if 'recommendations' in self.sections and 'recommendations' in results:
            story.extend(self._create_recommendations_section(results['recommendations'], results))
            story.append(PageBreak())

        if 'appendices' in self.sections:
            story.extend(self._create_appendices(results))

        # Build PDF
        doc.build(story, onFirstPage=self._header_footer, onLaterPages=self._header_footer)

        logger.info(f"Report generated: {filepath}")
        return filepath

    def _header_footer(self, canvas_obj: canvas.Canvas, doc):
        """
        Add header and footer to each page.

        Args:
            canvas_obj: ReportLab canvas
            doc: Document object
        """
        # Save state
        canvas_obj.saveState()

        # Header - positioned at top of page
        canvas_obj.setFont(self.font_family, 8)
        canvas_obj.setFillColor(self.colors['neutral'])
        canvas_obj.drawString(
            doc.leftMargin,
            doc.height + doc.topMargin - 10,
            f"AutoPostureCV Ergonomic Assessment"
        )
        canvas_obj.drawString(
            doc.width + doc.leftMargin - 100,
            doc.height + doc.topMargin - 10,
            datetime.now().strftime("%Y-%m-%d")
        )

        # Footer with page number and watermark at bottom center
        canvas_obj.setFont(self.font_family, 8)
        canvas_obj.setFillColor(self.colors['neutral'])

        # Page number on left
        canvas_obj.drawString(
            doc.leftMargin,
            doc.bottomMargin - 20,
            f"Page {doc.page}"
        )

        # Confidential on right
        canvas_obj.drawString(
            doc.width + doc.leftMargin - 100,
            doc.bottomMargin - 20,
            "Confidential"
        )

        # Watermark at bottom center - LIGHT GRAY AND SMALLER
        canvas_obj.setFont(self.font_family, 7)
        canvas_obj.setFillColor(colors.HexColor('#CCCCCC'))  # Light gray
        watermark_text = "AutoPostureCV Ergonomic Assessment"
        text_width = canvas_obj.stringWidth(watermark_text, self.font_family, 7)
        canvas_obj.drawString(
            (doc.width + doc.leftMargin - text_width) / 2,
            doc.bottomMargin - 35,
            watermark_text
        )

        # Restore state
        canvas_obj.restoreState()

    def _create_cover_page(self, video_name: str, results: Dict) -> List:
        """
        Create cover page for the report.

        Args:
            video_name: Name of the analyzed video
            results: Analysis results

        Returns:
            List of flowables for cover page
        """
        story = []

        # Title
        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(self.title, self.styles['Title']))
        story.append(Spacer(1, 0.5 * inch))

        # Subtitle
        story.append(Paragraph(
            "Automated Posture Analysis Report",
            self.styles['Heading2']
        ))
        story.append(Spacer(1, 1 * inch))

        # Video information
        if video_name:
            story.append(Paragraph(
                f"<b>Video:</b> {os.path.basename(video_name)}",
                self.styles['Normal']
            ))

        # Analysis date
        story.append(Paragraph(
            f"<b>Analysis Date:</b> {datetime.now().strftime('%B %d, %Y')}",
            self.styles['Normal']
        ))

        # Analysis time and frames
        if 'metadata' in results:
            meta = results['metadata']
            duration = meta.get('duration_seconds', 0)
            minutes = int(duration // 60)
            seconds = int(duration % 60)
            frames = meta.get('num_frames', 0)

            story.append(Paragraph(
                f"<b>Analysis Duration:</b> {minutes}m {seconds}s ({frames} frames)",
                self.styles['Normal']
            ))

            # Joints analyzed
            analyzed_joints = meta.get('analyzed_joints', [])
            if analyzed_joints:
                joints_text = f"<b>Joints Analyzed:</b> {len(analyzed_joints)} joints"
                story.append(Paragraph(joints_text, self.styles['Normal']))
        else:
            story.append(Paragraph(
                f"<b>Analysis Duration:</b> N/A",
                self.styles['Normal']
            ))

        story.append(Spacer(1, 1 * inch))

        # Overall risk score
        if 'overall_risk_score' in results:
            risk_score = results['overall_risk_score']
            risk_level = self._get_risk_level_text(risk_score)

            story.append(Paragraph(
                "OVERALL RISK ASSESSMENT",
                self.styles['Heading2']
            ))
            story.append(Spacer(1, 0.2 * inch))

            # Color-coded risk box
            risk_style = self._get_risk_style(risk_score)
            story.append(Paragraph(
                f"<b>Risk Score: {risk_score:.2f} / 1.00</b>",
                risk_style
            ))
            story.append(Paragraph(
                f"<b>Risk Level: {risk_level}</b>",
                risk_style
            ))

        # NEW: Add action level warning if any exceeded
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']
                exceeded = [k for k, v in flags.items() if v]
                if exceeded:
                    story.append(Spacer(1, 0.3 * inch))
                    story.append(Paragraph(
                        "⚠️ ACTION LEVELS EXCEEDED",
                        ParagraphStyle(
                            'Warning',
                            parent=self.styles['Heading3'],
                            textColor=self.action_level_colors['exceeded'],
                            alignment=TA_CENTER
                        )
                    ))

        # Logo or decorative element
        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(
            "Generated by AutoPostureCV",
            self.styles['Small']
        ))

        return story

    def _create_table_of_contents(self) -> List:
        """
        Create table of contents page.

        Returns:
            List of flowables for TOC
        """
        story = []

        story.append(Paragraph("Table of Contents", self.styles['Heading1']))
        story.append(Spacer(1, 0.3*inch))

        # List sections
        toc_items = {
            'Executive Summary': 1,
            'Methodology': 2,
            'Results by Joint': 3,
            'RULA Analysis': 4,
            'REBA Analysis': 5,
            'RAMP Analysis': 6,
            'Exposure Analysis': 7,
            'Movement Analysis': 8,
            'Research Metrics': 9,  # NEW
            'Recommendations': 10,
            'Appendices': 11
        }

        data = [[
            Paragraph(section, self.styles['Normal']),
            Paragraph(str(page), self.styles['Normal'])
        ] for section, page in toc_items.items()]

        table = Table(data, colWidths=[4*inch, 1*inch])
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, -1), self.font_family),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('LINEABOVE', (0, 0), (-1, 0), 1, self.colors['light']),
            ('LINEBELOW', (0, -1), (-1, -1), 1, self.colors['light']),
        ]))

        story.append(table)
        return story

    def _create_executive_summary(self, results: Dict) -> List:
        """
        Create executive summary section.

        Args:
            results: Analysis results

        Returns:
            List of flowables for executive summary
        """
        story = []

        story.append(Paragraph("Executive Summary", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Key findings
        story.append(Paragraph(
            "This report presents the results of an automated ergonomic assessment "
            "using computer vision-based posture analysis. The following key findings "
            "were identified:",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        # Summary bullets
        findings = self._extract_key_findings(results)
        for finding in findings:
            story.append(Paragraph(f"• {finding}", self.styles['Normal']))

        story.append(Spacer(1, 0.3*inch))

        # NEW: Add action level flags if any
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']
                exceeded = [k for k, v in flags.items() if v]

                if exceeded:
                    story.append(Paragraph(
                        "<b>⚠️ ACTION LEVELS EXCEEDED (Research Standards):</b>",
                        ParagraphStyle(
                            'WarningHeading',
                            parent=self.styles['Heading2'],
                            textColor=self.action_level_colors['exceeded']
                        )
                    ))

                    for flag in exceeded:
                        if flag == 'arm_30_exceeded':
                            text = "• Arm elevation >30° exceeds recommended limit (>50% of workday)"
                        elif flag == 'arm_60_exceeded':
                            text = "• Arm elevation >60° exceeds recommended limit (>10% of workday)"
                        elif flag == 'arm_velocity_exceeded':
                            text = "• Arm movement velocity exceeds recommended limit (>30°/s)"
                        elif flag == 'trunk_45_exceeded':
                            text = "• Trunk flexion >45° exceeds recommended limit (>1 hour/day)"
                        else:
                            text = f"• {flag.replace('_', ' ').title()}"

                        story.append(Paragraph(text, self.styles['Normal']))

                    story.append(Spacer(1, 0.2*inch))

        # Risk summary table
        story.append(Paragraph("Risk Summary", self.styles['Heading2']))

        # Create summary data
        summary_data = [['Assessment', 'Score', 'Risk Level', 'Action Required']]

        # RULA
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            mean_score = rula.get('mean_score', 0)
            risk_level = self._get_rula_risk_level(mean_score)
            action = self._get_rula_action(mean_score)
            summary_data.append([
                'RULA',
                f"{mean_score:.1f}/7",
                risk_level,
                action
            ])

        # REBA
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            mean_score = reba.get('mean_score', 0)
            risk_level = self._get_reba_risk_level(mean_score)
            action = self._get_reba_action(mean_score)
            summary_data.append([
                'REBA',
                f"{mean_score:.1f}/15",
                risk_level,
                action
            ])

        # RAMP
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            mean_score = ramp.get('mean_score', 0)
            risk_level = self._get_ramp_risk_level(mean_score)
            action = self._get_ramp_action(mean_score)
            summary_data.append([
                'RAMP',
                f"{mean_score:.1f}/5",
                risk_level,
                action
            ])

        # Create table
        table = Table(summary_data, colWidths=[1.2*inch, 1*inch, 1.5*inch, 2.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), self.font_family),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), self.colors['light']),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))

        # Color-code risk levels
        for i, row in enumerate(summary_data[1:], start=1):
            risk_text = row[2].lower()
            for risk, color in self.risk_colors.items():
                if risk in risk_text:
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (2, i), (2, i), color)
                    ]))
                    break

        story.append(table)

        return story

    def _create_methodology_section(self) -> List:
        """
        Create methodology section.

        Returns:
            List of flowables for methodology section
        """
        story = []

        story.append(Paragraph("Methodology", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Description
        story.append(Paragraph(
            "This assessment was conducted using AutoPostureCV, an automated "
            "computer vision system for ergonomic analysis. The system uses "
            "MediaPipe for pose estimation and calculates joint angles from "
            "video data.",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        # Assessment methods
        story.append(Paragraph("Assessment Methods", self.styles['Heading2']))

        methods = [
            ("RULA (Rapid Upper Limb Assessment)",
             "Evaluates upper body posture risk on a scale of 1-7. "
             "Scores 1-2 indicate acceptable posture, 3-4 indicate further "
             "investigation needed, 5-6 indicate changes needed soon, and "
             "7 indicates immediate changes required."),

            ("REBA (Rapid Entire Body Assessment)",
             "Evaluates whole body posture risk on a scale of 1-15. "
             "Scores 1 indicate negligible risk, 2-3 low risk, 4-7 medium risk, "
             "8-10 high risk, and 11-15 very high risk requiring immediate action."),

            ("RAMP (Risk Assessment and Management Process)",
             "Provides an independent 5-level risk classification: "
             "1-Acceptable (Green), 2-Low Risk (Yellow), 3-Medium Risk (Orange), "
             "4-High Risk (Red), 5-Very High Risk (Dark Red)."),

            # NEW: Research metrics
            ("Research-Aligned Metrics (HIPE Study)",
             f"Provides exposure metrics aligned with published research: "
             f"Arm elevation thresholds: {ARM_ELEVATION_THRESHOLDS}°, "
             f"Trunk flexion thresholds: {TRUNK_FLEXION_THRESHOLDS}°, "
             f"Velocity categories: <{VELOCITY_LOW_MAX}°/s (low), >{VELOCITY_HIGH_MIN}°/s (high).")
        ]

        for method, desc in methods:
            story.append(Paragraph(f"<b>{method}</b>", self.styles['Heading3']))
            story.append(Paragraph(desc, self.styles['Normal']))
            story.append(Spacer(1, 0.1*inch))

        # Joints analyzed
        story.append(Paragraph("Joints Analyzed", self.styles['Heading2']))

        joints_text = """
        The system analyzes the following joints bilaterally where applicable:
        • Neck (flexion/extension)
        • Trunk (flexion/extension)  
        • Shoulders (abduction/adduction, flexion)
        • Elbows (flexion/extension)
        • Wrists (flexion/extension, deviation)
        • Hips (flexion/extension)
        • Knees (flexion/extension)
        • Ankles (dorsiflexion/plantarflexion)
        """

        story.append(Paragraph(joints_text, self.styles['Normal']))

        return story

    def _create_joint_results_section(self, results: Dict) -> List:
        """
        Create joint-by-joint results section.

        Args:
            results: Analysis results

        Returns:
            List of flowables for joint results section
        """
        story = []

        story.append(Paragraph("Results by Joint", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Get joint summaries
        if 'risk_summary' not in results:
            story.append(Paragraph("No joint data available", self.styles['Normal']))
            return story

        joint_summaries = results['risk_summary']

        # Create table for all joints
        data = [['Joint', 'Mean Angle', 'Max Angle', 'P95 Angle',
                 'Time >45°', 'Risk Level']]

        for joint in sorted(joint_summaries.keys()):
            if joint == 'overall':
                continue

            summary = joint_summaries[joint]

            # Format joint name
            joint_name = joint.replace('_', ' ').title()

            # Get values
            mean_angle = summary.get('mean_angle', 0)
            max_angle = summary.get('max_angle', 0)
            p95_angle = summary.get('p95_angle', 0)
            time_above = summary.get('time_above_45', 0) * 100

            # Determine risk level
            risk_level = self._get_joint_risk_level(p95_angle, time_above)

            data.append([
                joint_name,
                f"{mean_angle:.1f}°",
                f"{max_angle:.1f}°",
                f"{p95_angle:.1f}°",
                f"{time_above:.1f}%",
                risk_level
            ])

        # Create table
        table = Table(data, colWidths=[1.5*inch, 0.8*inch, 0.8*inch,
                                       0.8*inch, 0.8*inch, 1.2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), self.font_family),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), self.colors['light']),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))

        # Color-code risk levels
        for i, row in enumerate(data[1:], start=1):
            risk_text = row[5].lower()
            for risk, color in self.risk_colors.items():
                if risk in risk_text:
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (5, i), (5, i), color)
                    ]))
                    break

        story.append(table)

        return story

    def _create_rula_section(self, rula_results: Dict) -> List:
        """
        Create RULA analysis section.

        Args:
            rula_results: RULA analysis results

        Returns:
            List of flowables for RULA section
        """
        story = []

        story.append(Paragraph("RULA Analysis", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Overview
        mean_score = rula_results.get('mean_score', 0)
        risk_level = self._get_rula_risk_level(mean_score)

        story.append(Paragraph(
            f"<b>Mean RULA Score:</b> {mean_score:.2f} / 7",
            self.styles['Normal']
        ))
        story.append(Paragraph(
            f"<b>Risk Classification:</b> {risk_level}",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        # Score distribution
        story.append(Paragraph("Score Distribution", self.styles['Heading2']))

        distribution = rula_results.get('score_distribution', {})
        dist_data = [['Score', 'Count', 'Percentage']]

        for score in range(1, 8):
            if str(score) in distribution:
                count = distribution[str(score)]['count']
                pct = distribution[str(score)]['percentage']
            else:
                count = 0
                pct = 0
            dist_data.append([str(score), str(count), f"{pct:.1f}%"])

        dist_table = Table(dist_data, colWidths=[1*inch, 1*inch, 1.5*inch])
        dist_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
        ]))

        story.append(dist_table)
        story.append(Spacer(1, 0.2*inch))

        # Time in risk categories
        story.append(Paragraph("Time in Risk Categories", self.styles['Heading2']))

        time_acceptable = rula_results.get('time_acceptable', 0) * 100
        time_investigation = rula_results.get('time_investigation', 0) * 100
        time_changes = rula_results.get('time_changes_needed', 0) * 100

        time_data = [
            ['Category', 'Percentage of Time'],
            ['Acceptable (1-3)', f"{time_acceptable:.1f}%"],
            ['Investigation Needed (4-5)', f"{time_investigation:.1f}%"],
            ['Changes Needed (6-7)', f"{time_changes:.1f}%"]
        ]

        time_table = Table(time_data, colWidths=[2*inch, 2*inch])
        time_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
        ]))

        story.append(time_table)

        return story

    def _create_reba_section(self, reba_results: Dict) -> List:
        """
        Create REBA analysis section.

        Args:
            reba_results: REBA analysis results

        Returns:
            List of flowables for REBA section
        """
        story = []

        story.append(Paragraph("REBA Analysis", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Overview
        mean_score = reba_results.get('mean_score', 0)
        risk_level = self._get_reba_risk_level(mean_score)

        story.append(Paragraph(
            f"<b>Mean REBA Score:</b> {mean_score:.2f} / 15",
            self.styles['Normal']
        ))
        story.append(Paragraph(
            f"<b>Risk Classification:</b> {risk_level}",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        # Action levels
        story.append(Paragraph("Action Levels", self.styles['Heading2']))

        action_levels = reba_results.get('action_levels', {})
        action_data = [['Level', 'Action Required', 'Time (%)']]

        for level, info in action_levels.items():
            level_name = level.replace('_', ' ').title()
            action = info.get('action', '')
            pct = info.get('percentage', 0)
            action_data.append([level_name, action, f"{pct:.1f}%"])

        action_table = Table(action_data, colWidths=[1.2*inch, 3*inch, 1*inch])
        action_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
        ]))

        story.append(action_table)

        return story

    def _create_ramp_section(self, ramp_results: Dict) -> List:
        """
        Create RAMP analysis section.

        Args:
            ramp_results: RAMP analysis results

        Returns:
            List of flowables for RAMP section
        """
        story = []

        story.append(Paragraph("RAMP Analysis", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Overview
        mean_score = ramp_results.get('mean_score', 0)
        risk_level = self._get_ramp_risk_level(mean_score)

        story.append(Paragraph(
            f"<b>Mean RAMP Score:</b> {mean_score:.2f} / 5",
            self.styles['Normal']
        ))
        story.append(Paragraph(
            f"<b>Risk Classification:</b> {risk_level}",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        # Time by risk level
        story.append(Paragraph("Time by Risk Level", self.styles['Heading2']))

        time_by_risk = ramp_results.get('time_by_risk_level', {})
        risk_data = [['Risk Level', 'Percentage of Time']]

        for level, pct in time_by_risk.items():
            if level not in ['action_required', 'urgent_action']:
                level_name = level.replace('_', ' ').title()
                risk_data.append([level_name, f"{pct*100:.1f}%"])

        risk_table = Table(risk_data, colWidths=[2*inch, 2*inch])
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
        ]))

        story.append(risk_table)

        # Action required summary
        action_required = time_by_risk.get('action_required', 0) * 100
        urgent_action = time_by_risk.get('urgent_action', 0) * 100

        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph(
            f"<b>Action Required (Score ≥3):</b> {action_required:.1f}% of time",
            self.styles['Normal']
        ))
        story.append(Paragraph(
            f"<b>Urgent Action (Score ≥4):</b> {urgent_action:.1f}% of time",
            self.styles['Normal']
        ))

        return story

    def _create_exposure_section(self, exposure_results: Dict) -> List:
        """
        Create exposure analysis section.

        Args:
            exposure_results: Exposure analysis results

        Returns:
            List of flowables for exposure section
        """
        story = []

        story.append(Paragraph("Exposure Analysis", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Create exposure table
        data = [['Joint', '>20°', '>30°', '>45°', '>60°', 'Cumulative Risk']]

        for joint, joint_data in exposure_results.items():
            joint_name = joint.replace('_', ' ').title()

            # Get exposure indices
            exp_20 = joint_data.get('>20deg', {}).get('exposure_index', 0)
            exp_30 = joint_data.get('>30deg', {}).get('exposure_index', 0)
            exp_45 = joint_data.get('>45deg', {}).get('exposure_index', 0)
            exp_60 = joint_data.get('>60deg', {}).get('exposure_index', 0)

            # Get cumulative risk
            cumulative = joint_data.get('cumulative', {})
            cum_risk = cumulative.get('risk_level', 'unknown')

            data.append([
                joint_name,
                f"{exp_20:.2f}",
                f"{exp_30:.2f}",
                f"{exp_45:.2f}",
                f"{exp_60:.2f}",
                cum_risk.replace('_', ' ').title()
            ])

        # Create table
        table = Table(data, colWidths=[1.2*inch, 0.8*inch, 0.8*inch,
                                       0.8*inch, 0.8*inch, 1.2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), self.font_family),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), self.colors['light']),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
        ]))

        # Color-code cumulative risk
        for i, row in enumerate(data[1:], start=1):
            risk_text = row[5].lower()
            for risk, color in self.risk_colors.items():
                if risk in risk_text:
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (5, i), (5, i), color)
                    ]))
                    break

        story.append(table)

        return story

    def _create_movement_section(self, movement_results: Dict) -> List:
        """
        Create movement analysis section.

        Args:
            movement_results: Movement analysis results

        Returns:
            List of flowables for movement section
        """
        story = []

        story.append(Paragraph("Movement Analysis", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Velocity statistics
        if 'velocity_stats' in movement_results and movement_results['velocity_stats']:
            story.append(Paragraph("Velocity Statistics", self.styles['Heading2']))

            velo_data = [['Joint', 'Mean Vel', 'Max Vel', 'P95 Vel', 'Risk Level']]

            for joint, stats in movement_results['velocity_stats'].items():
                joint_name = joint.replace('_', ' ').title()
                mean_vel = stats.get('mean_velocity', 0)
                max_vel = stats.get('max_velocity', 0)
                p95_vel = stats.get('p95_velocity', 0)
                risk = stats.get('risk_classification', {}).get('level', 'unknown')

                velo_data.append([
                    joint_name,
                    f"{mean_vel:.1f}°/s",
                    f"{max_vel:.1f}°/s",
                    f"{p95_vel:.1f}°/s",
                    risk.title()
                ])

            velo_table = Table(velo_data, colWidths=[1.2*inch, 0.9*inch,
                                                      0.9*inch, 0.9*inch, 1*inch])
            velo_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
            ]))

            story.append(velo_table)
            story.append(Spacer(1, 0.2*inch))

        # Frequency analysis
        if 'frequency_analysis' in movement_results and movement_results['frequency_analysis']:
            story.append(Paragraph("Movement Frequency", self.styles['Heading2']))

            freq_data = [['Joint', 'Movements/min', 'Risk Level']]

            for joint, freq in movement_results['frequency_analysis'].items():
                joint_name = joint.replace('_', ' ').title()
                movements = freq.get('movements_per_minute', 0)
                risk = freq.get('risk_level', 'unknown')

                freq_data.append([
                    joint_name,
                    f"{movements:.1f}",
                    risk.title()
                ])

            freq_table = Table(freq_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
            freq_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ]))

            story.append(freq_table)

        return story

    # ==================================================================
    # NEW: Research Metrics Section (HIPE Study Compliance)
    # ==================================================================

    def _create_research_metrics_section(self, results: Dict) -> List:
        """
        Create research-aligned metrics section for HIPE study compliance.

        Args:
            results: Analysis results containing research_analysis

        Returns:
            List of flowables for research metrics section
        """
        story = []

        story.append(Paragraph("Research-Aligned Exposure Metrics", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        story.append(Paragraph(
            "The following metrics are aligned with the HIPE study methodology "
            "and enable comparison with IMU-based measurements from published research.",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))

        research = results.get('research_analysis', {})

        # Arm elevation time above thresholds
        if 'arm_elevation' in research and research['arm_elevation']:
            story.append(Paragraph(
                "Arm Elevation Exposure",
                self.styles['Heading2']
            ))

            story.append(Paragraph(
                f"Thresholds: {ARM_ELEVATION_THRESHOLDS}° - percentage of workday above each angle",
                self.styles['Small']
            ))
            story.append(Spacer(1, 0.1*inch))

            data = [['Joint', 'Time >30° (%)', 'Time >60° (%)', 'Time >90° (%)']]

            for joint, thresholds in research['arm_elevation'].items():
                row = [joint.replace('_', ' ').title()]
                for thresh in [30, 60, 90]:
                    pct = thresholds.get(thresh, 0)
                    # Mark with asterisk if exceeds action level
                    if thresh == 30 and pct > ACTION_LEVELS['arm_30_exceed']:
                        row.append(f"{pct:.1f}%*")
                    elif thresh == 60 and pct > ACTION_LEVELS['arm_60_exceed']:
                        row.append(f"{pct:.1f}%*")
                    else:
                        row.append(f"{pct:.1f}%")
                data.append(row)

            table = Table(data, colWidths=[1.5*inch, 1.2*inch, 1.2*inch, 1.2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), self.font_family),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))

            # Highlight exceeded values in red
            for i, row in enumerate(data[1:], start=1):
                for j, cell in enumerate(row):
                    if isinstance(cell, str) and '*' in cell:
                        table.setStyle(TableStyle([
                            ('TEXTCOLOR', (j, i), (j, i), self.action_level_colors['exceeded'])
                        ]))

            story.append(table)
            story.append(Spacer(1, 0.2*inch))

        # Trunk flexion time above thresholds
        if 'trunk_flexion' in research and research['trunk_flexion']:
            story.append(Paragraph(
                "Trunk Flexion Exposure",
                self.styles['Heading2']
            ))

            story.append(Paragraph(
                f"Thresholds: {TRUNK_FLEXION_THRESHOLDS}° - percentage of workday above each angle",
                self.styles['Small']
            ))
            story.append(Spacer(1, 0.1*inch))

            data = [['Joint', 'Time >30° (%)', 'Time >45° (%)', 'Time >60° (%)', 'Time >90° (%)']]

            for joint, thresholds in research['trunk_flexion'].items():
                row = [joint.replace('_', ' ').title()]
                for thresh in [30, 45, 60, 90]:
                    pct = thresholds.get(thresh, 0)
                    if thresh == 45 and pct > ACTION_LEVELS['trunk_45_exceed']:
                        row.append(f"{pct:.1f}%*")
                    else:
                        row.append(f"{pct:.1f}%")
                data.append(row)

            table = Table(data, colWidths=[1.2*inch, 1*inch, 1*inch, 1*inch, 1*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), self.font_family),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))

            # Highlight exceeded values
            for i, row in enumerate(data[1:], start=1):
                for j, cell in enumerate(row):
                    if isinstance(cell, str) and '*' in cell:
                        table.setStyle(TableStyle([
                            ('TEXTCOLOR', (j, i), (j, i), self.action_level_colors['exceeded'])
                        ]))

            story.append(table)
            story.append(Spacer(1, 0.2*inch))

        # Velocity categories
        if 'velocity_metrics' in research and research['velocity_metrics']:
            story.append(Paragraph(
                "Movement Velocity Categories",
                self.styles['Heading2']
            ))

            story.append(Paragraph(
                f"Low velocity: <{VELOCITY_LOW_MAX}°/s | High velocity: >{VELOCITY_HIGH_MIN}°/s",
                self.styles['Small']
            ))
            story.append(Spacer(1, 0.1*inch))

            data = [['Joint', 'Low (%)', 'Medium (%)', 'High (%)']]

            for joint, categories in research['velocity_metrics'].items():
                low = categories.get('low', 0)
                medium = categories.get('medium', 0)
                high = categories.get('high', 0)

                # Check if median velocity exceeds action level
                median_vel = research.get('median_velocities', {}).get(joint, 0)
                high_display = f"{high:.1f}%"
                if median_vel > VELOCITY_ACTION_MEDIAN:
                    high_display = f"{high:.1f}%*"

                data.append([
                    joint.replace('_', ' ').title(),
                    f"{low:.1f}%",
                    f"{medium:.1f}%",
                    high_display
                ])

            table = Table(data, colWidths=[1.5*inch, 1.2*inch, 1.2*inch, 1.2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), self.font_family),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ]))

            # Highlight exceeded values
            for i, row in enumerate(data[1:], start=1):
                if isinstance(row[3], str) and '*' in row[3]:
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (3, i), (3, i), self.action_level_colors['exceeded'])
                    ]))

            story.append(table)
            story.append(Spacer(1, 0.2*inch))

        # Recovery metrics
        if 'recovery_metrics' in research and research['recovery_metrics']:
            story.append(Paragraph(
                "Neutral Posture Recovery",
                self.styles['Heading2']
            ))

            story.append(Paragraph(
                f"Recovery periods: >3 seconds in neutral posture (<{ARM_NEUTRAL_MAX}° for arms, <{TRUNK_NEUTRAL_MAX}° for trunk)",
                self.styles['Small']
            ))
            story.append(Spacer(1, 0.1*inch))

            data = [['Joint', 'Recovery Periods/min', 'Total Recovery (s)', 'Avg Duration (s)']]

            for joint, recovery in research['recovery_metrics'].items():
                data.append([
                    joint.replace('_', ' ').title(),
                    f"{recovery.get('frequency_per_minute', 0):.2f}",
                    f"{recovery.get('total_recovery_time', 0):.1f}",
                    f"{recovery.get('avg_recovery_duration', 0):.1f}"
                ])

            table = Table(data, colWidths=[1.5*inch, 1.2*inch, 1.2*inch, 1.2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), self.font_family),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ]))

            story.append(table)

        # Footnote for action levels
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph(
            "* Exceeds recommended action level from literature",
            self.styles['Small']
        ))

        return story

    def _create_recommendations_section(self, recommendations: List[str], results: Dict) -> List:
        """
        Create recommendations section.

        Args:
            recommendations: List of recommendation strings
            results: Complete analysis results (for research metrics)

        Returns:
            List of flowables for recommendations section
        """
        story = []

        story.append(Paragraph("Recommendations", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # NEW: Add research-based recommendations if action levels exceeded
        research_recs = []
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']

                if flags.get('arm_60_exceeded', False):
                    research_recs.append(
                        "IMMEDIATE ACTION: Arm elevation >60° exceeds recommended action level (>10% of workday). "
                        "Redesign work to lower arm positions and provide adjustable workstations."
                    )

                if flags.get('arm_30_exceeded', False):
                    research_recs.append(
                        "HIGH PRIORITY: Arm elevation >30° exceeds recommended action level (>50% of workday). "
                        "Implement task rotation and raise awareness of arm positioning."
                    )

                if flags.get('trunk_45_exceeded', False):
                    research_recs.append(
                        "HIGH PRIORITY: Trunk flexion >45° exceeds recommended action level (>1 hour/day). "
                        "Provide lift assists and review work methods to reduce forward bending."
                    )

                if flags.get('arm_velocity_exceeded', False):
                    research_recs.append(
                        "INVESTIGATION NEEDED: Arm movement velocity exceeds recommended level. "
                        "Review work pace and consider task automation for high-speed movements."
                    )

        # Combine with existing recommendations
        all_recs = research_recs + recommendations

        # Group recommendations by priority
        priority_groups = {
            'IMMEDIATE': [],
            'URGENT': [],
            'HIGH': [],
            'INVESTIGATION': [],
            'MONITOR': [],
            'GENERAL': []
        }

        for rec in all_recs:
            if 'IMMEDIATE' in rec.upper():
                priority_groups['IMMEDIATE'].append(rec)
            elif 'URGENT' in rec.upper():
                priority_groups['URGENT'].append(rec)
            elif 'HIGH' in rec.upper():
                priority_groups['HIGH'].append(rec)
            elif 'INVESTIGATION' in rec.upper():
                priority_groups['INVESTIGATION'].append(rec)
            elif 'MONITOR' in rec.upper():
                priority_groups['MONITOR'].append(rec)
            else:
                priority_groups['GENERAL'].append(rec)

        # Display by priority
        priority_order = ['IMMEDIATE', 'URGENT', 'HIGH',
                          'INVESTIGATION', 'MONITOR', 'GENERAL']

        for priority in priority_order:
            if priority_groups[priority]:
                # Priority header with appropriate color
                color = self.colors['danger'] if priority in ['IMMEDIATE', 'URGENT'] else \
                        self.colors['warning'] if priority == 'HIGH' else \
                        self.colors['secondary']

                story.append(Paragraph(
                    f"<b>{priority} PRIORITY</b>",
                    ParagraphStyle(
                        'Priority',
                        parent=self.styles['Heading2'],
                        textColor=color
                    )
                ))

                for rec in priority_groups[priority]:
                    # Remove priority prefix if present
                    clean_rec = rec
                    for prefix in ['IMMEDIATE ACTION: ', 'URGENT INTERVENTION REQUIRED: ',
                                  'HIGH PRIORITY: ', 'HIGH RISK: ', 'INVESTIGATION NEEDED: ',
                                  'MEDIUM RISK: ']:
                        if clean_rec.startswith(prefix):
                            clean_rec = clean_rec[len(prefix):]
                            break

                    story.append(Paragraph(f"• {clean_rec}", self.styles['Normal']))

                story.append(Spacer(1, 0.1*inch))

        return story

    def _create_appendices(self, results: Dict) -> List:
        """
        Create appendices section with detailed data.

        Args:
            results: Complete analysis results

        Returns:
            List of flowables for appendices
        """
        story = []

        story.append(Paragraph("Appendices", self.styles['Heading1']))
        story.append(Spacer(1, 0.2*inch))

        # Appendix A: Detailed Joint Statistics
        story.append(Paragraph("Appendix A: Detailed Joint Statistics",
                               self.styles['Heading2']))

        if 'time_series_stats' in results:
            stats = results['time_series_stats']

            for joint, joint_stats in stats.items():
                story.append(Paragraph(f"<b>{joint.replace('_', ' ').title()}</b>",
                                       self.styles['Heading3']))

                # Create statistics table
                stat_data = [['Metric', 'Value']]
                for key, value in joint_stats.items():
                    if isinstance(value, (int, float)):
                        # Format key name
                        key_name = key.replace('_', ' ').title()
                        stat_data.append([key_name, f"{value:.2f}"])

                stat_table = Table(stat_data, colWidths=[2*inch, 2*inch])
                stat_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), self.colors['light']),
                    ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
                    ('FONTSIZE', (0, 0), (-1, -1), 8),
                ]))

                story.append(stat_table)
                story.append(Spacer(1, 0.1*inch))

        # Appendix B: Raw Data Summary
        story.append(PageBreak())
        story.append(Paragraph("Appendix B: Raw Data Summary",
                               self.styles['Heading2']))

        if 'metadata' in results:
            meta = results['metadata']
            meta_data = [['Parameter', 'Value']]
            meta_data.append(['Total Frames', str(meta.get('num_frames', 0))])
            meta_data.append(['Duration (s)', f"{meta.get('duration_seconds', 0):.2f}"])
            meta_data.append(['FPS', f"{meta.get('fps', 0):.1f}"])
            meta_data.append(['Joints Analyzed', ', '.join(meta.get('analyzed_joints', []))])

            meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
            meta_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['light']),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['white']),
            ]))

            story.append(meta_table)

        # NEW: Appendix C: Research Metrics Definitions
        story.append(PageBreak())
        story.append(Paragraph("Appendix C: Research Metrics Definitions",
                               self.styles['Heading2']))

        research_defs = f"""
        Research-aligned metrics based on HIPE study methodology:

        • Arm elevation thresholds: {ARM_ELEVATION_THRESHOLDS}° - percentage of time above each threshold
        • Trunk flexion thresholds: {TRUNK_FLEXION_THRESHOLDS}° - percentage of time above each threshold
        • Neutral posture: <{ARM_NEUTRAL_MAX}° (arms) and <{TRUNK_NEUTRAL_MAX}° (trunk)
        • Low velocity: <{VELOCITY_LOW_MAX}°/s (static postures)
        • High velocity: >{VELOCITY_HIGH_MIN}°/s (fast movements)
        • Action level for median velocity: {VELOCITY_ACTION_MEDIAN}°/s (converted from 60°/s accelerometer)

        Action levels from literature:
        • Arm >30°: >{ACTION_LEVELS['arm_30_exceed']}% of workday
        • Arm >60°: >{ACTION_LEVELS['arm_60_exceed']}% of workday
        • Arm median velocity: >{ACTION_LEVELS['arm_median_velocity_exceed']}°/s
        • Trunk >45°: >{ACTION_LEVELS['trunk_45_exceed']}% of workday (≥1 hour)

        Reference:
        Arvidsson et al. (2021) - Action levels for prevention of work-related MSDs
        Lind et al. (2020) - RAMP tool development
        Forsman et al. (2022) - Velocity conversion model
        """

        story.append(Paragraph(research_defs, self.styles['Normal']))

        return story

    def _extract_key_findings(self, results: Dict) -> List[str]:
        """
        Extract key findings from analysis results.

        Args:
            results: Analysis results

        Returns:
            List of key finding strings
        """
        findings = []

        # Overall risk
        if 'overall_risk_score' in results:
            score = results['overall_risk_score']
            if score > 0.6:
                findings.append(f"Overall risk is HIGH (score: {score:.2f})")
            elif score > 0.4:
                findings.append(f"Overall risk is MODERATE (score: {score:.2f})")
            else:
                findings.append(f"Overall risk is LOW (score: {score:.2f})")

        # RULA findings
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            mean_score = rula.get('mean_score', 0)
            if mean_score > 5:
                findings.append(f"RULA score indicates HIGH risk (mean: {mean_score:.1f}/7)")
            elif mean_score > 3:
                findings.append(f"RULA score indicates MODERATE risk (mean: {mean_score:.1f}/7)")

        # REBA findings
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            mean_score = reba.get('mean_score', 0)
            if mean_score > 8:
                findings.append(f"REBA score indicates HIGH risk (mean: {mean_score:.1f}/15)")
            elif mean_score > 4:
                findings.append(f"REBA score indicates MODERATE risk (mean: {mean_score:.1f}/15)")

        # Joint-specific findings
        if 'risk_summary' in results:
            high_risk_joints = []
            for joint, summary in results['risk_summary'].items():
                if joint == 'overall':
                    continue
                p95 = summary.get('p95_angle', 0)
                if p95 > 60:
                    high_risk_joints.append(joint.replace('_', ' ').title())

            if high_risk_joints:
                findings.append(f"High-risk postures detected in: {', '.join(high_risk_joints[:3])}")

        # Static posture findings
        if 'static_posture_analysis' in results:
            static = results['static_posture_analysis']
            if static.get('proportion_static', 0) > 0.3:
                findings.append(f"Significant static posture time ({static['proportion_static']*100:.1f}%)")

        # NEW: Research findings
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']
                exceeded = [k for k, v in flags.items() if v]
                if exceeded:
                    findings.append(f"Research action levels exceeded: {len(exceeded)} indicators")

        return findings

    def _get_risk_level_text(self, score: float) -> str:
        """
        Get risk level text from score.

        Args:
            score: Risk score (0-1)

        Returns:
            Risk level text
        """
        if score < 0.2:
            return "LOW"
        elif score < 0.4:
            return "MODERATE"
        elif score < 0.6:
            return "HIGH"
        else:
            return "VERY HIGH"

    def _get_risk_style(self, score: float) -> ParagraphStyle:
        """
        Get paragraph style based on risk score.

        Args:
            score: Risk score (0-1)

        Returns:
            ParagraphStyle
        """
        if score < 0.2:
            return self.styles['RiskLow']
        elif score < 0.4:
            return self.styles['RiskMedium']
        else:
            return self.styles['RiskHigh']

    def _get_rula_risk_level(self, score: float) -> str:
        """
        Get RULA risk level from score.

        Args:
            score: RULA score (1-7)

        Returns:
            Risk level text
        """
        if score <= 3:
            return "Acceptable"
        elif score <= 5:
            return "Investigation Needed"
        else:
            return "Changes Needed"

    def _get_rula_action(self, score: float) -> str:
        """
        Get RULA action from score.

        Args:
            score: RULA score (1-7)

        Returns:
            Action text
        """
        if score <= 3:
            return "No action required"
        elif score <= 5:
            return "Further investigation"
        else:
            return "Changes needed soon"

    def _get_reba_risk_level(self, score: float) -> str:
        """
        Get REBA risk level from score.

        Args:
            score: REBA score (1-15)

        Returns:
            Risk level text
        """
        if score <= 3:
            return "Negligible/Low"
        elif score <= 7:
            return "Medium"
        elif score <= 10:
            return "High"
        else:
            return "Very High"

    def _get_reba_action(self, score: float) -> str:
        """
        Get REBA action from score.

        Args:
            score: REBA score (1-15)

        Returns:
            Action text
        """
        if score <= 3:
            return "Change may be needed"
        elif score <= 7:
            return "Further investigation"
        elif score <= 10:
            return "Investigate and implement change"
        else:
            return "Implement change now"

    def _get_ramp_risk_level(self, score: float) -> str:
        """
        Get RAMP risk level from score.

        Args:
            score: RAMP score (1-5)

        Returns:
            Risk level text
        """
        levels = {
            1: "Acceptable",
            2: "Low Risk",
            3: "Medium Risk",
            4: "High Risk",
            5: "Very High Risk"
        }
        return levels.get(int(score), "Unknown")

    def _get_ramp_action(self, score: float) -> str:
        """
        Get RAMP action from score.

        Args:
            score: RAMP score (1-5)

        Returns:
            Action text
        """
        if score <= 2:
            return "Monitor"
        elif score == 3:
            return "Investigate"
        else:
            return "Take action"

    def _get_joint_risk_level(self, p95_angle: float, time_above: float) -> str:
        """
        Get joint risk level from metrics.

        Args:
            p95_angle: 95th percentile angle
            time_above: Percentage of time above 45°

        Returns:
            Risk level text
        """
        if p95_angle < 30 and time_above < 10:
            return "Low"
        elif p95_angle < 45 and time_above < 25:
            return "Moderate"
        elif p95_angle < 60 and time_above < 50:
            return "High"
        else:
            return "Very High"