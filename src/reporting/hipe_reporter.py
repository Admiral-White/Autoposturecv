# src/reporting/hipe_reporter.py
"""
HIPE Research Report Generator
===============================

Generates research-focused PDF reports with HIPE metrics.
These reports are designed for inclusion in scientific publications.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
from datetime import datetime
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT

from src.utils import ensure_dir

# Setup module logger
logger = logging.getLogger(__name__)


class HIPEReporter:
    """
    Generates HIPE research reports.

    This class creates publication-ready PDF reports containing all
    HIPE research metrics, including arm elevation, trunk flexion,
    velocity categories, recovery metrics, and action level flags.

    Example:
        >>> reporter = HIPEReporter('output/reports')
        >>> reporter.generate_report(hipe_results, 'subject_01')
    """

    def __init__(self, output_dir: str):
        """
        Initialize the HIPE reporter.

        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        # Initialize instance logger
        self.logger = logging.getLogger(f"{__name__}.HIPEReporter")

        # Color scheme
        self.colors = {
            'primary': colors.HexColor('#2C3E50'),  # Dark blue-gray
            'secondary': colors.HexColor('#3498DB'),  # Blue
            'accent': colors.HexColor('#E74C3C'),  # Red
            'success': colors.HexColor('#27AE60'),  # Green
            'warning': colors.HexColor('#F39C12'),  # Orange
            'danger': colors.HexColor('#C0392B'),  # Dark red
            'light': colors.HexColor('#ECF0F1'),  # Light gray
            'white': colors.white,
            'black': colors.black
        }

        # Create styles
        self.styles = self._create_styles()

        logger.info(f"📄 HIPEReporter initialized (output: {output_dir})")

    def _create_styles(self):
        """Create paragraph styles for the report."""
        styles = getSampleStyleSheet()

        # Only add custom styles if they don't already exist
        custom_styles = {
            'ReportTitle': ParagraphStyle(
                name='ReportTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=self.colors['primary'],
                alignment=TA_CENTER,
                spaceAfter=30
            ),
            'SectionHeader': ParagraphStyle(
                name='SectionHeader',
                parent=styles['Heading2'],
                fontSize=16,
                textColor=self.colors['secondary'],
                spaceAfter=12,
                spaceBefore=24
            ),
            'SubsectionHeader': ParagraphStyle(
                name='SubsectionHeader',
                parent=styles['Heading3'],
                fontSize=14,
                textColor=self.colors['primary'],
                spaceAfter=8,
                spaceBefore=16
            ),
            'BodyText': ParagraphStyle(
                name='BodyText',
                parent=styles['Normal'],
                fontSize=10,
                leading=14,
                spaceAfter=6
            ),
            'Caption': ParagraphStyle(
                name='Caption',
                parent=styles['Normal'],
                fontSize=8,
                textColor=self.colors['primary'],
                alignment=TA_CENTER,
                spaceAfter=12
            ),
            'Footer': ParagraphStyle(
                name='Footer',
                parent=styles['Normal'],
                fontSize=8,
                textColor=self.colors['primary'],
                alignment=TA_CENTER
            )
        }

        # Add each style only if it doesn't exist
        for style_name, style in custom_styles.items():
            if style_name not in styles:
                styles.add(style)
                self.logger.debug(f"Added style: {style_name}")

        return styles

    def generate_report(self,
                        hipe_results: Dict[str, Any],
                        subject_id: str,
                        figures_dir: Optional[str] = None) -> str:
        """
        Generate HIPE research report.

        Args:
            hipe_results: Results from HIPE framework
            subject_id: Subject identifier
            figures_dir: Directory containing figures to include

        Returns:
            Path to generated PDF report
        """
        logger.info(f"Generating HIPE report for {subject_id}")

        # Create filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"{subject_id}_hipe_report_{timestamp}.pdf"

        # Create PDF document
        doc = SimpleDocTemplate(
            str(filename),
            pagesize=A4,
            title=f"HIPE Research Report - {subject_id}",
            author="AutoPostureCV",
            subject="Ergonomic Exposure Assessment",
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            leftMargin=2 * cm,
            rightMargin=2 * cm
        )

        # Build story
        story = []

        # Cover page
        story.extend(self._create_cover_page(hipe_results, subject_id))
        story.append(PageBreak())

        # Executive summary
        story.extend(self._create_executive_summary(hipe_results))
        story.append(PageBreak())

        # Methodology
        story.extend(self._create_methodology_section())
        story.append(PageBreak())

        # Results sections
        story.extend(self._create_arm_elevation_section(hipe_results))
        story.append(Spacer(1, 0.5 * cm))

        story.extend(self._create_trunk_flexion_section(hipe_results))
        story.append(Spacer(1, 0.5 * cm))

        story.extend(self._create_velocity_section(hipe_results))
        story.append(Spacer(1, 0.5 * cm))

        story.extend(self._create_recovery_section(hipe_results))
        story.append(Spacer(1, 0.5 * cm))

        story.extend(self._create_percentile_section(hipe_results))
        story.append(PageBreak())

        # Action levels
        story.extend(self._create_action_levels_section(hipe_results))
        story.append(PageBreak())

        # Include figures if directory provided
        if figures_dir:
            story.extend(self._include_figures(figures_dir))

        # References
        story.extend(self._create_references_section())

        # Build PDF
        doc.build(story)

        logger.info(f"✅ Report generated: {filename}")

        return str(filename)

    def _create_cover_page(self, results: Dict, subject_id: str) -> List:
        """Create cover page."""
        story = []

        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(
            "HIPE Research Report",
            self.styles['ReportTitle']
        ))
        story.append(Spacer(1, 0.5 * inch))

        story.append(Paragraph(
            "Research-Grade Exposure Metrics",
            ParagraphStyle(
                name='Subtitle',
                parent=self.styles['Normal'],
                fontSize=14,
                textColor=self.colors['secondary'],
                alignment=TA_CENTER
            )
        ))

        story.append(Spacer(1, 1.5 * inch))

        # Subject info
        metadata = results.get('metadata', {})
        data = [
            ['Subject ID:', subject_id],
            ['Analysis Date:', results.get('timestamp', 'Unknown')[:10]],
            ['Duration:', f"{metadata.get('duration_seconds', 0):.1f} seconds"],
            ['Frames:', str(metadata.get('total_frames', 0))]
        ]

        table = Table(data, colWidths=[2 * inch, 3 * inch])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ]))

        story.append(table)
        story.append(Spacer(1, 1 * inch))

        story.append(Paragraph(
            "Generated by AutoPostureCV",
            self.styles['Footer']
        ))

        return story

    def _create_executive_summary(self, results: Dict) -> List:
        """Create executive summary section."""
        story = []

        story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))

        # Extract key metrics
        metrics = results.get('metrics', {})
        action_levels = results.get('action_levels', {})

        # Summary text
        summary = []
        summary.append("This report presents research-grade exposure metrics ")
        summary.append("aligned with the HIPE study methodology (Lewis et al. 2024) ")
        summary.append("and action levels proposed by Arvidsson et al. (2021).\n\n")

        # Action level summary
        exceeded = [k for k, v in action_levels.items() if v]
        if exceeded:
            summary.append(f"⚠️ Action levels exceeded: {len(exceeded)} indicators\n")
        else:
            summary.append("✓ All action levels within recommended limits\n")

        story.append(Paragraph(''.join(summary), self.styles['BodyText']))

        # Key findings table
        data = [['Metric', 'Value', 'Status']]

        # Arm elevation
        arm_metrics = metrics.get('arm_elevation', {})
        if arm_metrics:
            # Get first joint as example
            first_joint = list(arm_metrics.keys())[0]
            arm_data = arm_metrics[first_joint]
            arm_60 = arm_data.get(60, 0)
            status = '⚠️ Exceeded' if arm_60 > 10 else '✓ OK'
            data.append(['Arm >60° time', f"{arm_60:.1f}%", status])

        # Trunk flexion
        trunk_metrics = metrics.get('trunk_flexion', {})
        if trunk_metrics:
            # Handle both dict and nested dict formats
            if isinstance(trunk_metrics, dict):
                if 'trunk' in trunk_metrics:
                    trunk_45 = trunk_metrics['trunk'].get(45, 0)
                else:
                    trunk_45 = trunk_metrics.get(45, 0)
                status = '⚠️ Exceeded' if trunk_45 > 12.5 else '✓ OK'
                data.append(['Trunk >45° time', f"{trunk_45:.1f}%", status])

        # Velocity
        vel_metrics = metrics.get('velocity_categories', {})
        if vel_metrics:
            # Get first joint
            first_vel = list(vel_metrics.keys())[0]
            high_pct = vel_metrics[first_vel].get('high', 0)
            status = '⚠️ High' if high_pct > 30 else '✓ Moderate'
            data.append(['High velocity time', f"{high_pct:.1f}%", status])

        table = Table(data, colWidths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))

        story.append(table)

        return story

    def _create_methodology_section(self) -> List:
        """Create methodology section."""
        story = []

        story.append(Paragraph("Methodology", self.styles['SectionHeader']))

        text = [
            "This assessment uses research-grade exposure metrics aligned with ",
            "the HIPE study methodology (Lewis et al. 2024). Key metrics include:\n\n",
            "• Arm elevation: percentage of time above 30°, 60°, and 90°\n",
            "• Trunk flexion: percentage of time above 30°, 45°, 60°, and 90°\n",
            "• Velocity categories: low (<2.5°/s), medium (2.5-45°/s), high (>45°/s)\n",
            "• Neutral recovery: periods >3 seconds in <20° posture\n",
            "• Percentiles: P10, P50, P90 for all joints\n\n",
            "Action levels are based on Arvidsson et al. (2021) for arms ",
            "and Lind et al. (2020) for trunk flexion."
        ]

        story.append(Paragraph(''.join(text), self.styles['BodyText']))

        return story

    def _create_arm_elevation_section(self, results: Dict) -> List:
        """Create arm elevation results section."""
        story = []

        story.append(Paragraph("Arm Elevation Exposure", self.styles['SectionHeader']))

        metrics = results.get('metrics', {})
        arm_data = metrics.get('arm_elevation', {})

        if not arm_data:
            story.append(Paragraph("No arm elevation data available", self.styles['BodyText']))
            return story

        # Create table
        data = [['Joint', '>30° (%)', '>60° (%)', '>90° (%)', 'Status']]

        for joint, thresholds in arm_data.items():
            # Clean joint name
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))

            # Determine status
            status = '✓ OK'
            if thresholds.get(60, 0) > 10:
                status = '⚠️ High Risk'
            elif thresholds.get(30, 0) > 50:
                status = '⚠️ Moderate Risk'

            data.append([
                clean_joint,
                f"{thresholds.get(30, 0):.1f}",
                f"{thresholds.get(60, 0):.1f}",
                f"{thresholds.get(90, 0):.1f}",
                status
            ])

        table = Table(data, colWidths=[1.8 * inch, 1 * inch, 1 * inch, 1 * inch, 1.2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))

        # Color-code status
        for i, row in enumerate(data[1:], start=1):
            status = row[4]
            if 'High Risk' in status:
                table.setStyle(TableStyle([('TEXTCOLOR', (4, i), (4, i), self.colors['danger'])]))
            elif 'Moderate Risk' in status:
                table.setStyle(TableStyle([('TEXTCOLOR', (4, i), (4, i), self.colors['warning'])]))

        story.append(table)

        # Add note about action levels
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Action levels: >30° for >50% of time, >60° for >10% of time (Arvidsson et al. 2021)",
            self.styles['Caption']
        ))

        return story

    def _create_trunk_flexion_section(self, results: Dict) -> List:
        """Create trunk flexion results section."""
        story = []

        story.append(Paragraph("Trunk Flexion Exposure", self.styles['SectionHeader']))

        metrics = results.get('metrics', {})
        trunk_data = metrics.get('trunk_flexion', {})

        if not trunk_data:
            story.append(Paragraph("No trunk flexion data available", self.styles['BodyText']))
            return story

        # Handle both formats (dict of thresholds or dict of joints with thresholds)
        if isinstance(trunk_data, dict):
            # Check if it's a nested dict (joint -> thresholds) or direct thresholds
            sample_key = next(iter(trunk_data))
            if isinstance(trunk_data[sample_key], dict) and any(k in trunk_data[sample_key] for k in [30, 45, 60, 90]):
                # Nested format with joints
                all_data = []
                for joint, thresholds in trunk_data.items():
                    for thresh in [30, 45, 60, 90]:
                        all_data.append({
                            'joint': joint,
                            'threshold': thresh,
                            'value': thresholds.get(thresh, 0)
                        })

                # Create table with joints
                table_data = [['Joint', '>30°', '>45°', '>60°', '>90°']]
                for joint in trunk_data.keys():
                    row = [joint.replace('_', ' ').title()]
                    for thresh in [30, 45, 60, 90]:
                        row.append(f"{trunk_data[joint].get(thresh, 0):.1f}%")
                    table_data.append(row)

                table = Table(table_data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                    ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
                ]))
                story.append(table)

            else:
                # Direct thresholds format
                data = [['Threshold', 'Time Above (%)', 'Status']]
                for thresh in [30, 45, 60, 90]:
                    value = trunk_data.get(thresh, 0)
                    status = '✓ OK'
                    if thresh == 45 and value > 12.5:
                        status = '⚠️ Exceeded'
                    data.append([f">{thresh}°", f"{value:.1f}%", status])

                table = Table(data, colWidths=[2 * inch, 2 * inch, 2 * inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
                    ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
                ]))

                # Color-code status
                for i, row in enumerate(data[1:], start=1):
                    if 'Exceeded' in row[2]:
                        table.setStyle(TableStyle([('TEXTCOLOR', (2, i), (2, i), self.colors['danger'])]))

                story.append(table)

        # Add note about action levels
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Action level: >45° for >12.5% of time (≥1 hour) (Lind et al. 2020)",
            self.styles['Caption']
        ))

        return story

    def _create_velocity_section(self, results: Dict) -> List:
        """Create velocity categories section."""
        story = []

        story.append(Paragraph("Movement Velocity", self.styles['SectionHeader']))

        metrics = results.get('metrics', {})
        vel_data = metrics.get('velocity_categories', {})

        if not vel_data:
            story.append(Paragraph("No velocity data available", self.styles['BodyText']))
            return story

        # Create table
        data = [['Joint', 'Low (%)', 'Medium (%)', 'High (%)', 'Pattern']]

        for joint, categories in vel_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))

            # Determine movement pattern
            high = categories.get('high', 0)
            if high > 30:
                pattern = 'Fast/Jerky'
            elif high > 15:
                pattern = 'Moderate'
            else:
                pattern = 'Smooth'

            data.append([
                clean_joint,
                f"{categories.get('low', 0):.1f}",
                f"{categories.get('medium', 0):.1f}",
                f"{categories.get('high', 0):.1f}",
                pattern
            ])

        table = Table(data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch, 1.2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))

        story.append(table)

        # Add note about velocity thresholds
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Velocity categories: Low (<2.5°/s), Medium (2.5-45°/s), High (>45°/s) "
            "(Forsman et al. 2022)",
            self.styles['Caption']
        ))

        return story

    def _create_recovery_section(self, results: Dict) -> List:
        """Create recovery metrics section."""
        story = []

        story.append(Paragraph("Neutral Posture Recovery", self.styles['SectionHeader']))

        metrics = results.get('metrics', {})
        recovery_data = metrics.get('recovery', {})

        if not recovery_data:
            story.append(Paragraph("No recovery data available", self.styles['BodyText']))
            return story

        # Create table
        data = [['Joint', 'Periods/min', 'Total Time (s)', 'Avg Duration (s)', 'Periods']]

        for joint, recovery in recovery_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))

            data.append([
                clean_joint,
                f"{recovery.get('frequency_per_minute', 0):.2f}",
                f"{recovery.get('total_recovery_time', 0):.1f}",
                f"{recovery.get('avg_recovery_duration', 0):.1f}",
                str(recovery.get('num_recovery_periods', 0))
            ])

        table = Table(data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))

        story.append(table)

        # Add note about recovery definition
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Recovery periods: >3 seconds in neutral posture (<20°) "
            "(Kazmierczak et al. 2005)",
            self.styles['Caption']
        ))

        return story

    def _create_percentile_section(self, results: Dict) -> List:
        """Create percentile analysis section."""
        story = []

        story.append(Paragraph("Angle Percentiles", self.styles['SectionHeader']))

        metrics = results.get('metrics', {})
        percentile_data = metrics.get('percentiles', {})

        if not percentile_data:
            story.append(Paragraph("No percentile data available", self.styles['BodyText']))
            return story

        # Create table
        data = [['Joint', 'P10 (°)', 'P50 (°)', 'P90 (°)', 'Range']]

        for joint, percentiles in percentile_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))

            p10 = percentiles.get('p10', 0)
            p50 = percentiles.get('p50', 0)
            p90 = percentiles.get('p90', 0)
            range_val = p90 - p10

            data.append([
                clean_joint,
                f"{p10:.1f}",
                f"{p50:.1f}",
                f"{p90:.1f}",
                f"{range_val:.1f}°"
            ])

        table = Table(data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))

        story.append(table)

        return story

    def _create_action_levels_section(self, results: Dict) -> List:
        """Create action levels section."""
        story = []

        story.append(Paragraph("Action Level Exceedances", self.styles['SectionHeader']))

        action_levels = results.get('action_levels', {})

        if not action_levels:
            story.append(Paragraph(
                "✓ All action levels within recommended limits",
                self.styles['BodyText']
            ))
            return story

        # Filter exceeded flags
        exceeded = {k: v for k, v in action_levels.items() if v}

        if not exceeded:
            story.append(Paragraph(
                "✓ All action levels within recommended limits",
                self.styles['BodyText']
            ))
            return story

        # Create table of exceedances
        data = [['Action Level', 'Status', 'Reference']]

        for flag in exceeded.keys():
            if '30_exceeded' in flag:
                data.append([
                    'Arm >30° (>50% time)',
                    '⚠️ EXCEEDED',
                    'Arvidsson et al. 2021'
                ])
            elif '60_exceeded' in flag:
                data.append([
                    'Arm >60° (>10% time)',
                    '⚠️ EXCEEDED',
                    'Arvidsson et al. 2021'
                ])
            elif 'trunk_45_exceeded' in flag:
                data.append([
                    'Trunk >45° (>12.5% time)',
                    '⚠️ EXCEEDED',
                    'Lind et al. 2020'
                ])

        table = Table(data, colWidths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['danger']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ('TEXTCOLOR', (1, 1), (1, -1), self.colors['danger']),
        ]))

        story.append(table)

        # Add recommendations
        story.append(Spacer(1, 0.3 * inch))
        story.append(Paragraph(
            "Recommended Actions:",
            self.styles['SubsectionHeader']
        ))

        recs = []
        for flag in exceeded.keys():
            if '30_exceeded' in flag:
                recs.append("• Reduce time with arms >30° (target <50% of workday)")
            elif '60_exceeded' in flag:
                recs.append("• IMMEDIATE: Reduce time with arms >60° (target <10% of workday)")
            elif 'trunk_45_exceeded' in flag:
                recs.append("• Reduce trunk flexion >45° (target <1 hour per day)")

        for rec in recs:
            story.append(Paragraph(rec, self.styles['BodyText']))

        return story

    def _include_figures(self, figures_dir: str) -> List:
        """Include figures in the report."""
        story = []

        story.append(Paragraph("Visual Summary", self.styles['SectionHeader']))

        fig_path = Path(figures_dir)

        # List of figures to include
        figures = [
            ('hipe_arm_elevation.png', 'Arm Elevation Exposure'),
            ('hipe_trunk_flexion.png', 'Trunk Flexion Exposure'),
            ('hipe_velocity_categories.png', 'Velocity Categories'),
            ('hipe_recovery_metrics.png', 'Neutral Recovery Metrics'),
            ('hipe_action_levels.png', 'Action Level Exceedances'),
            ('hipe_percentiles.png', 'Angle Percentiles')
        ]

        for filename, caption in figures:
            img_path = fig_path / filename
            if img_path.exists():
                story.append(Spacer(1, 0.2 * inch))
                story.append(Paragraph(caption, self.styles['SubsectionHeader']))

                # Add image (scaled to fit page width)
                img = Image(str(img_path))
                img.drawHeight = 4 * inch
                img.drawWidth = 6 * inch
                story.append(img)

                story.append(Spacer(1, 0.1 * inch))

        return story

    def _create_references_section(self) -> List:
        """Create references section."""
        story = []

        story.append(Paragraph("References", self.styles['SectionHeader']))

        refs = [
            "Arvidsson I, Dahlqvist C, Enquist H, Nordander C. (2021). "
            "Action levels for the prevention of work-related musculoskeletal disorders "
            "in the neck and upper extremities: A proposal. Ann Work Expo Health. 65(7):741-747.",

            "Forsman M, Fan X, Rhen IM, Lind CM. (2022). "
            "Mind the gap - development of conversion models between accelerometer- and "
            "IMU-based measurements of arm and trunk postures and movements in warehouse work. "
            "Appl Ergon. 105:103841.",

            "Kazmierczak K, Mathiassen SE, Forsman M, Winkel J. (2005). "
            "An integrated analysis of ergonomics and time consumption in Swedish "
            "'craft-type' car disassembly. Appl Ergon. 36(3):263-273.",

            "Lewis C, et al. (2024). "
            "Postural workload in older workers across four physically demanding occupations. "
            "Department of Epidemiology and Global Health, Umea University.",

            "Lind CM, Forsman M, Rose LM. (2020). "
            "Development and evaluation of RAMP II - a practitioner's tool for assessing "
            "musculoskeletal disorder risk factors in industrial manual handling. "
            "Ergonomics. 63(4):477-504."
        ]

        for i, ref in enumerate(refs, 1):
            story.append(Paragraph(f"[{i}] {ref}", self.styles['BodyText']))
            story.append(Spacer(1, 0.1 * inch))

        return story