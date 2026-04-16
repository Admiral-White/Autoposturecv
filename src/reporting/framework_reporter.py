# src/reporting/framework_reporter.py
"""
Framework Reporter
===================

Generates combined PDF reports for multiple frameworks.
Handles report generation when multiple assessment methods are enabled.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
from datetime import datetime
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie

from src.utils import ensure_dir

# Setup module logger
logger = logging.getLogger(__name__)


class FrameworkReporter:
    """
    Generates combined reports for multiple frameworks.

    This class creates comprehensive PDF reports that include results
    from all enabled frameworks (HIPE, RULA, REBA, RAMP) in a single,
    well-organized document.

    Example:
        >>> reporter = FrameworkReporter('output/reports')
        >>> reporter.generate_combined_report(results, 'combined_report.pdf')
    """

    def __init__(self, output_dir: str):
        """
        Initialize the framework reporter.

        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        # Color scheme for different frameworks
        self.colors = {
            'primary': colors.HexColor('#2C3E50'),  # Dark blue-gray
            'secondary': colors.HexColor('#3498DB'),  # Blue
            'accent': colors.HexColor('#E74C3C'),  # Red
            'success': colors.HexColor('#27AE60'),  # Green
            'warning': colors.HexColor('#F39C12'),  # Orange
            'danger': colors.HexColor('#C0392B'),  # Dark red
            'light': colors.HexColor('#ECF0F1'),  # Light gray
            'white': colors.white,
            'black': colors.black,

            # Framework-specific colors
            'hipe': colors.HexColor('#3498DB'),  # Blue
            'rula': colors.HexColor('#E67E22'),  # Orange
            'reba': colors.HexColor('#27AE60'),  # Green
            'ramp': colors.HexColor('#9B59B6')  # Purple
        }

        # Create styles
        self.styles = self._create_styles()

        logger.info(f"📄 FrameworkReporter initialized (output: {output_dir})")

    def _create_styles(self):
        """Create paragraph styles for the report."""
        styles = getSampleStyleSheet()

        # Custom styles
        styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=self.colors['primary'],
            alignment=TA_CENTER,
            spaceAfter=30
        ))

        styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=styles['Heading2'],
            fontSize=18,
            textColor=self.colors['secondary'],
            spaceAfter=12,
            spaceBefore=24,
            alignment=TA_LEFT
        ))

        styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=styles['Heading3'],
            fontSize=14,
            textColor=self.colors['primary'],
            spaceAfter=8,
            spaceBefore=16
        ))

        styles.add(ParagraphStyle(
            name='FrameworkHeader',
            parent=styles['Heading3'],
            fontSize=16,
            textColor=self.colors['accent'],
            spaceAfter=10,
            spaceBefore=20,
            alignment=TA_LEFT
        ))

        styles.add(ParagraphStyle(
            name='BodyText',
            parent=styles['Normal'],
            fontSize=10,
            leading=14,
            spaceAfter=6
        ))

        styles.add(ParagraphStyle(
            name='Caption',
            parent=styles['Normal'],
            fontSize=8,
            textColor=self.colors['primary'],
            alignment=TA_CENTER,
            spaceAfter=12
        ))

        styles.add(ParagraphStyle(
            name='Footer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=self.colors['primary'],
            alignment=TA_CENTER
        ))

        styles.add(ParagraphStyle(
            name='RiskHigh',
            parent=styles['Normal'],
            fontSize=12,
            textColor=self.colors['danger'],
            alignment=TA_CENTER
        ))

        styles.add(ParagraphStyle(
            name='RiskMedium',
            parent=styles['Normal'],
            fontSize=12,
            textColor=self.colors['warning'],
            alignment=TA_CENTER
        ))

        styles.add(ParagraphStyle(
            name='RiskLow',
            parent=styles['Normal'],
            fontSize=12,
            textColor=self.colors['success'],
            alignment=TA_CENTER
        ))

        return styles

    def generate_combined_report(self,
                                 results: Dict[str, Any],
                                 output_file: str = 'combined_report.pdf',
                                 subject_id: Optional[str] = None,
                                 figures_dir: Optional[str] = None) -> str:
        """
        Generate combined report with results from all frameworks.

        Args:
            results: Combined results from orchestrator
            output_file: Output filename
            subject_id: Subject identifier
            figures_dir: Directory containing figures to include

        Returns:
            Path to generated PDF report
        """
        logger.info("Generating combined framework report...")

        # Extract frameworks from results
        frameworks = results.get('frameworks', {})
        metadata = results.get('metadata', {})

        if not frameworks:
            logger.error("No framework results found")
            raise ValueError("No framework results to report")

        # Create filename
        if not output_file.endswith('.pdf'):
            output_file += '.pdf'

        if subject_id:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.output_dir / f"{subject_id}_combined_report_{timestamp}.pdf"
        else:
            filename = self.output_dir / output_file

        # Create PDF document
        doc = SimpleDocTemplate(
            str(filename),
            pagesize=A4,
            title=f"Combined Ergonomic Assessment Report",
            author="AutoPostureCV",
            subject="Multi-Framework Ergonomic Assessment",
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            leftMargin=2 * cm,
            rightMargin=2 * cm
        )

        # Build story
        story = []

        # Cover page
        story.extend(self._create_cover_page(metadata, list(frameworks.keys()), subject_id))
        story.append(PageBreak())

        # Executive summary
        story.extend(self._create_executive_summary(frameworks))
        story.append(PageBreak())

        # Methodology
        story.extend(self._create_methodology_section(list(frameworks.keys())))
        story.append(PageBreak())

        # Results by framework
        for fw_name in ['HIPE', 'RULA', 'REBA', 'RAMP']:
            if fw_name in frameworks:
                story.extend(self._create_framework_section(fw_name, frameworks[fw_name]))
                story.append(PageBreak())

        # Cross-framework comparison
        if len(frameworks) > 1:
            story.extend(self._create_comparison_section(frameworks))
            story.append(PageBreak())

        # Recommendations
        story.extend(self._create_recommendations_section(frameworks))
        story.append(PageBreak())

        # Include figures if directory provided
        if figures_dir:
            story.extend(self._include_figures(figures_dir, list(frameworks.keys())))
            story.append(PageBreak())

        # References
        story.extend(self._create_references_section())

        # Build PDF
        doc.build(story)

        logger.info(f"✅ Combined report generated: {filename}")

        return str(filename)

    def _create_cover_page(self,
                           metadata: Dict[str, Any],
                           frameworks: List[str],
                           subject_id: Optional[str]) -> List:
        """Create cover page."""
        story = []

        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(
            "Multi-Framework Ergonomic Assessment",
            self.styles['ReportTitle']
        ))
        story.append(Spacer(1, 0.5 * inch))

        story.append(Paragraph(
            "Combined Report: HIPE, RULA, REBA & RAMP",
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
        data = [
            ['Subject ID:', subject_id or metadata.get('video_name', 'Unknown')],
            ['Analysis Date:', metadata.get('timestamp', datetime.now().isoformat())[:10]],
            ['Duration:', f"{metadata.get('duration_seconds', 0):.1f} seconds"],
            ['Frameworks:', ', '.join(frameworks)],
            ['Frames:', str(metadata.get('total_frames', 0))]
        ]

        table = Table(data, colWidths=[2 * inch, 4 * inch])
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

    def _create_executive_summary(self, frameworks: Dict[str, Any]) -> List:
        """Create executive summary section."""
        story = []

        story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))

        # Summary text
        summary = []
        summary.append("This report presents a comprehensive ergonomic assessment using ")
        summary.append(f"{len(frameworks)} different frameworks: {', '.join(frameworks.keys())}. ")
        summary.append("Each framework provides unique insights into different aspects ")
        summary.append("of postural risk and exposure.\n\n")

        story.append(Paragraph(''.join(summary), self.styles['BodyText']))

        # Key findings table
        data = [['Framework', 'Key Finding', 'Status']]

        for fw_name, fw_result in frameworks.items():
            if fw_name == 'HIPE':
                metrics = fw_result.get('metrics', {})
                action_levels = fw_result.get('action_levels', {})

                arm_data = metrics.get('arm_elevation', {})
                arm_60 = list(arm_data.values())[0].get(60, 0) if arm_data else 0

                status = '⚠️ Exceeded' if any(action_levels.values()) else '✓ OK'
                data.append(['HIPE', f"Arm >60°: {arm_60:.1f}%", status])

            elif fw_name == 'RULA':
                metrics = fw_result.get('metrics', {})
                score = metrics.get('mean_score', 0)

                if score > 5:
                    status = '⚠️ High Risk'
                elif score > 3:
                    status = '⚠️ Medium Risk'
                else:
                    status = '✓ Low Risk'

                data.append(['RULA', f"Mean Score: {score:.1f}/7", status])

            elif fw_name == 'REBA':
                metrics = fw_result.get('metrics', {})
                score = metrics.get('mean_score', 0)

                if score > 8:
                    status = '⚠️ High Risk'
                elif score > 4:
                    status = '⚠️ Medium Risk'
                else:
                    status = '✓ Low Risk'

                data.append(['REBA', f"Mean Score: {score:.1f}/15", status])

            elif fw_name == 'RAMP':
                metrics = fw_result.get('metrics', {})
                time_by_risk = fw_result.get('time_by_risk_level', {})
                urgent = time_by_risk.get('urgent_action', 0) * 100

                if urgent > 10:
                    status = '⚠️ Urgent'
                elif urgent > 5:
                    status = '⚠️ Action Needed'
                else:
                    status = '✓ Monitor'

                data.append(['RAMP', f"Urgent: {urgent:.1f}% time", status])

        table = Table(data, colWidths=[1.5 * inch, 3 * inch, 1.5 * inch])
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

    def _create_methodology_section(self, frameworks: List[str]) -> List:
        """Create methodology section."""
        story = []

        story.append(Paragraph("Methodology", self.styles['SectionHeader']))

        text = [
            "This assessment combines multiple ergonomic evaluation frameworks "
            "to provide a comprehensive analysis of postural risk:\n\n"
        ]

        if 'HIPE' in frameworks:
            text.extend([
                "• **HIPE (Research Metrics)**: Measures exposure to arm elevation "
                "(30°,60°,90°), trunk flexion (30°,45°,60°,90°), movement velocity, "
                "and neutral recovery periods. Aligned with Arvidsson et al. (2021).\n"
            ])

        if 'RULA' in frameworks:
            text.extend([
                "• **RULA (Rapid Upper Limb Assessment)**: Evaluates upper body "
                "posture risk on a scale of 1-7. Focuses on neck, trunk, and upper limbs.\n"
            ])

        if 'REBA' in frameworks:
            text.extend([
                "• **REBA (Rapid Entire Body Assessment)**: Assesses whole body "
                "posture risk including legs. Scores range from 1-15 with action levels.\n"
            ])

        if 'RAMP' in frameworks:
            text.extend([
                "• **RAMP (Risk Assessment and Management Process)**: Comprehensive "
                "industrial manual handling assessment with 5-level risk classification.\n"
            ])

        story.append(Paragraph(''.join(text), self.styles['BodyText']))

        return story

    def _create_framework_section(self, fw_name: str, fw_result: Dict) -> List:
        """Create section for a specific framework."""
        story = []

        # Framework header with color
        color = self.colors.get(fw_name.lower(), self.colors['secondary'])
        story.append(Paragraph(
            f"{fw_name} Assessment Results",
            ParagraphStyle(
                name=f'{fw_name}Header',
                parent=self.styles['FrameworkHeader'],
                textColor=color
            )
        ))

        if fw_name == 'HIPE':
            story.extend(self._create_hipe_content(fw_result))
        elif fw_name == 'RULA':
            story.extend(self._create_rula_content(fw_result))
        elif fw_name == 'REBA':
            story.extend(self._create_reba_content(fw_result))
        elif fw_name == 'RAMP':
            story.extend(self._create_ramp_content(fw_result))

        return story

    def _create_hipe_content(self, results: Dict) -> List:
        """Create HIPE-specific content."""
        story = []

        metrics = results.get('metrics', {})
        action_levels = results.get('action_levels', {})

        # Arm elevation table
        arm_data = metrics.get('arm_elevation', {})
        if arm_data:
            story.append(Paragraph("Arm Elevation Exposure", self.styles['SubsectionHeader']))

            data = [['Joint', '>30° (%)', '>60° (%)', '>90° (%)']]
            for joint, thresholds in arm_data.items():
                clean_joint = (joint.replace('_angle', '')
                               .replace('left_', 'L ')
                               .replace('right_', 'R '))
                data.append([
                    clean_joint,
                    f"{thresholds.get(30, 0):.1f}",
                    f"{thresholds.get(60, 0):.1f}",
                    f"{thresholds.get(90, 0):.1f}"
                ])

            table = Table(data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['hipe']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)
            story.append(Spacer(1, 0.2 * inch))

        # Trunk flexion
        trunk_data = metrics.get('trunk_flexion', {})
        if trunk_data:
            story.append(Paragraph("Trunk Flexion Exposure", self.styles['SubsectionHeader']))

            data = [['Threshold', 'Time Above (%)']]
            for thresh in [30, 45, 60, 90]:
                data.append([f">{thresh}°", f"{trunk_data.get(thresh, 0):.1f}%"])

            table = Table(data, colWidths=[2 * inch, 2 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['hipe']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)
            story.append(Spacer(1, 0.2 * inch))

        # Action levels
        exceeded = {k: v for k, v in action_levels.items() if v}
        if exceeded:
            story.append(Paragraph("⚠️ Action Levels Exceeded", self.styles['SubsectionHeader']))

            data = [['Action Level', 'Status']]
            for flag in exceeded.keys():
                if '30_exceeded' in flag:
                    data.append(['Arm >30° (>50% time)', 'EXCEEDED'])
                elif '60_exceeded' in flag:
                    data.append(['Arm >60° (>10% time)', 'EXCEEDED'])
                elif 'trunk_45_exceeded' in flag:
                    data.append(['Trunk >45° (>12.5% time)', 'EXCEEDED'])

            table = Table(data, colWidths=[3 * inch, 1.5 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['danger']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('TEXTCOLOR', (1, 1), (1, -1), self.colors['danger']),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)

        return story

    def _create_rula_content(self, results: Dict) -> List:
        """Create RULA-specific content."""
        story = []

        metrics = results.get('metrics', {})

        # Score summary
        story.append(Paragraph(
            f"Mean RULA Score: {metrics.get('mean_score', 0):.1f}/7",
            self.styles['BodyText']
        ))
        story.append(Spacer(1, 0.1 * inch))

        # Risk categories
        data = [['Risk Category', 'Percentage of Time']]
        data.append(['Acceptable (1-3)', f"{metrics.get('time_acceptable', 0) * 100:.1f}%"])
        data.append(['Investigate (4-5)', f"{metrics.get('time_investigation', 0) * 100:.1f}%"])
        data.append(['Changes Needed (6-7)', f"{metrics.get('time_changes_needed', 0) * 100:.1f}%"])

        table = Table(data, colWidths=[2.5 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['rula']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        story.append(table)

        # Score distribution
        distribution = metrics.get('score_distribution', {})
        if distribution:
            story.append(Spacer(1, 0.2 * inch))
            story.append(Paragraph("Score Distribution", self.styles['SubsectionHeader']))

            data = [['Score', 'Count', 'Percentage']]
            for score in range(1, 8):
                if str(score) in distribution:
                    data.append([
                        str(score),
                        str(distribution[str(score)]['count']),
                        f"{distribution[str(score)]['percentage']:.1f}%"
                    ])

            table = Table(data, colWidths=[1 * inch, 1 * inch, 1.5 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['rula']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)

        return story

    def _create_reba_content(self, results: Dict) -> List:
        """Create REBA-specific content."""
        story = []

        metrics = results.get('metrics', {})
        risk_dist = results.get('risk_distribution', {})

        # Score summary
        story.append(Paragraph(
            f"Mean REBA Score: {metrics.get('mean_score', 0):.1f}/15",
            self.styles['BodyText']
        ))
        story.append(Spacer(1, 0.1 * inch))

        # Risk level distribution
        if risk_dist:
            data = [['Risk Level', 'Percentage of Time']]
            for level in ['negligible', 'low', 'medium', 'high', 'very_high']:
                if level in risk_dist:
                    data.append([
                        level.title(),
                        f"{risk_dist[level].get('percentage', 0):.1f}%"
                    ])

            table = Table(data, colWidths=[2.5 * inch, 2 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['reba']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)

        # Action levels
        action_levels = results.get('action_levels', {})
        if action_levels:
            story.append(Spacer(1, 0.2 * inch))
            story.append(Paragraph("Action Levels", self.styles['SubsectionHeader']))

            data = [['Level', 'Action Required', 'Time (%)']]
            for level, info in action_levels.items():
                data.append([
                    level.replace('_', ' ').title(),
                    info.get('action', ''),
                    f"{info.get('percentage', 0):.1f}%"
                ])

            table = Table(data, colWidths=[1.2 * inch, 2.5 * inch, 1 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['reba']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
            ]))
            story.append(table)

        return story

    def _create_ramp_content(self, results: Dict) -> List:
        """Create RAMP-specific content."""
        story = []

        metrics = results.get('metrics', {})
        time_by_risk = results.get('time_by_risk_level', {})
        score_dist = results.get('score_distribution', {})

        # Score summary
        story.append(Paragraph(
            f"Mean RAMP Score: {metrics.get('mean_score', 0):.1f}/5",
            self.styles['BodyText']
        ))
        story.append(Spacer(1, 0.1 * inch))

        # Time by risk level
        data = [['Risk Level', 'Percentage of Time']]
        risk_levels = ['acceptable', 'low_risk', 'medium_risk', 'high_risk', 'very_high_risk']
        risk_labels = ['Acceptable', 'Low', 'Medium', 'High', 'Very High']

        for level, label in zip(risk_levels, risk_labels):
            data.append([label, f"{time_by_risk.get(level, 0) * 100:.1f}%"])

        table = Table(data, colWidths=[2.5 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['ramp']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        story.append(table)

        # Action required
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            f"Action Required: {time_by_risk.get('action_required', 0) * 100:.1f}% of time",
            self.styles['BodyText']
        ))
        story.append(Paragraph(
            f"Urgent Action: {time_by_risk.get('urgent_action', 0) * 100:.1f}% of time",
            self.styles['BodyText']
        ))

        return story

    def _create_comparison_section(self, frameworks: Dict[str, Any]) -> List:
        """Create cross-framework comparison section."""
        story = []

        story.append(Paragraph("Cross-Framework Comparison", self.styles['SectionHeader']))

        # Comparison table
        data = [['Framework', 'Score', 'Risk Level', 'Action Priority']]

        for fw_name, fw_result in frameworks.items():
            if fw_name == 'HIPE':
                action_levels = fw_result.get('action_levels', {})
                exceeded = sum(1 for v in action_levels.values() if v)
                score = f"{exceeded} exceeded"
                risk = 'High' if exceeded > 0 else 'Low'
                priority = 'IMMEDIATE' if exceeded > 1 else 'Monitor'

            elif fw_name == 'RULA':
                metrics = fw_result.get('metrics', {})
                score = f"{metrics.get('mean_score', 0):.1f}/7"
                if metrics.get('mean_score', 0) > 5:
                    risk = 'High'
                    priority = 'IMMEDIATE'
                elif metrics.get('mean_score', 0) > 3:
                    risk = 'Medium'
                    priority = 'Investigate'
                else:
                    risk = 'Low'
                    priority = 'Monitor'

            elif fw_name == 'REBA':
                metrics = fw_result.get('metrics', {})
                score = f"{metrics.get('mean_score', 0):.1f}/15"
                if metrics.get('mean_score', 0) > 8:
                    risk = 'High'
                    priority = 'IMMEDIATE'
                elif metrics.get('mean_score', 0) > 4:
                    risk = 'Medium'
                    priority = 'Investigate'
                else:
                    risk = 'Low'
                    priority = 'Monitor'

            elif fw_name == 'RAMP':
                metrics = fw_result.get('metrics', {})
                time_by_risk = fw_result.get('time_by_risk_level', {})
                score = f"{metrics.get('mean_score', 0):.1f}/5"
                urgent = time_by_risk.get('urgent_action', 0)
                if urgent > 0.1:
                    risk = 'High'
                    priority = 'IMMEDIATE'
                elif urgent > 0.05:
                    risk = 'Medium'
                    priority = 'Investigate'
                else:
                    risk = 'Low'
                    priority = 'Monitor'

            data.append([fw_name, score, risk, priority])

        table = Table(data, colWidths=[1.2 * inch, 1.5 * inch, 1.2 * inch, 1.5 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))

        story.append(table)

        # Agreement analysis
        story.append(Spacer(1, 0.3 * inch))
        story.append(Paragraph("Framework Agreement Analysis", self.styles['SubsectionHeader']))

        risk_levels = []
        for row in data[1:]:
            risk_levels.append(row[2])

        if len(set(risk_levels)) == 1:
            story.append(Paragraph(
                "✓ All frameworks agree on risk level",
                self.styles['BodyText']
            ))
        else:
            story.append(Paragraph(
                "⚠️ Frameworks show different risk levels - investigate further",
                self.styles['BodyText']
            ))

        return story

    def _create_recommendations_section(self, frameworks: Dict[str, Any]) -> List:
        """Create recommendations section."""
        story = []

        story.append(Paragraph("Recommendations", self.styles['SectionHeader']))

        recommendations = []

        # Collect recommendations from each framework
        for fw_name, fw_result in frameworks.items():
            if fw_name == 'HIPE':
                action_levels = fw_result.get('action_levels', {})
                for flag, exceeded in action_levels.items():
                    if exceeded:
                        if '60_exceeded' in flag:
                            recommendations.append((
                                'IMMEDIATE',
                                'Reduce time with arms >60° (target <10% of workday)'
                            ))
                        elif '30_exceeded' in flag:
                            recommendations.append((
                                'HIGH',
                                'Reduce time with arms >30° (target <50% of workday)'
                            ))
                        elif 'trunk_45_exceeded' in flag:
                            recommendations.append((
                                'HIGH',
                                'Reduce trunk flexion >45° (target <1 hour per day)'
                            ))

            elif fw_name == 'RULA':
                metrics = fw_result.get('metrics', {})
                if metrics.get('mean_score', 0) > 5:
                    recommendations.append((
                        'IMMEDIATE',
                        'Implement upper limb ergonomic interventions - high RULA scores'
                    ))
                elif metrics.get('mean_score', 0) > 3:
                    recommendations.append((
                        'MEDIUM',
                        'Investigate upper limb postures - moderate RULA scores'
                    ))

            elif fw_name == 'REBA':
                metrics = fw_result.get('metrics', {})
                if metrics.get('mean_score', 0) > 8:
                    recommendations.append((
                        'IMMEDIATE',
                        'Implement whole-body ergonomic interventions - high REBA scores'
                    ))

            elif fw_name == 'RAMP':
                time_by_risk = fw_result.get('time_by_risk_level', {})
                if time_by_risk.get('urgent_action', 0) > 0.1:
                    recommendations.append((
                        'IMMEDIATE',
                        'Urgent manual handling interventions required - RAMP indicates urgent action'
                    ))

        # Remove duplicates
        unique_recs = list(set(recommendations))

        # Sort by priority
        priority_order = {'IMMEDIATE': 1, 'HIGH': 2, 'MEDIUM': 3, 'LOW': 4}
        unique_recs.sort(key=lambda x: priority_order.get(x[0], 5))

        # Display recommendations
        for priority, rec in unique_recs:
            color = self.colors['danger'] if priority == 'IMMEDIATE' else \
                self.colors['warning'] if priority == 'HIGH' else \
                    self.colors['secondary']

            story.append(Paragraph(
                f"{priority}: {rec}",
                ParagraphStyle(
                    name='Recommendation',
                    parent=self.styles['BodyText'],
                    textColor=color,
                    leftIndent=20,
                    spaceAfter=12
                )
            ))

        if not recommendations:
            story.append(Paragraph(
                "No specific recommendations - all metrics within acceptable ranges",
                self.styles['BodyText']
            ))

        return story

    def _include_figures(self, figures_dir: str, frameworks: List[str]) -> List:
        """Include figures in the report."""
        story = []

        story.append(Paragraph("Visual Summary", self.styles['SectionHeader']))

        fig_path = Path(figures_dir)

        # Framework-specific figures
        framework_figures = {
            'HIPE': [
                ('hipe_arm_elevation.png', 'Arm Elevation Exposure'),
                ('hipe_trunk_flexion.png', 'Trunk Flexion Exposure'),
                ('hipe_velocity_categories.png', 'Velocity Categories'),
                ('hipe_recovery_metrics.png', 'Neutral Recovery Metrics'),
                ('hipe_action_levels.png', 'Action Level Exceedances')
            ],
            'RULA': [
                ('rula_analysis.png', 'RULA Score Distribution')
            ],
            'REBA': [
                ('reba_analysis.png', 'REBA Risk Distribution')
            ],
            'RAMP': [
                ('ramp_analysis.png', 'RAMP Score Distribution')
            ]
        }

        for fw_name in frameworks:
            if fw_name in framework_figures:
                for filename, caption in framework_figures[fw_name]:
                    img_path = fig_path / filename
                    if img_path.exists():
                        story.append(Spacer(1, 0.2 * inch))
                        story.append(Paragraph(f"{fw_name}: {caption}",
                                               self.styles['SubsectionHeader']))

                        img = Image(str(img_path))
                        img.drawHeight = 3.5 * inch
                        img.drawWidth = 5.5 * inch
                        story.append(img)

        # Shared figures
        shared_figures = [
            ('timeseries_all_joints.png', 'Joint Angles Over Time'),
            ('percentile_analysis.png', 'Angle Percentiles'),
            ('combined_framework_summary.png', 'Combined Framework Summary')
        ]

        for filename, caption in shared_figures:
            img_path = fig_path / filename
            if img_path.exists():
                story.append(Spacer(1, 0.2 * inch))
                story.append(Paragraph(caption, self.styles['SubsectionHeader']))

                img = Image(str(img_path))
                img.drawHeight = 4 * inch
                img.drawWidth = 6 * inch
                story.append(img)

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

            "Hignett S, McAtamney L. (2000). "
            "Rapid Entire Body Assessment (REBA). Appl Ergon. 31(2):201-205.",

            "Kazmierczak K, Mathiassen SE, Forsman M, Winkel J. (2005). "
            "An integrated analysis of ergonomics and time consumption in Swedish "
            "'craft-type' car disassembly. Appl Ergon. 36(3):263-273.",

            "Lewis C, et al. (2024). "
            "Postural workload in older workers across four physically demanding occupations. "
            "Department of Epidemiology and Global Health, Umea University.",

            "Lind CM, Forsman M, Rose LM. (2020). "
            "Development and evaluation of RAMP II - a practitioner's tool for assessing "
            "musculoskeletal disorder risk factors in industrial manual handling. "
            "Ergonomics. 63(4):477-504.",

            "McAtamney L, Corlett EN. (1993). "
            "RULA: a survey method for the investigation of work-related upper limb disorders. "
            "Appl Ergon. 24(2):91-99."
        ]

        for i, ref in enumerate(refs, 1):
            story.append(Paragraph(f"[{i}] {ref}", self.styles['BodyText']))
            story.append(Spacer(1, 0.1 * inch))

        return story