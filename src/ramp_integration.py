"""
RAMP (Risk Assessment and Management Process) Integration Module.
Provides RAMP-compliant reporting and stakeholder-friendly outputs.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import json
import logging
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether
)
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.widgets.grids import Grid

from .utils import setup_logging
from .constants import RAMP_RISK_MATRIX, RAMP_THRESHOLDS

logger = setup_logging()


class RAMPReporter:
    """
    Generates RAMP-compliant reports for stakeholder communication.

    RAMP (Risk Assessment and Management Process) provides a standardized
    way to communicate ergonomic risks to stakeholders with clear:
    - Risk levels (1-5 with color coding)
    - Action priorities
    - Visual summaries
    - Recommendations
    """

    def __init__(self, config: Dict):
        """
        Initialize the RAMP reporter.

        Args:
            config: Configuration dictionary with RAMP settings
        """
        self.config = config
        ramp_config = config.get('ramp', {})

        self.risk_matrix = RAMP_RISK_MATRIX

        # Convert color strings to ReportLab color objects
        self.risk_colors = {
            'level_1': colors.HexColor('#27AE60'),  # Green
            'level_2': colors.HexColor('#F1C40F'),  # Yellow
            'level_3': colors.HexColor('#F39C12'),  # Orange
            'level_4': colors.HexColor('#E67E22'),  # Dark Orange
            'level_5': colors.HexColor('#C0392B')   # Dark Red
        }

        # Override with config if provided
        config_colors = ramp_config.get('risk_colors', {})
        for level, color_name in config_colors.items():
            if level in self.risk_colors:
                # Convert color name to HexColor
                color_map = {
                    'green': '#27AE60',
                    'yellow': '#F1C40F',
                    'orange': '#F39C12',
                    'red': '#E67E22',
                    'darkred': '#C0392B'
                }
                hex_color = color_map.get(color_name.lower(), '#F39C12')
                self.risk_colors[level] = colors.HexColor(hex_color)

        self.enable_duration_modifier = ramp_config.get('enable_duration_modifier', True)
        self.enable_frequency_modifier = ramp_config.get('enable_frequency_modifier', True)

        logger.info("RAMPReporter initialized")

    def generate_ramp_report(self, results: Dict, angles_df: Optional[pd.DataFrame] = None,
                            output_path: str = './reports', filename: Optional[str] = None) -> str:
        """
        Generate a RAMP-compliant report.

        Args:
            results: Analysis results from ErgonomicAnalyzer
            angles_df: Optional angle data for additional analysis
            output_path: Directory to save the report
            filename: Custom filename (auto-generated if None)

        Returns:
            Path to generated report
        """
        os.makedirs(output_path, exist_ok=True)

        # Generate filename
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"RAMP_report_{timestamp}.pdf"
        elif not filename.endswith('.pdf'):
            filename += '.pdf'

        filepath = os.path.join(output_path, filename)

        # Create PDF document
        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            title="RAMP Ergonomic Assessment Report",
            author="AutoPostureCV System",
            subject="RAMP Risk Assessment",
            topMargin=2*cm,
            bottomMargin=2*cm,
            leftMargin=2*cm,
            rightMargin=2*cm
        )

        # Build story (content)
        story = []

        # Cover page
        story.extend(self._create_cover_page(results))
        story.append(PageBreak())

        # Executive summary
        story.extend(self._create_executive_summary(results))
        story.append(PageBreak())

        # Risk overview
        story.extend(self._create_risk_overview(results))
        story.append(PageBreak())

        # Body part analysis
        story.extend(self._create_body_part_analysis(results))
        story.append(PageBreak())

        # Time-based analysis
        if 'ramp_analysis' in results:
            story.extend(self._create_time_analysis(results['ramp_analysis']))
            story.append(PageBreak())

        # Recommendations
        if 'recommendations' in results:
            story.extend(self._create_recommendations(results['recommendations']))
            story.append(PageBreak())

        # Appendices
        story.extend(self._create_appendices(results))

        # Build PDF
        doc.build(story)

        logger.info(f"RAMP report generated: {filepath}")
        return filepath

    def _create_cover_page(self, results: Dict) -> List:
        """
        Create RAMP cover page.

        Args:
            results: Analysis results

        Returns:
            List of flowables
        """
        story = []

        # Title
        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(
            "RAMP Risk Assessment Report",
            ParagraphStyle(
                'RAMPTitle',
                fontSize=24,
                textColor=colors.HexColor('#2C3E50'),
                alignment=TA_CENTER,
                spaceAfter=30
            )
        ))
        story.append(Spacer(1, 0.5 * inch))

        # Subtitle
        story.append(Paragraph(
            "Risk Assessment and Management Process",
            ParagraphStyle(
                'RAMPSubtitle',
                fontSize=16,
                textColor=colors.HexColor('#3498DB'),
                alignment=TA_CENTER,
                spaceAfter=40
            )
        ))

        # Report metadata
        story.append(Spacer(1, 1 * inch))

        if 'metadata' in results:
            meta = results['metadata']

            # Get analysis date from timestamp or use current date
            analysis_timestamp = meta.get('analysis_timestamp', '')
            if analysis_timestamp:
                try:
                    from datetime import datetime
                    analysis_date = datetime.fromisoformat(analysis_timestamp).strftime('%B %d, %Y')
                except:
                    analysis_date = datetime.now().strftime('%B %d, %Y')
            else:
                analysis_date = datetime.now().strftime('%B %d, %Y')

            # Get joints analyzed count
            analyzed_joints = meta.get('analyzed_joints', [])
            num_joints = len(analyzed_joints)

            # Format joints list for display (first 5 only)
            joints_display = ', '.join(analyzed_joints[:5])
            if len(analyzed_joints) > 5:
                joints_display += f" and {len(analyzed_joints) - 5} more"

            data = [
                ['Report Date:', datetime.now().strftime('%B %d, %Y')],
                ['Analysis Date:', analysis_date],
                ['Duration Analyzed:', f"{meta.get('duration_seconds', 0):.1f} seconds " +
                 f"({meta.get('duration_seconds', 0) / 60:.1f} minutes)"],
                ['Frames Analyzed:', str(meta.get('num_frames', 0))],
                ['Joints Analyzed:', f"{num_joints} ({joints_display})"]
            ]

            table = Table(data, colWidths=[2 * inch, 4 * inch])
            table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 11),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
                ('ALIGN', (1, 0), (1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))

            story.append(table)
        else:
            # Fallback if no metadata
            data = [
                ['Report Date:', datetime.now().strftime('%B %d, %Y')],
                ['Analysis Date:', datetime.now().strftime('%B %d, %Y')],
                ['Duration Analyzed:', 'N/A'],
                ['Frames Analyzed:', 'N/A'],
                ['Joints Analyzed:', 'N/A']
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

        # Overall RAMP score
        if 'ramp_analysis' in results:
            story.append(Spacer(1, 1 * inch))
            story.append(Paragraph(
                "Overall RAMP Score",
                ParagraphStyle(
                    'RAMPScoreTitle',
                    fontSize=14,
                    textColor=colors.HexColor('#2C3E50'),
                    alignment=TA_CENTER
                )
            ))

            ramp = results['ramp_analysis']
            mean_score = ramp.get('mean_score', 0)
            risk_info = self._get_risk_info(mean_score)

            story.append(Spacer(1, 0.2 * inch))
            story.append(Paragraph(
                f"<b>{mean_score:.1f} / 5 - {risk_info['name']}</b>",
                ParagraphStyle(
                    'RAMPScore',
                    fontSize=20,
                    textColor=risk_info['color'],
                    alignment=TA_CENTER
                )
            ))

        return story

    def _create_executive_summary(self, results: Dict) -> List:
        """
        Create executive summary section.

        Args:
            results: Analysis results

        Returns:
            List of flowables
        """
        story = []

        story.append(Paragraph(
            "Executive Summary",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        # Summary text
        summary_text = self._generate_summary_text(results)
        story.append(Paragraph(summary_text, ParagraphStyle(
            'Normal',
            fontSize=11,
            leading=14,
            spaceAfter=12
        )))

        # Key findings table
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']

            data = [['Risk Level', 'Time Spent', 'Action Priority']]

            time_by_risk = ramp.get('time_by_risk_level', {})
            for level, info in self.risk_matrix.items():
                level_name = info['name']
                level_key = level_name.lower().replace(' ', '_')
                time_pct = time_by_risk.get(level_key, 0) * 100

                # Determine action priority
                if info['score'] >= 4:
                    action = "IMMEDIATE"
                elif info['score'] == 3:
                    action = "HIGH"
                elif info['score'] == 2:
                    action = "MEDIUM"
                else:
                    action = "LOW"

                data.append([level_name, f"{time_pct:.1f}%", action])

            table = Table(data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2C3E50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
            ]))

            # Color-code risk levels - FIXED: No .upper() on color objects
            for i, row in enumerate(data[1:], start=1):
                risk_name = row[0].lower()
                for level, info in self.risk_matrix.items():
                    if info['name'].lower() in risk_name:
                        color = self.risk_colors.get(level, colors.HexColor('#7F8C8D'))
                        table.setStyle(TableStyle([
                            ('TEXTCOLOR', (0, i), (0, i), color)
                        ]))
                        break

            story.append(Spacer(1, 0.2*inch))
            story.append(table)

        return story

    def _create_risk_overview(self, results: Dict) -> List:
        """
        Create risk overview section with visualizations.

        Args:
            results: Analysis results

        Returns:
            List of flowables
        """
        story = []

        story.append(Paragraph(
            "Risk Overview",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        if 'ramp_analysis' not in results:
            story.append(Paragraph("No RAMP data available", ParagraphStyle(
                'Normal', fontSize=11
            )))
            return story

        ramp = results['ramp_analysis']

        # Create risk distribution chart
        story.append(Paragraph(
            "Risk Distribution",
            ParagraphStyle(
                'Heading2',
                fontSize=14,
                textColor=colors.HexColor('#3498DB'),
                spaceAfter=8
            )
        ))

        # Create bar chart - SIMPLIFIED VERSION
        drawing = Drawing(400, 250)
        bc = VerticalBarChart()
        bc.x = 50
        bc.y = 60
        bc.width = 300
        bc.height = 150
        bc.data = [[]]
        bc.categoryAxis.categoryNames = []
        bc.barSpacing = 5
        bc.valueAxis.valueMin = 0
        bc.valueAxis.valueMax = 100
        bc.valueAxis.labelTextFormat = '%d%%'

        time_by_risk = ramp.get('time_by_risk_level', {})

        # Collect data
        data_values = []
        category_names = []

        for level, info in self.risk_matrix.items():
            level_key = info['name'].lower().replace(' ', '_')
            value = time_by_risk.get(level_key, 0) * 100
            data_values.append(value)
            category_names.append(info['name'])

        bc.data = [data_values]
        bc.categoryAxis.categoryNames = category_names

        # Set a single color for all bars
        bc.bars.fillColor = colors.HexColor('#3498DB')
        bc.bars.strokeColor = colors.HexColor('#2C3E50')
        bc.bars.strokeWidth = 1

        drawing.add(bc)

        # Add color legend
        legend_y = 30
        legend_x = 50
        legend_spacing = 15

        for level, info in self.risk_matrix.items():
            color = self.risk_colors.get(level, colors.HexColor('#3498DB'))

            # Draw color square
            from reportlab.graphics.shapes import Rect, String
            drawing.add(Rect(legend_x, legend_y, 10, 10, fillColor=color, strokeColor=colors.HexColor('#2C3E50')))
            drawing.add(String(legend_x + 15, legend_y + 2, info['name'],
                               fontSize=8, textColor=colors.HexColor('#2C3E50')))
            legend_x += 80

        story.append(drawing)

        # Action required summary
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Action Required Summary",
            ParagraphStyle(
                'Heading2',
                fontSize=14,
                textColor=colors.HexColor('#3498DB'),
                spaceAfter=8
            )
        ))

        action_required = time_by_risk.get('action_required', 0) * 100
        urgent_action = time_by_risk.get('urgent_action', 0) * 100

        data = [
            ['Metric', 'Value', 'Interpretation'],
            ['Time Requiring Action (Score ≥3)', f"{action_required:.1f}%",
             'HIGH' if action_required > 30 else 'MODERATE' if action_required > 15 else 'LOW'],
            ['Time Requiring Urgent Action (Score ≥4)', f"{urgent_action:.1f}%",
             'CRITICAL' if urgent_action > 10 else 'SERIOUS' if urgent_action > 5 else 'MODERATE']
        ]

        table = Table(data, colWidths=[2 * inch, 1.5 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2C3E50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
        ]))

        story.append(table)

        return story

    def _create_body_part_analysis(self, results: Dict) -> List:
        """
        Create detailed body part analysis section.

        Args:
            results: Analysis results

        Returns:
            List of flowables
        """
        story = []

        story.append(Paragraph(
            "Body Part Analysis",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        if 'ramp_analysis' not in results or 'detailed_scores' not in results['ramp_analysis']:
            story.append(Paragraph("No detailed RAMP data available", ParagraphStyle(
                'Normal', fontSize=11
            )))
            return story

        ramp = results['ramp_analysis']
        detailed = ramp.get('detailed_scores', [])

        if not detailed:
            return story

        # Average scores by body part
        body_parts = {
            'Neck': [],
            'Trunk': [],
            'Left Arm': [],
            'Right Arm': [],
            'Left Leg': [],
            'Right Leg': []
        }

        for frame in detailed:
            body_parts['Neck'].append(frame.get('neck_score', 1))
            body_parts['Trunk'].append(frame.get('trunk_score', 1))
            body_parts['Left Arm'].append(frame.get('left_arm_score', 1))
            body_parts['Right Arm'].append(frame.get('right_arm_score', 1))
            body_parts['Left Leg'].append(frame.get('left_leg_score', 1))
            body_parts['Right Leg'].append(frame.get('right_leg_score', 1))

        # Calculate averages
        data = [['Body Part', 'Mean Score', 'Risk Level', 'Peak Score']]

        for part, scores in body_parts.items():
            if scores:
                mean_score = np.mean(scores)
                peak_score = np.max(scores)
                risk_info = self._get_risk_info(mean_score)

                data.append([
                    part,
                    f"{mean_score:.2f}/5",
                    risk_info['name'],
                    f"{peak_score:.0f}/5"
                ])

        table = Table(data, colWidths=[1.5*inch, 1*inch, 1.5*inch, 1*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2C3E50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
        ]))

        # Color-code risk levels - FIXED: No .upper() on color objects
        for i, row in enumerate(data[1:], start=1):
            risk_text = row[2].lower()
            for level, info in self.risk_matrix.items():
                if info['name'].lower() in risk_text:
                    color = self.risk_colors.get(level, colors.HexColor('#7F8C8D'))
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (2, i), (2, i), color)
                    ]))
                    break

        story.append(table)

        return story

    def _create_time_analysis(self, ramp_results: Dict) -> List:
        """
        Create time-based analysis section.

        Args:
            ramp_results: RAMP analysis results

        Returns:
            List of flowables
        """
        story = []

        story.append(Paragraph(
            "Time-Based Analysis",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        # Time by risk level
        time_by_risk = ramp_results.get('time_by_risk_level', {})

        data = [['Risk Level', 'Percentage of Time', 'Cumulative']]
        cumulative = 0

        for level, info in self.risk_matrix.items():
            level_key = info['name'].lower().replace(' ', '_')
            pct = time_by_risk.get(level_key, 0) * 100
            cumulative += pct

            data.append([
                f"{info['name']} (Level {info['score']})",
                f"{pct:.1f}%",
                f"{cumulative:.1f}%"
            ])

        table = Table(data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2C3E50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
        ]))

        # Color-code risk levels - FIXED: No .upper() on color objects
        for i, row in enumerate(data[1:], start=1):
            level_name = row[0].split('(')[0].strip()
            for level, info in self.risk_matrix.items():
                if info['name'] == level_name:
                    color = self.risk_colors.get(level, colors.HexColor('#7F8C8D'))
                    table.setStyle(TableStyle([
                        ('TEXTCOLOR', (0, i), (0, i), color)
                    ]))
                    break

        story.append(table)

        return story

    def _create_recommendations(self, recommendations: List[str]) -> List:
        """
        Create recommendations section.

        Args:
            recommendations: List of recommendation strings

        Returns:
            List of flowables
        """
        story = []

        story.append(Paragraph(
            "RAMP Recommendations",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        # Group recommendations by priority
        priority_groups = {
            'IMMEDIATE': [],
            'URGENT': [],
            'HIGH': [],
            'MEDIUM': [],
            'LOW': []
        }

        for rec in recommendations:
            if 'IMMEDIATE' in rec.upper():
                priority_groups['IMMEDIATE'].append(rec)
            elif 'URGENT' in rec.upper():
                priority_groups['URGENT'].append(rec)
            elif 'HIGH' in rec.upper():
                priority_groups['HIGH'].append(rec)
            elif 'MEDIUM' in rec.upper() or 'MODERATE' in rec.upper():
                priority_groups['MEDIUM'].append(rec)
            else:
                priority_groups['LOW'].append(rec)

        # Display by priority
        priority_order = ['IMMEDIATE', 'URGENT', 'HIGH', 'MEDIUM', 'LOW']
        priority_colors = {
            'IMMEDIATE': colors.HexColor('#C0392B'),  # Dark red
            'URGENT': colors.HexColor('#E67E22'),     # Orange
            'HIGH': colors.HexColor('#F39C12'),       # Orange-yellow
            'MEDIUM': colors.HexColor('#3498DB'),     # Blue
            'LOW': colors.HexColor('#27AE60')         # Green
        }

        for priority in priority_order:
            if priority_groups[priority]:
                story.append(Spacer(1, 0.1*inch))
                story.append(Paragraph(
                    f"{priority} PRIORITY",
                    ParagraphStyle(
                        'PriorityHeading',
                        fontSize=14,
                        textColor=priority_colors[priority],
                        spaceAfter=6
                    )
                ))

                for i, rec in enumerate(priority_groups[priority][:3], 1):
                    # Clean up recommendation
                    clean_rec = rec
                    for prefix in ['IMMEDIATE ACTION: ', 'URGENT INTERVENTION REQUIRED: ',
                                  'HIGH RISK: ', 'MEDIUM RISK: ']:
                        if clean_rec.startswith(prefix):
                            clean_rec = clean_rec[len(prefix):]
                            break

                    story.append(Paragraph(
                        f"{i}. {clean_rec}",
                        ParagraphStyle('Normal', fontSize=10, leftIndent=20)
                    ))

        return story

    def _create_appendices(self, results: Dict) -> List:
        """
        Create appendices with detailed data.

        Args:
            results: Complete analysis results

        Returns:
            List of flowables
        """
        story = []

        story.append(PageBreak())
        story.append(Paragraph(
            "Appendices",
            ParagraphStyle(
                'Heading1',
                fontSize=18,
                textColor=colors.HexColor('#2C3E50'),
                spaceAfter=12
            )
        ))

        # Appendix A: RAMP Score Distribution
        story.append(Paragraph(
            "Appendix A: RAMP Score Distribution",
            ParagraphStyle(
                'Heading2',
                fontSize=14,
                textColor=colors.HexColor('#3498DB'),
                spaceAfter=8
            )
        ))

        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            score_dist = ramp.get('score_distribution', {})

            data = [['Score', 'Count', 'Percentage', 'Risk Level']]

            for level, info in score_dist.items():
                data.append([
                    str(info['score']),
                    str(info['count']),
                    f"{info['percentage']:.1f}%",
                    info['name']
                ])

            table = Table(data, colWidths=[1*inch, 1*inch, 1.5*inch, 2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2C3E50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
            ]))

            story.append(table)

        # Appendix B: RAMP Methodology
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph(
            "Appendix B: RAMP Methodology",
            ParagraphStyle(
                'Heading2',
                fontSize=14,
                textColor=colors.HexColor('#3498DB'),
                spaceAfter=8
            )
        ))

        methodology_text = """
        RAMP (Risk Assessment and Management Process) uses a 5-level risk classification:
        
        Level 1 (Green): Acceptable - No action required, continue monitoring
        Level 2 (Yellow): Low Risk - Monitor and consider improvements
        Level 3 (Orange): Medium Risk - Investigate and plan interventions
        Level 4 (Red): High Risk - Implement changes soon
        Level 5 (Dark Red): Very High Risk - Immediate action required
        
        Scores are calculated based on:
        • Joint angles and postures
        • Duration of exposure
        • Frequency of movements
        • Combined risk factors
        """

        story.append(Paragraph(methodology_text, ParagraphStyle(
            'Normal', fontSize=10, leading=14
        )))

        return story

    def _generate_summary_text(self, results: Dict) -> str:
        """
        Generate executive summary text.

        Args:
            results: Analysis results

        Returns:
            Summary text
        """
        text = "This RAMP assessment evaluated ergonomic risk factors "

        if 'metadata' in results:
            meta = results['metadata']
            text += f"over {meta.get('duration_seconds', 0):.1f} seconds "
            text += f"of activity, analyzing {len(meta.get('analyzed_joints', []))} joints. "

        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            mean_score = ramp.get('mean_score', 0)
            risk_info = self._get_risk_info(mean_score)

            text += f"The overall RAMP score is {mean_score:.1f}/5, "
            text += f"indicating {risk_info['name'].lower()} risk level. "

            time_by_risk = ramp.get('time_by_risk_level', {})
            urgent = time_by_risk.get('urgent_action', 0) * 100

            if urgent > 10:
                text += f"Critical: {urgent:.1f}% of time spent in high-risk postures "
                text += "requiring immediate intervention."
            elif urgent > 5:
                text += f"Significant: {urgent:.1f}% of time spent in high-risk postures "
                text += "requiring prompt attention."
            else:
                text += "Risk levels are within acceptable ranges with ongoing monitoring recommended."

        return text

    def _get_risk_info(self, score: float) -> Dict:
        """
        Get risk level information for a score.

        Args:
            score: RAMP score (1-5)

        Returns:
            Risk level dictionary with color as ReportLab color object
        """
        score_int = int(round(score))
        level_key = f'level_{score_int}'

        if level_key in self.risk_matrix:
            info = self.risk_matrix[level_key].copy()
            # Use the pre-converted color object
            info['color'] = self.risk_colors.get(level_key, colors.HexColor('#F39C12'))
            return info

        return {
            'name': 'Unknown',
            'score': score_int,
            'color': colors.HexColor('#F39C12')
        }

    def export_ramp_json(self, results: Dict, output_path: str) -> str:
        """
        Export RAMP results as JSON for integration with other systems.

        Args:
            results: Analysis results
            output_path: Directory to save JSON file

        Returns:
            Path to JSON file
        """
        os.makedirs(output_path, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ramp_results_{timestamp}.json"
        filepath = os.path.join(output_path, filename)

        # Extract RAMP-specific data
        ramp_data = {
            'assessment_date': datetime.now().isoformat(),
            'ramp_scores': {},
            'risk_distribution': {},
            'recommendations': []
        }

        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            ramp_data['ramp_scores'] = {
                'mean_score': ramp.get('mean_score', 0),
                'max_score': ramp.get('max_score', 0),
                'p95_score': ramp.get('p95_score', 0)
            }
            ramp_data['risk_distribution'] = ramp.get('time_by_risk_level', {})

        if 'recommendations' in results:
            ramp_data['recommendations'] = results['recommendations']

        with open(filepath, 'w') as f:
            json.dump(ramp_data, f, indent=2)

        logger.info(f"RAMP JSON exported to {filepath}")
        return filepath