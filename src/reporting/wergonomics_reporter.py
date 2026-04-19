# src/reporting/wergonomics_reporter.py
"""
Wergonomics Industry Report Generator
======================================

Generates industry-focused PDF reports with Wergonomics compliance metrics.
These reports are designed for workplace safety managers and ergonomists.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
from datetime import datetime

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

logger = logging.getLogger(__name__)


class WergonomicsReporter:
    """
    Generates Wergonomics industry compliance reports.
    
    This class creates workplace-ready PDF reports containing action level
    compliance status, risk zone classifications, and practical recommendations.
    
    Example:
        >>> reporter = WergonomicsReporter('output/reports')
        >>> reporter.generate_report(werg_results, 'worker_01')
    """
    
    def __init__(self, output_dir: str):
        """
        Initialize the Wergonomics reporter.
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)
        
        self.logger = logging.getLogger(f"{__name__}.WergonomicsReporter")
        
        # Industry color scheme
        self.colors = {
            'primary': colors.HexColor('#1A5490'),  # Professional blue
            'secondary': colors.HexColor('#2E86AB'),  # Light blue
            'green': colors.HexColor('#27AE60'),  # Safe
            'yellow': colors.HexColor('#F39C12'),  # Caution
            'orange': colors.HexColor('#E67E22'),  # Warning
            'red': colors.HexColor('#C0392B'),  # Critical
            'light': colors.HexColor('#ECF0F1'),
            'white': colors.white,
            'black': colors.black
        }
        
        self.styles = self._create_styles()
        
        logger.info(f"📄 WergonomicsReporter initialized (output: {output_dir})")
    
    def _create_styles(self):
        """Create paragraph styles for the report."""
        styles = getSampleStyleSheet()
        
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
        
        for style_name, style in custom_styles.items():
            if style_name not in styles:
                styles.add(style)
        
        return styles
    
    def generate_report(self,
                        werg_results: Dict[str, Any],
                        subject_id: str,
                        figures_dir: Optional[str] = None) -> str:
        """
        Generate Wergonomics industry compliance report.
        
        Args:
            werg_results: Results from Wergonomics framework
            subject_id: Subject/worker identifier
            figures_dir: Directory containing figures to include
        
        Returns:
            Path to generated PDF report
        """
        logger.info(f"Generating Wergonomics report for {subject_id}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"{subject_id}_wergonomics_report_{timestamp}.pdf"
        
        doc = SimpleDocTemplate(
            str(filename),
            pagesize=A4,
            title=f"Wergonomics Compliance Report - {subject_id}",
            author="AutoPostureCV",
            subject="Workplace Ergonomic Assessment",
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            leftMargin=2 * cm,
            rightMargin=2 * cm
        )
        
        story = []
        
        # Cover page
        story.extend(self._create_cover_page(werg_results, subject_id))
        story.append(PageBreak())
        
        # Executive summary
        story.extend(self._create_executive_summary(werg_results))
        story.append(PageBreak())
        
        # Compliance status
        story.extend(self._create_compliance_section(werg_results))
        story.append(Spacer(1, 0.5 * cm))
        
        # Risk zones
        story.extend(self._create_risk_zones_section(werg_results))
        story.append(PageBreak())
        
        # Detailed metrics
        story.extend(self._create_arm_elevation_section(werg_results))
        story.append(Spacer(1, 0.5 * cm))
        
        story.extend(self._create_trunk_flexion_section(werg_results))
        story.append(Spacer(1, 0.5 * cm))
        
        story.extend(self._create_velocity_section(werg_results))
        story.append(PageBreak())
        
        # Recommendations
        story.extend(self._create_recommendations_section(werg_results))
        story.append(PageBreak())
        
        # Include figures if provided
        if figures_dir:
            story.extend(self._include_figures(figures_dir))
        
        # References
        story.extend(self._create_references_section())
        
        doc.build(story)
        
        logger.info(f"✅ Report generated: {filename}")
        
        return str(filename)
    
    def _create_cover_page(self, results: Dict, subject_id: str) -> List:
        """Create cover page."""
        story = []
        
        story.append(Spacer(1, 2 * inch))
        story.append(Paragraph(
            "Wergonomics Compliance Report",
            self.styles['ReportTitle']
        ))
        story.append(Spacer(1, 0.5 * inch))
        
        story.append(Paragraph(
            "Workplace Ergonomic Assessment",
            ParagraphStyle(
                name='Subtitle',
                parent=self.styles['Normal'],
                fontSize=14,
                textColor=self.colors['secondary'],
                alignment=TA_CENTER
            )
        ))
        
        story.append(Spacer(1, 1.5 * inch))
        
        # Worker info
        metadata = results.get('metadata', {})
        action_levels = results.get('action_levels', {})
        compliant = action_levels.get('compliant', True)
        
        data = [
            ['Worker ID:', subject_id],
            ['Assessment Date:', results.get('timestamp', 'Unknown')[:10]],
            ['Duration:', f"{metadata.get('duration_seconds', 0):.1f} seconds"],
            ['Compliance Status:', '✓ COMPLIANT' if compliant else '⚠️ NON-COMPLIANT']
        ]
        
        table = Table(data, colWidths=[2 * inch, 3 * inch])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('TEXTCOLOR', (1, 3), (1, 3), 
             self.colors['green'] if compliant else self.colors['red']),
        ]))
        
        story.append(table)
        story.append(Spacer(1, 1 * inch))
        
        story.append(Paragraph(
            "Generated by AutoPostureCV - Wergonomics Module",
            self.styles['Footer']
        ))
        
        return story
    
    def _create_executive_summary(self, results: Dict) -> List:
        """Create executive summary section."""
        story = []
        
        story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        
        action_levels = results.get('action_levels', {})
        risk_zones = results.get('risk_zones', {})
        
        # Compliance status
        compliant = action_levels.get('compliant', True)
        violations = action_levels.get('violations', [])
        warnings = action_levels.get('warnings', [])
        
        summary = []
        summary.append("This report presents workplace ergonomic assessment results ")
        summary.append("aligned with Wergonics AB methodology and Arvidsson et al. (2021) ")
        summary.append("action levels for prevention of work-related musculoskeletal disorders.\\n\\n")
        
        if compliant:
            summary.append("✓ <b>COMPLIANT:</b> All action levels within recommended limits.\\n")
        else:
            summary.append(f"⚠️ <b>NON-COMPLIANT:</b> {len(violations)} action level violations detected.\\n")
        
        if warnings:
            summary.append(f"⚠️ <b>WARNINGS:</b> {len(warnings)} metrics approaching limits.\\n")
        
        story.append(Paragraph(''.join(summary), self.styles['BodyText']))
        
        # Risk zone summary
        red_zones = [j for j, z in risk_zones.items() if z == 'red']
        orange_zones = [j for j, z in risk_zones.items() if z == 'orange']
        yellow_zones = [j for j, z in risk_zones.items() if z == 'yellow']
        
        data = [['Risk Level', 'Body Regions', 'Action Required']]
        
        if red_zones:
            data.append(['🔴 Critical', str(len(red_zones)), 'Immediate intervention'])
        if orange_zones:
            data.append(['🟠 Warning', str(len(orange_zones)), 'Plan improvements'])
        if yellow_zones:
            data.append(['🟡 Caution', str(len(yellow_zones)), 'Monitor exposure'])
        
        green_zones = [j for j, z in risk_zones.items() if z == 'green']
        if green_zones:
            data.append(['🟢 Acceptable', str(len(green_zones)), 'No action needed'])
        
        table = Table(data, colWidths=[1.5 * inch, 1.5 * inch, 2.5 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        
        story.append(Spacer(1, 0.3 * inch))
        story.append(table)
        
        return story
    
    def _create_compliance_section(self, results: Dict) -> List:
        """Create compliance status section."""
        story = []
        
        story.append(Paragraph("Action Level Compliance", self.styles['SectionHeader']))
        
        action_levels = results.get('action_levels', {})
        violations = action_levels.get('violations', [])
        warnings = action_levels.get('warnings', [])
        
        if not violations and not warnings:
            story.append(Paragraph(
                "✓ <b>ALL COMPLIANT:</b> All metrics within recommended action levels.",
                self.styles['BodyText']
            ))
            return story
        
        # Violations table
        if violations:
            story.append(Paragraph("Violations:", self.styles['SubsectionHeader']))
            
            data = [['Metric', 'Status', 'Action Required']]
            for violation in violations:
                # Wrap long metric names
                metric_name = violation.replace('_', ' ').title()
                data.append([Paragraph(metric_name, self.styles['BodyText']), 
                            '⚠️ EXCEEDED', 
                            'Immediate action'])
            
            table = Table(data, colWidths=[2.8 * inch, 1.5 * inch, 1.7 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['red']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
                ('TEXTCOLOR', (1, 1), (1, -1), self.colors['red']),
            ]))
            
            story.append(table)
            story.append(Spacer(1, 0.3 * inch))
        
        # Warnings table
        if warnings:
            story.append(Paragraph("Warnings (Approaching Limits):", self.styles['SubsectionHeader']))
            
            data = [['Metric', 'Status', 'Action Required']]
            for warning in warnings:
                # Wrap long metric names
                metric_name = warning.replace('_', ' ').title()
                data.append([Paragraph(metric_name, self.styles['BodyText']),
                            '⚠️ APPROACHING', 
                            'Monitor closely'])
            
            table = Table(data, colWidths=[2.8 * inch, 1.5 * inch, 1.7 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['orange']),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
                ('TEXTCOLOR', (1, 1), (1, -1), self.colors['orange']),
            ]))
            
            story.append(table)
        
        return story
    
    def _create_risk_zones_section(self, results: Dict) -> List:
        """Create risk zones section."""
        story = []
        
        story.append(Paragraph("Risk Zone Classification", self.styles['SectionHeader']))
        
        risk_zones = results.get('risk_zones', {})
        
        if not risk_zones:
            story.append(Paragraph("No risk zone data available", self.styles['BodyText']))
            return story
        
        # Group by risk level
        zones_by_level = {
            'red': [],
            'orange': [],
            'yellow': [],
            'green': []
        }
        
        for joint, zone in risk_zones.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))
            zones_by_level[zone].append(clean_joint)
        
        # Create table
        data = [['Risk Level', 'Body Regions', 'Count']]
        
        risk_info = {
            'red': ('🔴 Critical', self.colors['red']),
            'orange': ('🟠 Warning', self.colors['orange']),
            'yellow': ('🟡 Caution', self.colors['yellow']),
            'green': ('🟢 Acceptable', self.colors['green'])
        }
        
        for level, (label, color) in risk_info.items():
            joints = zones_by_level[level]
            if joints:
                # Wrap long joint lists
                joints_text = ', '.join(joints)
                data.append([
                    label,
                    Paragraph(joints_text, self.styles['BodyText']),
                    str(len(joints))
                ])
        
        table = Table(data, colWidths=[1.5 * inch, 3.8 * inch, 0.7 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('ALIGN', (2, 0), (2, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        
        story.append(table)
        
        return story
    
    def _create_arm_elevation_section(self, results: Dict) -> List:
        """Create arm elevation section."""
        story = []
        
        story.append(Paragraph("Arm Elevation Exposure", self.styles['SectionHeader']))
        
        metrics = results.get('metrics', {})
        arm_data = metrics.get('arm_elevation', {})
        
        if not arm_data:
            story.append(Paragraph("No arm elevation data available", self.styles['BodyText']))
            return story
        
        data = [['Joint', '>30° (%)', '>60° (%)', '>90° (%)', 'Risk']]
        
        for joint, thresholds in arm_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))
            
            # Determine risk
            if thresholds.get(60, 0) > 10:
                risk = '🔴 Critical'
            elif thresholds.get(30, 0) > 50:
                risk = '🟠 Warning'
            elif thresholds.get(30, 0) > 40:
                risk = '🟡 Caution'
            else:
                risk = '🟢 OK'
            
            data.append([
                clean_joint,
                f"{thresholds.get(30, 0):.1f}",
                f"{thresholds.get(60, 0):.1f}",
                f"{thresholds.get(90, 0):.1f}",
                risk
            ])
        
        table = Table(data, colWidths=[1.8 * inch, 1 * inch, 1 * inch, 1 * inch, 1.2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        
        story.append(table)
        
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Action levels: >30° for >50% time, >60° for >10% time (Arvidsson et al. 2021)",
            self.styles['Caption']
        ))
        
        return story
    
    def _create_trunk_flexion_section(self, results: Dict) -> List:
        """Create trunk flexion section."""
        story = []
        
        story.append(Paragraph("Trunk Flexion Exposure", self.styles['SectionHeader']))
        
        metrics = results.get('metrics', {})
        trunk_data = metrics.get('trunk_flexion', {})
        
        if not trunk_data:
            story.append(Paragraph("No trunk flexion data available", self.styles['BodyText']))
            return story
        
        data = [['Threshold', 'Time Above (%)', 'Status']]
        
        for thresh in [30, 45, 60, 90]:
            value = trunk_data.get(thresh, 0)
            
            if thresh == 45 and value > 12.5:
                status = '🔴 Critical'
            elif thresh == 45 and value > 10:
                status = '🟠 Warning'
            else:
                status = '🟢 OK'
            
            data.append([f">{thresh}°", f"{value:.1f}%", status])
        
        table = Table(data, colWidths=[2 * inch, 2 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), self.colors['white']),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, self.colors['light']),
        ]))
        
        story.append(table)
        
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(
            "Action level: >45° for >12.5% time (≥1 hour/day) (Lind et al. 2020)",
            self.styles['Caption']
        ))
        
        return story
    
    def _create_velocity_section(self, results: Dict) -> List:
        """Create velocity section."""
        story = []
        
        story.append(Paragraph("Movement Velocity", self.styles['SectionHeader']))
        
        metrics = results.get('metrics', {})
        vel_data = metrics.get('velocity_categories', {})
        
        if not vel_data:
            story.append(Paragraph("No velocity data available", self.styles['BodyText']))
            return story
        
        data = [['Joint', 'Low (%)', 'Medium (%)', 'High (%)', 'Pattern']]
        
        for joint, categories in vel_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'Left ')
                           .replace('right_', 'Right ')
                           .replace('shoulder_abduction', 'Shoulder'))
            
            high = categories.get('high', 0)
            if high > 30:
                pattern = '⚠️ Fast/Jerky'
            elif high > 15:
                pattern = 'Moderate'
            else:
                pattern = '✓ Smooth'
            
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
        ]))
        
        story.append(table)
        
        return story
    
    def _create_recommendations_section(self, results: Dict) -> List:
        """Create recommendations section."""
        story = []
        
        story.append(Paragraph("Recommended Actions", self.styles['SectionHeader']))
        
        recommendations = results.get('recommendations', [])
        
        if not recommendations:
            story.append(Paragraph(
                "No specific recommendations - continue monitoring.",
                self.styles['BodyText']
            ))
            return story
        
        for i, rec in enumerate(recommendations, 1):
            story.append(Paragraph(f"{i}. {rec}", self.styles['BodyText']))
            story.append(Spacer(1, 0.1 * inch))
        
        return story
    
    def _include_figures(self, figures_dir: str) -> List:
        """Include figures in the report."""
        story = []
        
        story.append(Paragraph("Visual Summary", self.styles['SectionHeader']))
        
        fig_path = Path(figures_dir)
        
        figures = [
            ('wergonomics_compliance.png', 'Compliance Status'),
            ('wergonomics_risk_zones.png', 'Risk Zone Heatmap'),
            ('wergonomics_arm_elevation.png', 'Arm Elevation'),
            ('wergonomics_trunk_flexion.png', 'Trunk Flexion')
        ]
        
        for filename, caption in figures:
            img_path = fig_path / filename
            if img_path.exists():
                story.append(Spacer(1, 0.2 * inch))
                story.append(Paragraph(caption, self.styles['SubsectionHeader']))
                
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
            
            "Lind CM, Forsman M, Rose LM. (2020). "
            "Development and evaluation of RAMP II - a practitioner's tool for assessing "
            "musculoskeletal disorder risk factors in industrial manual handling. "
            "Ergonomics. 63(4):477-504.",
            
            "Wergonics AB. (2024). "
            "Wergonics Platform - IMU-based ergonomic assessment system. "
            "https://www.wergonics.com"
        ]
        
        for i, ref in enumerate(refs, 1):
            story.append(Paragraph(f"[{i}] {ref}", self.styles['BodyText']))
            story.append(Spacer(1, 0.1 * inch))
        
        return story
