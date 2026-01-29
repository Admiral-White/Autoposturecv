"""
RAMP (Risk Assessment and Management Process) Integration Module
Extracts guidelines from RAMP PDFs and generates compliant reports
"""

import PyPDF2
import re
from typing import Dict, List, Tuple
from pathlib import Path
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from .utils import setup_logging
import json

logger = setup_logging()


class RAMPExtractor:
    """Extract RAMP guidelines from PDF documents"""
    
    def __init__(self, ramp1_path: str, ramp2_path: str):
        self.ramp1_path = Path(ramp1_path)
        self.ramp2_path = Path(ramp2_path)
        self.guidelines = {}
        
    def extract_ramp_guidelines(self) -> Dict:
        """Extract key guidelines from RAMP PDFs"""
        guidelines = {
            'ramp1': self._extract_from_pdf(self.ramp1_path),
            'ramp2': self._extract_from_pdf(self.ramp2_path),
            'risk_levels': self._define_risk_levels(),
            'action_levels': self._define_action_levels(),
            'color_codes': self._define_color_codes()
        }
        
        self.guidelines = guidelines
        return guidelines
    
    def _extract_from_pdf(self, pdf_path: Path) -> Dict:
        """Extract text and structure from RAMP PDF"""
        if not pdf_path.exists():
            logger.warning(f"RAMP PDF not found: {pdf_path}")
            return {}
        
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()
                
                return {
                    'full_text': text,
                    'page_count': len(reader.pages),
                    'extracted': True
                }
        except Exception as e:
            logger.error(f"Failed to extract from {pdf_path}: {e}")
            return {'extracted': False, 'error': str(e)}
    
    def _define_risk_levels(self) -> Dict:
        """Define RAMP risk levels based on standard guidelines"""
        return {
            'level_1': {
                'name': 'Acceptable',
                'score_range': (1, 2),
                'color': colors.green,
                'action': 'No action required',
                'description': 'Posture is acceptable if not maintained for long periods'
            },
            'level_2': {
                'name': 'Low Risk',
                'score_range': (3, 4),
                'color': colors.yellow,
                'action': 'Further investigation, change may be needed',
                'description': 'Posture should be monitored and improved if possible'
            },
            'level_3': {
                'name': 'Medium Risk',
                'score_range': (5, 6),
                'color': colors.orange,
                'action': 'Investigation and changes required soon',
                'description': 'Posture requires attention and modification'
            },
            'level_4': {
                'name': 'High Risk',
                'score_range': (7, 10),
                'color': colors.red,
                'action': 'Investigate and implement change immediately',
                'description': 'Posture is unacceptable and must be changed'
            },
            'level_5': {
                'name': 'Very High Risk',
                'score_range': (11, 15),
                'color': colors.darkred,
                'action': 'Implement change now',
                'description': 'Posture poses severe risk and requires urgent intervention'
            }
        }
    
    def _define_action_levels(self) -> Dict:
        """Define RAMP action levels"""
        return {
            'action_0': 'No action required',
            'action_1': 'Change may be needed',
            'action_2': 'Further investigation and change soon',
            'action_3': 'Investigate and implement change',
            'action_4': 'Implement change immediately'
        }
    
    def _define_color_codes(self) -> Dict:
        """Define RAMP color coding system"""
        return {
            'green': {'rgb': (0, 255, 0), 'meaning': 'Acceptable'},
            'yellow': {'rgb': (255, 255, 0), 'meaning': 'Low Risk'},
            'orange': {'rgb': (255, 165, 0), 'meaning': 'Medium Risk'},
            'red': {'rgb': (255, 0, 0), 'meaning': 'High Risk'},
            'dark_red': {'rgb': (139, 0, 0), 'meaning': 'Very High Risk'}
        }


class RAMPReportGenerator:
    """Generate RAMP-compliant reports"""
    
    def __init__(self, guidelines: Dict):
        self.guidelines = guidelines
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom styles for RAMP report"""
        self.styles.add(ParagraphStyle(
            name='RAMPTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        self.styles.add(ParagraphStyle(
            name='RAMPHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        ))
        
        self.styles.add(ParagraphStyle(
            name='RAMPBody',
            parent=self.styles['BodyText'],
            fontSize=11,
            alignment=TA_JUSTIFY,
            spaceAfter=12
        ))
    
    def generate_ramp_report(self, analysis_results: Dict, output_path: str):
        """Generate comprehensive RAMP-compliant PDF report"""
        doc = SimpleDocTemplate(output_path, pagesize=letter,
                               topMargin=0.75*inch, bottomMargin=0.75*inch)
        story = []
        
        # Title Page
        story.extend(self._create_title_page(analysis_results))
        story.append(PageBreak())
        
        # Executive Summary
        story.extend(self._create_executive_summary(analysis_results))
        story.append(PageBreak())
        
        # Risk Assessment Overview
        story.extend(self._create_risk_overview(analysis_results))
        story.append(PageBreak())
        
        # Detailed Analysis
        story.extend(self._create_detailed_analysis(analysis_results))
        story.append(PageBreak())
        
        # RAMP Scoring Tables
        story.extend(self._create_ramp_tables(analysis_results))
        story.append(PageBreak())
        
        # Recommendations
        story.extend(self._create_recommendations(analysis_results))
        story.append(PageBreak())
        
        # Action Plan
        story.extend(self._create_action_plan(analysis_results))
        
        # Build PDF
        doc.build(story)
        logger.info(f"RAMP report generated: {output_path}")
    
    def _create_title_page(self, results: Dict) -> List:
        """Create RAMP report title page"""
        elements = []
        
        # Title
        title = Paragraph("RAMP Ergonomic Risk Assessment Report", self.styles['RAMPTitle'])
        elements.append(title)
        elements.append(Spacer(1, 0.5*inch))
        
        # Metadata
        metadata = results.get('metadata', {})
        info_data = [
            ['Assessment Date:', metadata.get('analysis_timestamp', 'N/A')],
            ['Video File:', metadata.get('video_name', 'N/A')],
            ['Task Type:', metadata.get('task_type', 'General')],
            ['Total Frames Analyzed:', str(metadata.get('total_frames', 0))],
            ['Assessment Method:', 'RULA/REBA with RAMP Guidelines']
        ]
        
        info_table = Table(info_data, colWidths=[2.5*inch, 4*inch])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        elements.append(info_table)
        elements.append(Spacer(1, 0.5*inch))
        
        # RAMP Compliance Statement
        compliance_text = """
        <b>RAMP Compliance Statement:</b><br/>
        This report follows the Risk Assessment and Management Process (RAMP) guidelines 
        for ergonomic risk assessment. The analysis includes postural assessment, 
        risk scoring, and action recommendations based on RAMP 2.0 standards.
        """
        elements.append(Paragraph(compliance_text, self.styles['RAMPBody']))
        
        return elements
    
    def _create_executive_summary(self, results: Dict) -> List:
        """Create executive summary with key findings"""
        elements = []
        
        elements.append(Paragraph("Executive Summary", self.styles['RAMPHeading']))
        
        # Use RAMP analysis instead of RULA/REBA
        ramp = results.get('ramp_analysis', {})
        
        # Overall Risk Level from RAMP
        mean_ramp_score = ramp.get('mean_score', 3)
        risk_level_key = f'level_{int(round(mean_ramp_score))}'
        risk_level = self.guidelines['risk_levels'].get(risk_level_key, {})
        
        summary_text = f"""
        <b>Overall Risk Level:</b> {risk_level.get('name', 'Medium Risk')}<br/>
        <b>RAMP Score:</b> {mean_ramp_score:.2f} / 5.0<br/>
        <b>Action Required:</b> {risk_level.get('action', 'Review required')}<br/><br/>
        
        This assessment analyzed {results.get('metadata', {}).get('total_frames', 0)} frames 
        of video footage using RAMP methodology to evaluate ergonomic risk factors.
        """
        
        elements.append(Paragraph(summary_text, self.styles['RAMPBody']))
        elements.append(Spacer(1, 0.2*inch))
        
        # Key Findings Table
        elements.append(Paragraph("Key Findings:", self.styles['RAMPHeading']))
        
        time_by_risk = ramp.get('time_by_risk_level', {})
        
        findings_data = [
            ['Metric', 'Value', 'Risk Level'],
            ['RAMP Mean Score', f"{mean_ramp_score:.2f}", risk_level.get('name', 'Medium')],
            ['RAMP Peak Score', f"{ramp.get('max_score', 3)}", self._get_ramp_risk_name(ramp.get('max_score', 3))],
            ['Time Requiring Action', f"{time_by_risk.get('action_required', 0)*100:.1f}%", 'Medium+'],
            ['Time Urgent Action', f"{time_by_risk.get('urgent_action', 0)*100:.1f}%", 'High+'],
            ['90th Percentile Score', f"{ramp.get('p90_score', 3):.1f}", self._get_ramp_risk_name(ramp.get('p90_score', 3))]
        ]
        
        findings_table = Table(findings_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
        findings_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
        ]))
        
        elements.append(findings_table)
        
        return elements

    
    def _create_risk_overview(self, results: Dict) -> List:
        """Create risk overview section with color-coded tables"""
        elements = []
        
        elements.append(Paragraph("Risk Assessment Overview", self.styles['RAMPHeading']))
        
        # RAMP Risk Level Matrix
        elements.append(Paragraph("RAMP Risk Level Classification:", self.styles['RAMPBody']))
        
        risk_matrix_data = [
            ['Level', 'Score Range', 'Classification', 'Action Required']
        ]
        
        for level_key, level_info in self.guidelines['risk_levels'].items():
            risk_matrix_data.append([
                level_key.replace('level_', ''),
                f"{level_info['score_range'][0]}-{level_info['score_range'][1]}",
                level_info['name'],
                level_info['action']
            ])
        
        risk_matrix = Table(risk_matrix_data, colWidths=[0.8*inch, 1.2*inch, 1.8*inch, 2.7*inch])
        
        # Apply color coding
        table_style = [
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]
        
        # Color code each risk level row
        for i, (level_key, level_info) in enumerate(self.guidelines['risk_levels'].items(), 1):
            table_style.append(('BACKGROUND', (0, i), (-1, i), level_info['color']))
        
        risk_matrix.setStyle(TableStyle(table_style))
        elements.append(risk_matrix)
        
        return elements
    
    def _create_detailed_analysis(self, results: Dict) -> List:
        """Create detailed analysis section"""
        elements = []
        
        elements.append(Paragraph("Detailed Postural Analysis", self.styles['RAMPHeading']))
        
        # Joint-specific analysis
        risk_summary = results.get('risk_summary', {})
        
        for joint in ['neck', 'trunk', 'upper_arms']:
            if joint in risk_summary:
                joint_data = risk_summary[joint]
                
                elements.append(Paragraph(f"<b>{joint.replace('_', ' ').title()} Analysis:</b>", 
                                        self.styles['RAMPBody']))
                
                analysis_text = f"""
                Mean Angle: {joint_data.get('mean_angle', 0):.1f}°<br/>
                Maximum Angle: {joint_data.get('max_angle', 0):.1f}°<br/>
                95th Percentile: {joint_data.get('p95_angle', 0):.1f}°<br/>
                Time Above 20°: {joint_data.get('time_above_20', 0)*100:.1f}%<br/>
                Time Above 45°: {joint_data.get('time_above_45', 0)*100:.1f}%<br/>
                """
                
                elements.append(Paragraph(analysis_text, self.styles['RAMPBody']))
                elements.append(Spacer(1, 0.1*inch))
        
        return elements
    
    def _create_ramp_tables(self, results: Dict) -> List:
        """Create RAMP-specific scoring tables"""
        elements = []
        
        elements.append(Paragraph("RAMP Scoring Summary", self.styles['RAMPHeading']))
        
        # RAMP Score Distribution
        ramp = results.get('ramp_analysis', {})
        if 'score_distribution' in ramp:
            elements.append(Paragraph("RAMP Score Distribution:", self.styles['RAMPBody']))
            
            dist_data = [['Score', 'Risk Level', 'Count', 'Percentage']]
            
            for level_key, data in ramp['score_distribution'].items():
                dist_data.append([
                    str(data['score']),
                    data['name'],
                    str(data['count']),
                    f"{data['percentage']:.1f}%"
                ])
            
            dist_table = Table(dist_data, colWidths=[1*inch, 2*inch, 1.5*inch, 1.5*inch])
            dist_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
            ]))
            
            elements.append(dist_table)
        
        return elements
    
    def _create_recommendations(self, results: Dict) -> List:
        """Create RAMP-based recommendations"""
        elements = []
        
        elements.append(Paragraph("Ergonomic Recommendations", self.styles['RAMPHeading']))
        
        recommendations = self._generate_ramp_recommendations(results)
        
        for i, rec in enumerate(recommendations, 1):
            rec_text = f"<b>{i}.</b> {rec}"
            elements.append(Paragraph(rec_text, self.styles['RAMPBody']))
            elements.append(Spacer(1, 0.1*inch))
        
        return elements
    
    def _create_action_plan(self, results: Dict) -> List:
        """Create action plan based on RAMP guidelines"""
        elements = []
        
        elements.append(Paragraph("Action Plan", self.styles['RAMPHeading']))
        
        action_data = [
            ['Priority', 'Action Item', 'Timeline', 'Responsible Party']
        ]
        
        # Generate priority actions based on RAMP risk levels
        ramp = results.get('ramp_analysis', {})
        mean_score = ramp.get('mean_score', 3)
        time_by_risk = ramp.get('time_by_risk_level', {})
        
        if mean_score >= 4:
            action_data.append(['High', 'Redesign workstation to reduce postural stress', 'Immediate', 'Ergonomics Team'])
        
        if time_by_risk.get('urgent_action', 0) > 0.15:
            action_data.append(['High', 'Implement job rotation to reduce exposure', '1 week', 'Supervisor'])
        
        if mean_score >= 3:
            action_data.append(['Medium', 'Provide ergonomic training to workers', '2 weeks', 'Safety Officer'])
        
        action_data.append(['Low', 'Monitor posture improvements monthly', 'Ongoing', 'Management'])
        
        action_table = Table(action_data, colWidths=[1*inch, 2.5*inch, 1.2*inch, 1.8*inch])
        action_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
        ]))
        
        elements.append(action_table)
        
        return elements
    
    def _get_ramp_risk_name(self, score: float) -> str:
        """Get RAMP risk name from score"""
        score_int = int(round(score))
        return self.guidelines['risk_levels'].get(f'level_{score_int}', {}).get('name', 'Medium Risk')
    
    def _calculate_overall_risk(self, results: Dict) -> Dict:
        """Calculate overall risk level"""
        rula = results.get('rula_analysis', {})
        reba = results.get('reba_analysis', {})
        
        # Weighted average of RULA and REBA
        rula_score = rula.get('mean_score', 0)
        reba_score = reba.get('mean_score', 0)
        
        # Normalize to common scale
        combined_score = (rula_score / 7 * 0.5 + reba_score / 12 * 0.5) * 10
        
        # Determine risk level
        for level_key, level_info in self.guidelines['risk_levels'].items():
            if level_info['score_range'][0] <= combined_score <= level_info['score_range'][1]:
                return {'score': combined_score, 'level': level_key}
        
        return {'score': combined_score, 'level': 'level_3'}
    
    def _get_risk_label(self, score: float, method: str) -> str:
        """Get risk label for score"""
        if method == 'rula':
            if score <= 2:
                return 'Acceptable'
            elif score <= 4:
                return 'Low Risk'
            elif score <= 6:
                return 'Medium Risk'
            else:
                return 'High Risk'
        else:  # reba
            if score <= 3:
                return 'Low Risk'
            elif score <= 7:
                return 'Medium Risk'
            elif score <= 10:
                return 'High Risk'
            else:
                return 'Very High Risk'
    
    def _generate_ramp_recommendations(self, results: Dict) -> List[str]:
        """Generate RAMP-compliant recommendations"""
        recommendations = []
        
        ramp = results.get('ramp_analysis', {})
        risk_summary = results.get('risk_summary', {})
        time_by_risk = ramp.get('time_by_risk_level', {})
        
        # Based on RAMP scores
        mean_score = ramp.get('mean_score', 3)
        if mean_score >= 4:
            recommendations.append(
                "URGENT: Implement immediate ergonomic interventions. "
                "RAMP scores indicate high risk of musculoskeletal disorders."
            )
        elif mean_score >= 3:
            recommendations.append(
                "Investigate and plan ergonomic improvements. "
                "Medium risk level requires attention within 2-4 weeks."
            )
        
        # Based on time in high-risk postures
        if time_by_risk.get('urgent_action', 0) > 0.15:
            recommendations.append(
                "Reduce time spent in high-risk postures through job rotation, "
                "task redesign, or provision of ergonomic aids."
            )
        
        # Joint-specific recommendations
        for joint in ['neck', 'trunk', 'upper_arms']:
            if joint in risk_summary:
                joint_data = risk_summary[joint]
                if joint_data.get('time_above_45', 0) > 0.15:
                    recommendations.append(
                        f"Address {joint} posture: Excessive time beyond 45° threshold. "
                        f"Consider workstation height adjustment or tool modifications."
                    )
        
        # General RAMP recommendations
        recommendations.extend([
            "Conduct regular ergonomic assessments using RAMP methodology.",
            "Provide worker training on proper posture and ergonomic principles.",
            "Implement engineering controls to eliminate awkward postures at source.",
            "Establish a system for workers to report discomfort early."
        ])
        
        return recommendations[:8]  # Limit to top 8
