"""
Report generation module for AutoPostureCV
"""

import json
from typing import Dict
from pathlib import Path
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from .utils import setup_logging

logger = setup_logging()


class ReportGenerator:
    """Generate PDF reports from analysis results"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.styles = getSampleStyleSheet()
    
    def generate_pdf_report(self, analysis_results: Dict, output_path: str):
        """Generate comprehensive PDF report
        
        Args:
            analysis_results: Dictionary containing analysis results
            output_path: Path to save PDF report
        """
        try:
            doc = SimpleDocTemplate(output_path, pagesize=letter)
            story = []
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=self.styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#1f77b4'),
                spaceAfter=30
            )
            story.append(Paragraph("AutoPostureCV Analysis Report", title_style))
            story.append(Spacer(1, 0.2*inch))
            
            # Metadata
            if 'metadata' in analysis_results:
                metadata = analysis_results['metadata']
                story.append(Paragraph("<b>Analysis Details</b>", self.styles['Heading2']))
                
                meta_data = [
                    ['Video File:', metadata.get('video_file', 'N/A')],
                    ['Task Type:', metadata.get('task_type', 'N/A')],
                    ['Total Frames:', str(metadata.get('total_frames', 'N/A'))],
                    ['Analysis Date:', metadata.get('analysis_timestamp', 'N/A')]
                ]
                
                meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
                meta_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
                    ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(meta_table)
                story.append(Spacer(1, 0.3*inch))
            
            # RULA Analysis
            if 'rula_analysis' in analysis_results:
                story.append(Paragraph("<b>RULA Assessment</b>", self.styles['Heading2']))
                rula = analysis_results['rula_analysis']
                
                rula_text = f"""
                Mean Score: {rula.get('mean_score', 0):.2f}<br/>
                Maximum Score: {rula.get('max_score', 0):.2f}<br/>
                Time in Acceptable Posture: {rula.get('time_acceptable', 0)*100:.1f}%<br/>
                Time Requiring Investigation: {rula.get('time_investigation', 0)*100:.1f}%<br/>
                Time Requiring Changes: {rula.get('time_changes_needed', 0)*100:.1f}%
                """
                story.append(Paragraph(rula_text, self.styles['BodyText']))
                story.append(Spacer(1, 0.2*inch))
            
            # REBA Analysis
            if 'reba_analysis' in analysis_results:
                story.append(Paragraph("<b>REBA Assessment</b>", self.styles['Heading2']))
                reba = analysis_results['reba_analysis']
                
                reba_text = f"""
                Mean Score: {reba.get('mean_score', 0):.2f}<br/>
                Maximum Score: {reba.get('max_score', 0):.2f}<br/>
                95th Percentile Score: {reba.get('p95_score', 0):.2f}
                """
                story.append(Paragraph(reba_text, self.styles['BodyText']))
                story.append(Spacer(1, 0.2*inch))
            
            # Risk Summary
            if 'risk_summary' in analysis_results:
                story.append(Paragraph("<b>Risk Summary</b>", self.styles['Heading2']))
                risk = analysis_results['risk_summary']
                
                if 'overall_risk' in risk:
                    overall = risk['overall_risk']
                    risk_text = f"""
                    Overall Risk Level: <b>{overall.get('level', 'N/A').upper()}</b><br/>
                    Risk Score: {overall.get('score', 0):.2f}
                    """
                    story.append(Paragraph(risk_text, self.styles['BodyText']))
                story.append(Spacer(1, 0.2*inch))
            
            # Recommendations
            if 'recommendations' in analysis_results:
                story.append(Paragraph("<b>Recommendations</b>", self.styles['Heading2']))
                for i, rec in enumerate(analysis_results['recommendations'][:10], 1):
                    story.append(Paragraph(f"{i}. {rec}", self.styles['BodyText']))
                    story.append(Spacer(1, 0.1*inch))
            
            # Build PDF
            doc.build(story)
            logger.info(f"PDF report generated: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to generate PDF report: {e}")
            raise


class DataExporter:
    """Export analysis data in various formats"""
    
    def __init__(self, config: Dict):
        self.config = config
    
    def export_to_json(self, data: Dict, output_path: str):
        """Export data to JSON file"""
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"Data exported to JSON: {output_path}")
    
    def export_to_csv(self, data: Dict, output_path: str):
        """Export data to CSV file"""
        import pandas as pd
        
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
        
        df.to_csv(output_path, index=False)
        logger.info(f"Data exported to CSV: {output_path}")
