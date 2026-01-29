#!/usr/bin/env python3
"""
Generate comprehensive reports from analysis results
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.reporter import ReportGenerator
from src.utils import load_config, setup_logging


def main():
    parser = argparse.ArgumentParser(description='Generate comprehensive reports')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSON file with analysis results')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for reports')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')
    parser.add_argument('--format', choices=['pdf', 'html', 'all'], default='pdf',
                        help='Output format')

    args = parser.parse_args()
    logger = setup_logging()

    # Load analysis results
    with open(args.input, 'r') as f:
        analysis_results = json.load(f)

    # Load configuration
    config = load_config(args.config)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize report generator
    report_generator = ReportGenerator(config)

    # Generate reports
    if args.format in ['pdf', 'all']:
        pdf_path = output_dir / 'analysis_report.pdf'
        report_generator.generate_pdf_report(analysis_results, str(pdf_path))
        logger.info(f"PDF report saved to {pdf_path}")

    if args.format in ['html', 'all']:
        html_path = output_dir / 'analysis_report.html'
        report_generator.generate_html_report(analysis_results, str(html_path))
        logger.info(f"HTML report saved to {html_path}")

    # Generate executive summary
    summary_path = output_dir / 'executive_summary.md'
    report_generator.generate_executive_summary(analysis_results, str(summary_path))
    logger.info(f"Executive summary saved to {summary_path}")

    logger.info("Report generation completed")


if __name__ == "__main__":
    main()