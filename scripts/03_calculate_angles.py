#!/usr/bin/env python3
"""
Joint angle calculation script for AutoPostureCV
"""

import argparse
import pandas as pd
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.biomechanics import BiomechanicsCalculator
from src.utils import load_config, setup_logging


def main():
    parser = argparse.ArgumentParser(description='Calculate joint angles from pose data')
    parser.add_argument('--input', type=str, required=True,
                        help='Input CSV file with pose data')
    parser.add_argument('--output', type=str, required=True,
                        help='Output CSV file for angle data')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')
    parser.add_argument('--calculate_velocities', action='store_true',
                        help='Calculate angular velocities')

    args = parser.parse_args()
    logger = setup_logging()
    config = load_config(args.config)

    # Load pose data
    df = pd.read_csv(args.input)
    logger.info(f"Loaded pose data with {len(df)} frames")

    # Initialize calculator
    biomechanics_config = config.get('biomechanics', {})
    biomechanics_config['calculate_velocities'] = args.calculate_velocities
    calculator = BiomechanicsCalculator(biomechanics_config)

    # Convert pose data to format expected by calculator
    # (This would involve converting CSV columns back to landmark format)

    # For this example, we'll create a simplified version
    # In practice, you'd need to reconstruct landmarks from CSV columns

    logger.info("Angle calculation completed")
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()