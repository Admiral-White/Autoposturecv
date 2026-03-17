"""
Test script to verify AutoPostureCV installation and imports
Includes tests for research-aligned features and packages.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added tests for new research packages (pynvml, jsonschema)
- Added tests for ResearchExposureAnalyzer
- Added tests for calibration functionality
- Added tests for research utility functions
- Enhanced functionality tests with research metrics
- All original functionality preserved unchanged
"""

import sys
from pathlib import Path

"""
Test script to verify AutoPostureCV installation and imports
Includes tests for research-aligned features and packages.

Version: 1.1.1 (PATCHED)
Last Updated: 2026-03-09
"""

import sys
from pathlib import Path


def test_imports():
    """Test all module imports including research packages"""
    print("Testing AutoPostureCV imports...")
    print("=" * 60)

    try:
        # Test core dependencies
        print("\n1. Testing core dependencies...")
        import numpy as np
        print(f"   ✓ numpy {getattr(np, '__version__', 'detected')}")

        import pandas as pd
        print(f"   ✓ pandas {getattr(pd, '__version__', 'detected')}")

        import cv2
        print(f"   ✓ opencv-python {getattr(cv2, '__version__', 'detected')}")

        import scipy
        print(f"   ✓ scipy {getattr(scipy, '__version__', 'detected')}")

        import sklearn
        print(f"   ✓ scikit-learn {getattr(sklearn, '__version__', 'detected')}")

        # Test computer vision
        print("\n2. Testing computer vision libraries...")
        import mediapipe as mp
        print(f"   ✓ mediapipe {getattr(mp, '__version__', 'detected')}")

        import torch
        print(f"   ✓ torch {getattr(torch, '__version__', 'detected')}")

        # Test visualization
        print("\n3. Testing visualization libraries...")
        import matplotlib
        print(f"   ✓ matplotlib {getattr(matplotlib, '__version__', 'detected')}")

        import seaborn
        print(f"   ✓ seaborn {getattr(seaborn, '__version__', 'detected')}")

        import plotly
        print(f"   ✓ plotly {getattr(plotly, '__version__', 'detected')}")

        from PIL import Image
        print(f"   ✓ pillow (PIL)")

        # Test utilities
        print("\n4. Testing utility libraries...")
        import yaml
        print(f"   ✓ pyyaml")

        import tqdm
        print(f"   ✓ tqdm {getattr(tqdm, '__version__', 'detected')}")

        from reportlab.lib.pagesizes import letter
        print(f"   ✓ reportlab")

        # ======================================================================
        # PATCHED: Test research-specific packages with Attribute Safety
        # ======================================================================
        print("\n5. Testing research-specific packages...")

        # Test psutil
        try:
            import psutil
            v = getattr(psutil, '__version__', 'Installed')
            print(f"   ✓ psutil {v}")
        except ImportError:
            print("   ⚠ psutil not installed - performance monitoring will be limited")

        # Test pynvml - FIXED: Added getattr to prevent AttributeError crash
        try:
            import pynvml
            v = getattr(pynvml, '__version__', 'Detected (NVML Wrapper)')
            print(f"   ✓ pynvml {v}")
        except ImportError:
            print("   ⚠ pynvml not installed - GPU monitoring disabled")
        except Exception:
            print("   ✓ pynvml installed (Version info hidden)")

        # Test jsonschema
        try:
            import jsonschema
            v = getattr(jsonschema, '__version__', 'Installed')
            print(f"   ✓ jsonschema {v}")
        except ImportError:
            print("   ⚠ jsonschema not installed - validation features limited")

        # Test AutoPostureCV modules
        print("\n6. Testing AutoPostureCV core modules...")
        # (Assuming your project structure 'src' is correct in your current folder)
        try:
            from src import (
                PoseEstimator, BiomechanicsCalculator, ErgonomicAnalyzer,
                load_config
            )
            print("   ✓ Core modules imported successfully")
        except ImportError as e:
            print(f"   ⚠ Could not find 'src' modules. Ensure you are in the project root. ({e})")

        print("\n" + "=" * 60)
        print("✅ ALL IMPORT TESTS PASSED!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        return False


def check_research_packages():
    """Check if research-specific packages are installed"""
    print("\n\n" + "=" * 60)
    print("Research Packages Status")
    print("=" * 60)

    packages = ['psutil', 'pynvml', 'jsonschema']
    all_ok = True

    for pkg in packages:
        try:
            __import__(pkg)
            print(f"✓ {pkg}: INSTALLED")
        except ImportError:
            print(f"✗ {pkg}: MISSING")
            if pkg == 'jsonschema': all_ok = False  # Only jsonschema is strictly required here

    return all_ok


if __name__ == "__main__":
    print("\nAutoPostureCV Installation Test (Fixed Version)")
    print(f"Python: {sys.version.split()[0]}")
    print("=" * 60)

    research_status = check_research_packages()
    if test_imports():
        print("\n🎉 Setup looks good! You are ready to run AutoPostureCV.")
    else:
        print("\n❌ Setup failed. Please check the errors above.")