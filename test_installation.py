"""
Test script to verify AutoPostureCV installation and imports
"""

import sys
from pathlib import Path

def test_imports():
    """Test all module imports"""
    print("Testing AutoPostureCV imports...")
    print("=" * 60)
    
    try:
        # Test core dependencies
        print("\n1. Testing core dependencies...")
        import numpy as np
        print(f"   ✓ numpy {np.__version__}")
        
        import pandas as pd
        print(f"   ✓ pandas {pd.__version__}")
        
        import cv2
        print(f"   ✓ opencv-python {cv2.__version__}")
        
        import scipy
        print(f"   ✓ scipy {scipy.__version__}")
        
        import sklearn
        print(f"   ✓ scikit-learn {sklearn.__version__}")
        
        # Test computer vision
        print("\n2. Testing computer vision libraries...")
        import mediapipe as mp
        print(f"   ✓ mediapipe {mp.__version__}")
        
        import torch
        print(f"   ✓ torch {torch.__version__}")
        
        # Test visualization
        print("\n3. Testing visualization libraries...")
        import matplotlib
        print(f"   ✓ matplotlib {matplotlib.__version__}")
        
        import seaborn
        print(f"   ✓ seaborn {seaborn.__version__}")
        
        import plotly
        print(f"   ✓ plotly {plotly.__version__}")
        
        from PIL import Image
        print(f"   ✓ pillow (PIL)")
        
        # Test utilities
        print("\n4. Testing utility libraries...")
        import yaml
        print(f"   ✓ pyyaml")
        
        import tqdm
        print(f"   ✓ tqdm {tqdm.__version__}")
        
        from reportlab.lib.pagesizes import letter
        print(f"   ✓ reportlab")
        
        # Test AutoPostureCV modules
        print("\n5. Testing AutoPostureCV modules...")
        from src import (
            PoseEstimator,
            BiomechanicsCalculator,
            ErgonomicAnalyzer,
            VideoPreprocessor,
            CameraCalibrator,
            ResultVisualizer,
            ReportGenerator,
            DataExporter,
            setup_logging,
            load_config,
            validate_video_file
        )
        print("   ✓ All AutoPostureCV modules imported successfully")
        
        # Test configuration loading
        print("\n6. Testing configuration...")
        config_path = Path("config/default.yaml")
        if config_path.exists():
            config = load_config(str(config_path))
            print(f"   ✓ Configuration loaded: {len(config)} sections")
        else:
            print("   ⚠ Warning: config/default.yaml not found")
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        print("\nAutoPostureCV is ready to use!")
        print("\nNext steps:")
        print("  1. Prepare a test video")
        print("  2. Run: python scripts/cli.py analyze --video test.mp4 --output results/")
        print("  3. Check results in the output directory")
        
        return True
        
    except ImportError as e:
        print(f"\n❌ Import Error: {e}")
        print("\nPlease install missing dependencies:")
        print("  pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def test_basic_functionality():
    """Test basic functionality"""
    print("\n\n" + "=" * 60)
    print("Testing Basic Functionality")
    print("=" * 60)
    
    try:
        import numpy as np
        from src import PoseEstimator, load_config
        
        print("\n1. Testing PoseEstimator initialization...")
        config = {
            'system': {'fps': 30},
            'pose_estimation': {
                'min_detection_confidence': 0.7,
                'min_tracking_confidence': 0.5,
                'model_complexity': 2,
                'smooth_landmarks': True
            }
        }
        estimator = PoseEstimator(config)
        print("   ✓ PoseEstimator initialized")
        
        print("\n2. Testing frame validation...")
        # Test with valid frame
        valid_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.estimate_pose_frame(valid_frame, 0)
        assert 'landmarks' in result
        assert 'confidence' in result
        print("   ✓ Frame processing works")
        
        # Test with invalid frame
        invalid_frame = None
        result = estimator.estimate_pose_frame(invalid_frame, 0)
        assert result['estimation_method'] == 'none'
        print("   ✓ Invalid frame handling works")
        
        print("\n3. Testing BiomechanicsCalculator...")
        from src import BiomechanicsCalculator
        biomech = BiomechanicsCalculator(config)
        print("   ✓ BiomechanicsCalculator initialized")
        
        print("\n4. Testing ErgonomicAnalyzer...")
        from src import ErgonomicAnalyzer
        ergo = ErgonomicAnalyzer(config)
        print("   ✓ ErgonomicAnalyzer initialized")
        
        print("\n" + "=" * 60)
        print("✅ FUNCTIONALITY TESTS PASSED!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Functionality Test Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("AutoPostureCV Installation Test")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print("=" * 60)
    
    # Run tests
    imports_ok = test_imports()
    
    if imports_ok:
        functionality_ok = test_basic_functionality()
        
        if functionality_ok:
            print("\n🎉 AutoPostureCV is fully functional!")
            sys.exit(0)
        else:
            print("\n⚠️  Imports OK but functionality tests failed")
            sys.exit(1)
    else:
        print("\n❌ Installation incomplete - please install dependencies")
        sys.exit(1)
