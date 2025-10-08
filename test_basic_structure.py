"""
Basic structure and functionality test for the Audit Analysis Pipeline.
Tests core components without requiring external dependencies.
"""

import sys
import os
from pathlib import Path
import traceback

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")

    try:
        # Test data generator import
        from src.data.data_generator import AuditDataGenerator
        print("  ✓ Data generator import successful")

        # Test basic data generation without external dependencies
        generator = AuditDataGenerator(seed=42)
        print("  ✓ Data generator initialization successful")

        return True

    except Exception as e:
        print(f"  ✗ Import test failed: {e}")
        traceback.print_exc()
        return False

def test_data_generation():
    """Test synthetic data generation."""
    print("\nTesting data generation...")

    try:
        from src.data.data_generator import AuditDataGenerator

        # Generate small sample
        generator = AuditDataGenerator(seed=42)
        sample_data = generator.generate_synthetic_data(n_records=50)

        print(f"  ✓ Generated {len(sample_data)} records with {len(sample_data.columns)} columns")

        # Verify required columns exist
        required_cols = ['lob', 'auditor_id', 'engagement_start_date', 'overall_score', 'feedback_comments']
        missing_cols = [col for col in required_cols if col not in sample_data.columns]

        if missing_cols:
            print(f"  ✗ Missing required columns: {missing_cols}")
            return False
        else:
            print("  ✓ All required columns present")

        # Check data types
        print(f"  ✓ Data types: {len(sample_data.select_dtypes(include=['number']).columns)} numeric, {len(sample_data.select_dtypes(include=['object']).columns)} object")

        return True

    except Exception as e:
        print(f"  ✗ Data generation test failed: {e}")
        traceback.print_exc()
        return False

def test_file_structure():
    """Test that all required files exist."""
    print("\nTesting file structure...")

    required_files = [
        'src/data/data_generator.py',
        'src/analytics/hierarchy_analyzer.py',
        'src/analytics/time_series_analyzer.py',
        'src/analytics/performance_analyzer.py',
        'src/analytics/text_analyzer.py',
        'src/analytics/statistical_analyzer.py',
        'src/visualization/dashboard.py',
        'main_analysis.py',
        'examples/comprehensive_example.py',
        'requirements.txt',
        'README.md'
    ]

    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)

    if missing_files:
        print(f"  ✗ Missing files: {missing_files}")
        return False
    else:
        print(f"  ✓ All {len(required_files)} required files present")
        return True

def test_project_structure():
    """Test overall project structure."""
    print("\nTesting project structure...")

    required_dirs = [
        'src',
        'src/data',
        'src/analytics',
        'src/visualization',
        'src/utils',
        'examples'
    ]

    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)

    if missing_dirs:
        print(f"  ✗ Missing directories: {missing_dirs}")
        return False
    else:
        print(f"  ✓ All {len(required_dirs)} required directories present")
        return True

def verify_requirements():
    """Verify requirements.txt contains necessary packages."""
    print("\nVerifying requirements...")

    try:
        with open('requirements.txt', 'r') as f:
            requirements = f.read()

        essential_packages = [
            'pandas', 'numpy', 'plotly', 'scikit-learn',
            'textblob', 'vaderSentiment', 'nltk', 'scipy'
        ]

        missing_packages = []
        for package in essential_packages:
            if package not in requirements:
                missing_packages.append(package)

        if missing_packages:
            print(f"  ✗ Missing packages in requirements.txt: {missing_packages}")
            return False
        else:
            print(f"  ✓ All essential packages listed in requirements.txt")
            return True

    except Exception as e:
        print(f"  ✗ Error reading requirements.txt: {e}")
        return False

def main():
    """Run all basic tests."""
    print("="*60)
    print("AUDIT ANALYSIS PIPELINE - BASIC STRUCTURE TEST")
    print("="*60)

    tests = [
        test_project_structure,
        test_file_structure,
        verify_requirements,
        test_imports,
        test_data_generation
    ]

    passed_tests = 0
    total_tests = len(tests)

    for test_func in tests:
        try:
            if test_func():
                passed_tests += 1
        except Exception as e:
            print(f"  ✗ Test {test_func.__name__} failed with exception: {e}")

    print("\n" + "="*60)
    print(f"TEST RESULTS: {passed_tests}/{total_tests} tests passed")
    print("="*60)

    if passed_tests == total_tests:
        print("✓ All basic structure tests passed!")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run main analysis: python main_analysis.py")
        print("3. Try comprehensive example: python examples/comprehensive_example.py")
        return True
    else:
        print("✗ Some tests failed. Please check the output above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)