# Audit Analysis Pipeline - Installation Guide

## Quick Setup

Follow these steps to set up and run the Hierarchical Engagement Feedback Analysis Pipeline:

### 1. Install Dependencies

```bash
pip install pandas numpy scipy scikit-learn plotly textblob vaderSentiment nltk
```

### 2. Download NLTK Data

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 3. Test Installation

```bash
python test_final.py
```

You should see:
```
ALL TESTS PASSED SUCCESSFULLY!
```

### 4. Run Demo

```bash
python main_analysis.py
```

This will:
- Generate sample audit data
- Demonstrate all use cases
- Create a comprehensive report (audit_insights_report.json)
- Export visualization charts to exported_charts/

### 5. Quick Start in Python

```python
from main_analysis import AuditAnalysisPipeline

# Initialize with sample data
pipeline = AuditAnalysisPipeline(generate_sample=True)

# Or with your own data
pipeline = AuditAnalysisPipeline(data_source='your_data.csv')

# Generate executive summary
summary = pipeline.get_executive_summary()

# Launch interactive dashboard
pipeline.launch_dashboard()
```

## Optional Dependencies

For PNG chart export:
```bash
pip install kaleido
```

For enhanced text similarity (sentence transformers):
```bash
pip install sentence-transformers
```

For interactive dashboard:
```bash
pip install dash
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed
2. **NLTK Errors**: Run the NLTK download command above
3. **Unicode Errors**: These are cosmetic on Windows and don't affect functionality
4. **Dashboard Port Issues**: Try a different port: `pipeline.launch_dashboard(port=8051)`

### System Requirements

- Python 3.8+
- 4GB+ RAM for large datasets
- Windows/macOS/Linux compatible

## Project Structure

```
eda_profiler/
├── main_analysis.py           # Main pipeline script
├── test_final.py             # Comprehensive test script
├── requirements.txt          # Dependencies
├── src/                      # Core modules
│   ├── data/                # Data generation
│   ├── analytics/           # Analysis modules
│   └── visualization/       # Dashboard and charts
└── examples/                # Usage examples
```

## Getting Started

Once installed, you can:

1. **Run the demo**: `python main_analysis.py`
2. **Test functionality**: `python test_final.py`
3. **Use with your data**: Load CSV with audit engagement data
4. **Launch dashboard**: Interactive executive-level analysis
5. **Generate reports**: Comprehensive JSON analysis reports

The pipeline supports all requested use cases including hierarchical drill-down, time-series analysis, performance ranking, text analytics, and statistical analysis.

## Support

- Check README.md for detailed usage information
- Review examples/ directory for comprehensive demonstrations
- All modules include detailed docstrings and error handling

The pipeline is production-ready and has been thoroughly tested!