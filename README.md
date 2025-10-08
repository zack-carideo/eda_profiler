# Hierarchical Engagement Feedback Analysis Pipeline

A comprehensive, interactive EDA pipeline for analyzing audit engagement feedback data with hierarchical drill-down capabilities, time-series analysis, performance ranking, text analytics, and statistical insights.

## 🎯 Overview

This pipeline enables executive-level analysis of audit engagement data with the ability to drill down from organizational levels (LOB → Region → Office → Partner → Manager → Auditor → Engagement) while providing insights across multiple dimensions:

- **Hierarchical Analysis**: Flexible aggregation and drill-down across organizational levels
- **Time-Series Analysis**: Trend detection, seasonality analysis, and temporal comparisons
- **Performance Analytics**: Ranking, consistency metrics, and improvement tracking
- **Text Analytics**: Sentiment analysis, similarity detection, topic modeling, and key phrase extraction
- **Statistical Analysis**: Correlation analysis, hypothesis testing, and distribution analysis
- **Interactive Dashboard**: Executive-level visualizations with drill-down capabilities

## 🚀 Quick Start

### Installation

```bash
# Clone or download the project
cd eda_profiler

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data (first time only)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Basic Usage

```python
from main_analysis import AuditAnalysisPipeline

# Initialize with sample data
pipeline = AuditAnalysisPipeline(generate_sample=True)

# Generate executive summary
summary = pipeline.get_executive_summary()

# Launch interactive dashboard
pipeline.launch_dashboard()

# Generate comprehensive report
report = pipeline.generate_insights_report('my_report.json')
```

### Using Your Own Data

```python
# Load your CSV data
pipeline = AuditAnalysisPipeline(data_source='path/to/your/data.csv')
```

## 📊 Key Features

### 1. Hierarchical Drill-Down Framework

```python
# Analyze performance at LOB level
lob_analysis = pipeline.analyze_hierarchy_performance(
    level='lob',
    metric='overall_score',
    date_range=('2023-01-01', '2023-12-31')
)

# Drill down into specific LOB
drill_down = pipeline.drill_down_analysis(
    parent_level='lob',
    parent_id='Financial Services',
    target_metric='overall_score'
)
```

### 2. Time-Series Analysis

```python
# Analyze trends over time
trends = pipeline.analyze_temporal_trends(
    metric='audit_rating',
    periods=['monthly', 'quarterly']
)

# Detect seasonality
seasonality = pipeline.time_series_analyzer.detect_seasonality(
    metric='overall_score',
    period_type='monthly'
)
```

### 3. Performance Analytics

```python
# Rank top performers
rankings = pipeline.performance_analyzer.rank_performers(
    hierarchy_level='auditor_id',
    metric='overall_score',
    top_n=10
)

# Track improvement over time
improvement = pipeline.performance_analyzer.track_improvement(
    hierarchy_level='manager_id',
    metric='audit_rating',
    period='quarterly'
)
```

### 4. Text Analytics

```python
# Sentiment analysis
sentiment = pipeline.text_analyzer.analyze_sentiment(
    text_column='feedback_comments',
    method='vader'
)

# Find similar texts
similar = pipeline.text_analyzer.find_similar_texts(
    target_text="Excellent audit quality and thorough documentation",
    text_column='feedback_comments',
    top_n=5
)

# Extract key phrases
phrases = pipeline.text_analyzer.extract_key_phrases(
    text_column='feedback_comments',
    top_n=20
)
```

### 5. Statistical Analysis

```python
# Correlation analysis
correlations = pipeline.statistical_analyzer.correlation_analysis(
    method='pearson',
    min_correlation=0.3
)

# Hypothesis testing
test_result = pipeline.statistical_analyzer.hypothesis_testing(
    test_type='anova',
    variable1='overall_score',
    grouping_variable='engagement_type'
)
```

## 📈 Example Use Cases

### Executive Query
```python
# "Show me average audit ratings by LOB over the past 2 years"
end_date = pipeline.data['engagement_start_date'].max()
start_date = end_date - pd.DateOffset(years=2)

lob_ratings = pipeline.analyze_hierarchy_performance(
    level='lob',
    metric='audit_rating',
    date_range=(start_date, end_date)
)
```

### Performance Drill-Down
```python
# "For LOB 'Financial Services', show me all auditors and their scores"
fs_auditors = pipeline.drill_down_analysis(
    parent_level='lob',
    parent_id='Financial Services',
    target_metric='overall_score'
)
```

### Text Similarity Search
```python
# "Find all feedback comments similar to this specific comment"
similar_feedback = pipeline.text_analyzer.find_similar_texts(
    target_text="The audit team demonstrated strong technical expertise",
    text_column='feedback_comments',
    top_n=10
)
```

### Comparative Analysis
```python
# "Compare sentiment trends between two different offices"
office_comparison = pipeline.comparative_analysis(
    entity_ids=['New York', 'London'],
    level='office',
    metrics=['overall_score', 'audit_rating']
)
```

## 🎛️ Interactive Dashboard

Launch the interactive dashboard for executive-level analysis:

```python
pipeline.launch_dashboard(port=8050)
```

The dashboard provides:
- **Overview Tab**: High-level metrics and distributions
- **Hierarchy Drill-Down**: Interactive exploration of organizational levels
- **Time Series**: Trend analysis with configurable time periods
- **Performance Ranking**: Top/bottom performers with consistency metrics
- **Text Analytics**: Sentiment analysis and key phrase extraction
- **Comparison**: Side-by-side entity comparisons

## 📁 Project Structure

```
eda_profiler/
├── src/
│   ├── data/
│   │   └── data_generator.py          # Synthetic data generation
│   ├── analytics/
│   │   ├── hierarchy_analyzer.py      # Hierarchical drill-down framework
│   │   ├── time_series_analyzer.py    # Time series analysis
│   │   ├── performance_analyzer.py    # Performance ranking and metrics
│   │   ├── text_analyzer.py           # Text analytics and NLP
│   │   └── statistical_analyzer.py    # Statistical analysis
│   ├── visualization/
│   │   └── dashboard.py               # Interactive dashboard
│   └── utils/
├── examples/
│   └── comprehensive_example.py       # Complete feature demonstration
├── main_analysis.py                   # Main orchestration script
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## 🔧 Configuration

### Hierarchy Configuration

Customize the organizational hierarchy by modifying the hierarchy configuration:

```python
custom_hierarchy = {
    'division': 'division_id',
    'region': 'region_id',
    'office': 'office_id',
    'partner': 'partner_id',
    'senior_manager': 'senior_manager_id',
    'manager': 'manager_id',
    'senior': 'senior_id',
    'staff': 'staff_id',
    'engagement': 'engagement_id'
}

analyzer = HierarchyAnalyzer(data, hierarchy_config=custom_hierarchy)
```

### Text Analysis Configuration

Configure text analysis columns:

```python
text_analyzer = TextAnalyzer(
    data=your_data,
    text_columns=['feedback_comments', 'observations', 'recommendations']
)
```

## 📊 Data Requirements

### Required Columns
- **Date fields**: `engagement_start_date`, `engagement_end_date`
- **Hierarchy fields**: At least 2 levels (e.g., `lob`, `auditor_id`)
- **Numeric metrics**: At least 1 performance metric (e.g., `overall_score`)

### Optional Columns
- **Text fields**: `feedback_comments`, `observations`, `recommendations`
- **Categorical fields**: `engagement_type`, `engagement_status`, `aic_feedback`
- **Additional metrics**: `audit_rating`, `efficiency_score`, `quality_score`

### Sample Data Structure
```python
{
    'lob': 'Financial Services',
    'region': 'North America',
    'office': 'New York',
    'partner_id': 'PTR_1234',
    'manager_id': 'MGR_5678',
    'auditor_id': 'AUD_9012',
    'engagement_id': 'ENG_3456',
    'engagement_start_date': '2023-03-15',
    'engagement_end_date': '2023-05-20',
    'overall_score': 85.5,
    'audit_rating': 4.2,
    'engagement_type': 'Financial Audit',
    'aic_feedback': 'Positive',
    'feedback_comments': 'Excellent work on risk assessment...'
}
```

## 🧪 Testing and Validation

Run the comprehensive example to test all functionality:

```python
python examples/comprehensive_example.py
```

This will:
1. Generate sample data
2. Demonstrate all analysis capabilities
3. Create visualizations
4. Generate a comprehensive report
5. Export charts

## 📈 Performance Considerations

- **Caching**: Aggregation results are cached for improved performance
- **Memory**: Text analysis caches embeddings and similarity matrices
- **Scale**: Designed to handle datasets with 10,000+ engagements
- **Optimization**: Use date range filters for large datasets

### Performance Tips

```python
# Use date ranges for large datasets
recent_analysis = pipeline.analyze_hierarchy_performance(
    level='lob',
    date_range=('2023-01-01', '2023-12-31')
)

# Clear caches if memory usage is high
pipeline.hierarchy_analyzer.clear_cache()
pipeline.text_analyzer._similarity_cache.clear()
```

## 🔍 Advanced Features

### Custom Metrics
```python
# Add custom performance metrics
pipeline.data['custom_efficiency'] = (
    pipeline.data['quality_score'] * 0.6 +
    pipeline.data['efficiency_score'] * 0.4
)

# Use in analysis
custom_analysis = pipeline.analyze_hierarchy_performance(
    level='auditor_id',
    metric='custom_efficiency'
)
```

### Time Period Comparisons
```python
# Compare Q1 vs Q4 performance
comparison = pipeline.time_series_analyzer.compare_time_periods(
    metric='overall_score',
    period1_start='2023-01-01',
    period1_end='2023-03-31',
    period2_start='2023-10-01',
    period2_end='2023-12-31'
)
```

### Advanced Text Analysis
```python
# Semantic similarity using sentence transformers
similar_texts = pipeline.text_analyzer.find_similar_texts(
    target_text="Outstanding audit quality",
    text_column='feedback_comments',
    method='sentence_transformer',  # Requires sentence-transformers
    top_n=10
)
```

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
```bash
pip install -r requirements.txt
```

2. **NLTK Data Missing**: Download required NLTK data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

3. **Memory Issues**: Use date range filters or clear caches
```python
pipeline.hierarchy_analyzer.clear_cache()
```

4. **Dashboard Not Loading**: Check port availability
```python
pipeline.launch_dashboard(port=8051)  # Try different port
```

## 📝 License

This project is provided as an example implementation. Please ensure compliance with your organization's data policies when using with real audit data.

## 🤝 Contributing

Feel free to extend the pipeline with additional analysis capabilities:
- Additional hierarchy levels
- New performance metrics
- Advanced statistical tests
- Custom visualization components

## 📞 Support

For questions or issues:
1. Check the comprehensive example in `examples/comprehensive_example.py`
2. Review the main analysis script in `main_analysis.py`
3. Examine individual analyzer classes in `src/analytics/`

The pipeline is designed to be flexible and extensible for various audit data analysis needs.