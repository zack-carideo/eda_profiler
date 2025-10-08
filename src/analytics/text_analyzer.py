"""
Text analytics features for audit engagement feedback analysis.
Provides sentiment analysis, text similarity, topic modeling, and text feature engineering.
"""

import pandas as pd
import numpy as np
import re
import warnings
from typing import Dict, List, Optional, Union, Tuple, Any
from collections import Counter

# Text processing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

# Sentiment analysis
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# TF-IDF and similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans

# Sentence transformers for semantic similarity (optional)
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

warnings.filterwarnings('ignore')


class TextAnalyzer:
    """Comprehensive text analytics for audit feedback."""

    def __init__(self, data: pd.DataFrame, text_columns: List[str] = None):
        """
        Initialize with audit data.

        Args:
            data: DataFrame with audit engagement data
            text_columns: List of text columns to analyze
        """
        self.data = data.copy()
        self.text_columns = text_columns or self._identify_text_columns()

        # Initialize NLP tools
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.lemmatizer = WordNetLemmatizer()

        # Download required NLTK data
        self._download_nltk_requirements()

        # Initialize caches
        self._sentiment_cache = {}
        self._tfidf_cache = {}
        self._similarity_cache = {}

        # Initialize sentence transformer if available
        self.sentence_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception:
                self.sentence_model = None

    def _download_nltk_requirements(self):
        """Download required NLTK data."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)

        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)

    def _identify_text_columns(self) -> List[str]:
        """Identify text columns in the data."""
        text_columns = []
        potential_text_cols = [
            'feedback_comments', 'observations', 'recommendations',
            'comments', 'notes', 'description', 'feedback'
        ]

        for col in self.data.columns:
            if col.lower() in [c.lower() for c in potential_text_cols]:
                text_columns.append(col)
            elif self.data[col].dtype == 'object' and col not in ['lob', 'region', 'office']:
                # Check if column contains substantial text (average length > 20 chars)
                avg_length = self.data[col].astype(str).str.len().mean()
                if avg_length > 20:
                    text_columns.append(col)

        return text_columns

    def preprocess_text(self, text: str, remove_stopwords: bool = True) -> str:
        """
        Preprocess text for analysis.

        Args:
            text: Input text
            remove_stopwords: Whether to remove stopwords

        Returns:
            Preprocessed text
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords if requested
        if remove_stopwords:
            stop_words = set(stopwords.words('english'))
            tokens = [token for token in tokens if token not in stop_words]

        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]

        # Filter short words
        tokens = [token for token in tokens if len(token) > 2]

        return ' '.join(tokens)

    def analyze_sentiment(
        self,
        text_column: str,
        method: str = 'vader',
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        date_range: Tuple[str, str] = None
    ) -> Dict[str, Any]:
        """
        Analyze sentiment of text data.

        Args:
            text_column: Column containing text to analyze
            method: Sentiment analysis method ('vader', 'textblob', 'both')
            hierarchy_level: Optional hierarchy level for aggregation
            hierarchy_id: Optional specific entity ID for filtering
            date_range: Optional date range filter

        Returns:
            Dictionary with sentiment analysis results
        """
        if text_column not in self.data.columns:
            return {'error': f'Text column {text_column} not found in data'}

        # Apply filters
        data = self.data.copy()

        # Apply hierarchy filter
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]
            elif f'{hierarchy_level}_id' in data.columns:
                data = data[data[f'{hierarchy_level}_id'] == hierarchy_id]

        # Apply date filter
        if date_range:
            start_date, end_date = date_range
            if 'engagement_start_date' in data.columns:
                data = data[
                    (data['engagement_start_date'] >= start_date) &
                    (data['engagement_start_date'] <= end_date)
                ]

        if data.empty:
            return {'error': 'No data available for analysis'}

        # Calculate sentiment scores
        sentiment_results = []

        for idx, text in data[text_column].items():
            if pd.isna(text) or not isinstance(text, str):
                continue

            result = {'index': idx, 'text': text[:100] + '...' if len(text) > 100 else text}

            if method in ['vader', 'both']:
                vader_scores = self.vader_analyzer.polarity_scores(text)
                result.update({
                    'vader_positive': vader_scores['pos'],
                    'vader_negative': vader_scores['neg'],
                    'vader_neutral': vader_scores['neu'],
                    'vader_compound': vader_scores['compound']
                })

                # Classify sentiment based on compound score
                if vader_scores['compound'] >= 0.05:
                    result['vader_sentiment'] = 'positive'
                elif vader_scores['compound'] <= -0.05:
                    result['vader_sentiment'] = 'negative'
                else:
                    result['vader_sentiment'] = 'neutral'

            if method in ['textblob', 'both']:
                blob = TextBlob(text)
                result.update({
                    'textblob_polarity': blob.sentiment.polarity,
                    'textblob_subjectivity': blob.sentiment.subjectivity
                })

                # Classify sentiment based on polarity
                if blob.sentiment.polarity > 0.1:
                    result['textblob_sentiment'] = 'positive'
                elif blob.sentiment.polarity < -0.1:
                    result['textblob_sentiment'] = 'negative'
                else:
                    result['textblob_sentiment'] = 'neutral'

            sentiment_results.append(result)

        if not sentiment_results:
            return {'error': 'No valid text data for sentiment analysis'}

        sentiment_df = pd.DataFrame(sentiment_results)

        # Aggregate by hierarchy level if specified
        aggregated_results = {}
        if hierarchy_level and hierarchy_level in data.columns:
            # Merge with original data to get hierarchy information
            data_with_sentiment = data.reset_index().merge(
                sentiment_df, left_index=True, right_on='index', how='inner'
            )

            if method in ['vader', 'both']:
                vader_agg = data_with_sentiment.groupby(hierarchy_level).agg({
                    'vader_positive': ['mean', 'std'],
                    'vader_negative': ['mean', 'std'],
                    'vader_neutral': ['mean', 'std'],
                    'vader_compound': ['mean', 'std']
                }).round(4)

                # Flatten column names
                vader_agg.columns = [f"{col[0]}_{col[1]}" for col in vader_agg.columns]
                aggregated_results['vader'] = vader_agg.reset_index().to_dict('records')

                # Sentiment distribution by hierarchy
                sentiment_dist = data_with_sentiment.groupby([hierarchy_level, 'vader_sentiment']).size().unstack(fill_value=0)
                sentiment_dist_pct = sentiment_dist.div(sentiment_dist.sum(axis=1), axis=0) * 100
                aggregated_results['vader_distribution'] = sentiment_dist_pct.reset_index().to_dict('records')

            if method in ['textblob', 'both']:
                textblob_agg = data_with_sentiment.groupby(hierarchy_level).agg({
                    'textblob_polarity': ['mean', 'std'],
                    'textblob_subjectivity': ['mean', 'std']
                }).round(4)

                textblob_agg.columns = [f"{col[0]}_{col[1]}" for col in textblob_agg.columns]
                aggregated_results['textblob'] = textblob_agg.reset_index().to_dict('records')

        # Overall sentiment statistics
        overall_stats = {}
        if method in ['vader', 'both']:
            overall_stats['vader'] = {
                'mean_compound': sentiment_df['vader_compound'].mean(),
                'std_compound': sentiment_df['vader_compound'].std(),
                'sentiment_distribution': sentiment_df['vader_sentiment'].value_counts().to_dict()
            }

        if method in ['textblob', 'both']:
            overall_stats['textblob'] = {
                'mean_polarity': sentiment_df['textblob_polarity'].mean(),
                'mean_subjectivity': sentiment_df['textblob_subjectivity'].mean(),
                'sentiment_distribution': sentiment_df['textblob_sentiment'].value_counts().to_dict()
            }

        return {
            'method': method,
            'text_column': text_column,
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'total_texts_analyzed': len(sentiment_results),
            'overall_stats': overall_stats,
            'aggregated_results': aggregated_results,
            'detailed_results': sentiment_df.to_dict('records')
        }

    def find_similar_texts(
        self,
        target_text: str,
        text_column: str,
        method: str = 'tfidf',
        top_n: int = 10,
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        min_similarity: float = 0.1
    ) -> Dict[str, Any]:
        """
        Find texts similar to a target text.

        Args:
            target_text: Text to find similarities for
            text_column: Column containing texts to search
            method: Similarity method ('tfidf', 'sentence_transformer')
            top_n: Number of top similar texts to return
            hierarchy_level: Optional hierarchy level filter
            hierarchy_id: Optional specific entity ID
            min_similarity: Minimum similarity threshold

        Returns:
            Dictionary with similarity results
        """
        if text_column not in self.data.columns:
            return {'error': f'Text column {text_column} not found in data'}

        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]

        if data.empty:
            return {'error': 'No data available for similarity analysis'}

        # Get valid texts
        texts = data[text_column].dropna().astype(str).tolist()
        indices = data[text_column].dropna().index.tolist()

        if not texts:
            return {'error': 'No valid texts for similarity analysis'}

        # Calculate similarities
        if method == 'tfidf':
            # Preprocess texts
            processed_texts = [self.preprocess_text(text) for text in texts]
            processed_target = self.preprocess_text(target_text)

            # Create TF-IDF vectors
            vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
            all_texts = [processed_target] + processed_texts

            try:
                tfidf_matrix = vectorizer.fit_transform(all_texts)
                target_vector = tfidf_matrix[0]
                text_vectors = tfidf_matrix[1:]

                # Calculate cosine similarities
                similarities = cosine_similarity(target_vector, text_vectors).flatten()

            except Exception as e:
                return {'error': f'TF-IDF similarity calculation failed: {str(e)}'}

        elif method == 'sentence_transformer' and self.sentence_model:
            try:
                # Encode texts
                target_embedding = self.sentence_model.encode([target_text])
                text_embeddings = self.sentence_model.encode(texts)

                # Calculate cosine similarities
                similarities = cosine_similarity(target_embedding, text_embeddings).flatten()

            except Exception as e:
                return {'error': f'Sentence transformer similarity calculation failed: {str(e)}'}

        else:
            return {'error': f'Invalid similarity method: {method} or sentence transformers not available'}

        # Create results
        similarity_results = []
        for i, (idx, text, similarity) in enumerate(zip(indices, texts, similarities)):
            if similarity >= min_similarity:
                similarity_results.append({
                    'index': idx,
                    'text': text[:200] + '...' if len(text) > 200 else text,
                    'similarity_score': round(similarity, 4),
                    'rank': i + 1
                })

        # Sort by similarity and take top N
        similarity_results.sort(key=lambda x: x['similarity_score'], reverse=True)
        top_results = similarity_results[:top_n]

        # Statistics
        stats = {
            'total_texts_compared': len(texts),
            'texts_above_threshold': len(similarity_results),
            'mean_similarity': np.mean(similarities),
            'max_similarity': np.max(similarities),
            'min_similarity': np.min(similarities),
            'method': method,
            'target_text_preview': target_text[:200] + '...' if len(target_text) > 200 else target_text
        }

        return {
            'stats': stats,
            'top_similar_texts': top_results,
            'all_similarities': similarity_results
        }

    def cluster_similar_texts(
        self,
        text_column: str,
        n_clusters: int = 5,
        method: str = 'tfidf',
        hierarchy_level: str = None,
        hierarchy_id: str = None
    ) -> Dict[str, Any]:
        """
        Cluster similar texts to identify themes.

        Args:
            text_column: Column containing texts to cluster
            n_clusters: Number of clusters
            method: Clustering method ('tfidf', 'sentence_transformer')
            hierarchy_level: Optional hierarchy level filter
            hierarchy_id: Optional specific entity ID

        Returns:
            Dictionary with clustering results
        """
        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]

        if data.empty:
            return {'error': 'No data available for clustering'}

        # Get valid texts
        text_data = data[text_column].dropna()
        texts = text_data.astype(str).tolist()
        indices = text_data.index.tolist()

        if len(texts) < n_clusters:
            return {'error': f'Not enough texts for {n_clusters} clusters. Found {len(texts)} texts.'}

        # Create embeddings/vectors
        if method == 'tfidf':
            processed_texts = [self.preprocess_text(text) for text in texts]
            vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))

            try:
                text_vectors = vectorizer.fit_transform(processed_texts)
                feature_names = vectorizer.get_feature_names_out()
            except Exception as e:
                return {'error': f'TF-IDF vectorization failed: {str(e)}'}

        elif method == 'sentence_transformer' and self.sentence_model:
            try:
                text_vectors = self.sentence_model.encode(texts)
                feature_names = None
            except Exception as e:
                return {'error': f'Sentence transformer encoding failed: {str(e)}'}

        else:
            return {'error': f'Invalid clustering method: {method}'}

        # Perform clustering
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(text_vectors)
        except Exception as e:
            return {'error': f'Clustering failed: {str(e)}'}

        # Organize results by cluster
        cluster_results = {}
        for i in range(n_clusters):
            cluster_indices = [j for j, label in enumerate(cluster_labels) if label == i]
            cluster_texts = [texts[j] for j in cluster_indices]
            cluster_original_indices = [indices[j] for j in cluster_indices]

            # Get top terms for TF-IDF method
            top_terms = []
            if method == 'tfidf' and feature_names is not None:
                cluster_center = kmeans.cluster_centers_[i]
                top_indices = cluster_center.argsort()[-10:][::-1]
                top_terms = [feature_names[idx] for idx in top_indices]

            cluster_results[f'cluster_{i}'] = {
                'size': len(cluster_texts),
                'percentage': (len(cluster_texts) / len(texts)) * 100,
                'top_terms': top_terms,
                'sample_texts': cluster_texts[:3],  # Show first 3 texts as samples
                'all_indices': cluster_original_indices
            }

        # Overall statistics
        cluster_sizes = [len([j for j, label in enumerate(cluster_labels) if label == i])
                        for i in range(n_clusters)]

        stats = {
            'total_texts_clustered': len(texts),
            'n_clusters': n_clusters,
            'method': method,
            'cluster_sizes': cluster_sizes,
            'largest_cluster_size': max(cluster_sizes),
            'smallest_cluster_size': min(cluster_sizes),
            'silhouette_score': None  # Could add silhouette analysis here
        }

        return {
            'stats': stats,
            'clusters': cluster_results,
            'cluster_assignments': list(zip(indices, cluster_labels))
        }

    def extract_key_phrases(
        self,
        text_column: str,
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        top_n: int = 20,
        ngram_range: Tuple[int, int] = (1, 3)
    ) -> Dict[str, Any]:
        """
        Extract key phrases using TF-IDF.

        Args:
            text_column: Column containing texts to analyze
            hierarchy_level: Optional hierarchy level filter
            hierarchy_id: Optional specific entity ID
            top_n: Number of top phrases to return
            ngram_range: N-gram range for phrase extraction

        Returns:
            Dictionary with key phrases
        """
        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]

        if data.empty:
            return {'error': 'No data available for key phrase extraction'}

        # Get valid texts
        texts = data[text_column].dropna().astype(str).tolist()

        if not texts:
            return {'error': 'No valid texts for analysis'}

        # Preprocess texts
        processed_texts = [self.preprocess_text(text, remove_stopwords=True) for text in texts]

        # Extract key phrases using TF-IDF
        try:
            vectorizer = TfidfVectorizer(
                max_features=1000,
                ngram_range=ngram_range,
                min_df=2,  # Phrase must appear in at least 2 documents
                max_df=0.8  # Phrase must appear in less than 80% of documents
            )

            tfidf_matrix = vectorizer.fit_transform(processed_texts)
            feature_names = vectorizer.get_feature_names_out()

            # Calculate mean TF-IDF scores for each phrase
            mean_scores = np.mean(tfidf_matrix, axis=0).A1
            phrase_scores = list(zip(feature_names, mean_scores))

            # Sort by score and take top N
            top_phrases = sorted(phrase_scores, key=lambda x: x[1], reverse=True)[:top_n]

        except Exception as e:
            return {'error': f'Key phrase extraction failed: {str(e)}'}

        # Calculate phrase frequency
        phrase_frequency = {}
        for text in processed_texts:
            for phrase, _ in top_phrases:
                if phrase in text:
                    phrase_frequency[phrase] = phrase_frequency.get(phrase, 0) + 1

        # Create results
        key_phrases = []
        for phrase, tfidf_score in top_phrases:
            key_phrases.append({
                'phrase': phrase,
                'tfidf_score': round(tfidf_score, 4),
                'frequency': phrase_frequency.get(phrase, 0),
                'document_percentage': round((phrase_frequency.get(phrase, 0) / len(texts)) * 100, 2)
            })

        return {
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'total_texts_analyzed': len(texts),
            'ngram_range': ngram_range,
            'key_phrases': key_phrases
        }

    def calculate_text_features(
        self,
        text_column: str,
        hierarchy_level: str = None
    ) -> Dict[str, Any]:
        """
        Calculate various text features (length, complexity, readability).

        Args:
            text_column: Column containing texts to analyze
            hierarchy_level: Optional hierarchy level for aggregation

        Returns:
            Dictionary with text feature analysis
        """
        if text_column not in self.data.columns:
            return {'error': f'Text column {text_column} not found in data'}

        data = self.data.copy()
        text_features = []

        for idx, text in data[text_column].items():
            if pd.isna(text) or not isinstance(text, str):
                continue

            # Basic features
            char_count = len(text)
            word_count = len(text.split())
            sentence_count = len(sent_tokenize(text))
            avg_word_length = np.mean([len(word) for word in text.split()]) if word_count > 0 else 0
            avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0

            # Readability metrics (simplified)
            flesch_score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * (avg_word_length / word_count * 100)) if word_count > 0 else 0

            # Complexity metrics
            unique_words = len(set(text.lower().split()))
            lexical_diversity = unique_words / word_count if word_count > 0 else 0

            features = {
                'index': idx,
                'char_count': char_count,
                'word_count': word_count,
                'sentence_count': sentence_count,
                'avg_word_length': round(avg_word_length, 2),
                'avg_sentence_length': round(avg_sentence_length, 2),
                'flesch_score': round(flesch_score, 2),
                'unique_words': unique_words,
                'lexical_diversity': round(lexical_diversity, 4)
            }

            text_features.append(features)

        if not text_features:
            return {'error': 'No valid text data for feature calculation'}

        features_df = pd.DataFrame(text_features)

        # Aggregate by hierarchy level if specified
        aggregated_features = {}
        if hierarchy_level and hierarchy_level in data.columns:
            data_with_features = data.reset_index().merge(
                features_df, left_index=True, right_on='index', how='inner'
            )

            numeric_features = ['char_count', 'word_count', 'sentence_count',
                              'avg_word_length', 'avg_sentence_length', 'flesch_score',
                              'unique_words', 'lexical_diversity']

            agg_results = data_with_features.groupby(hierarchy_level)[numeric_features].agg([
                'mean', 'std', 'min', 'max', 'median'
            ]).round(4)

            # Flatten column names
            agg_results.columns = [f"{col[0]}_{col[1]}" for col in agg_results.columns]
            aggregated_features = agg_results.reset_index().to_dict('records')

        # Overall statistics
        overall_stats = {}
        for feature in ['char_count', 'word_count', 'sentence_count', 'avg_word_length',
                       'avg_sentence_length', 'flesch_score', 'unique_words', 'lexical_diversity']:
            overall_stats[feature] = {
                'mean': round(features_df[feature].mean(), 4),
                'std': round(features_df[feature].std(), 4),
                'min': round(features_df[feature].min(), 4),
                'max': round(features_df[feature].max(), 4),
                'median': round(features_df[feature].median(), 4)
            }

        return {
            'text_column': text_column,
            'hierarchy_level': hierarchy_level,
            'total_texts_analyzed': len(text_features),
            'overall_stats': overall_stats,
            'aggregated_features': aggregated_features,
            'detailed_features': features_df.to_dict('records')
        }


def main():
    """Example usage of TextAnalyzer."""
    pass


if __name__ == "__main__":
    main()