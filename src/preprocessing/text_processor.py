"""
Lightweight text preprocessing for neural network classification.
"""

import re
import string
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import numpy as np


class TextProcessor:
    """Lightweight text processor for neural network input."""
    
    def __init__(self, max_vocab_size: int = 5000, max_sequence_length: int = 100):
        """
        Initialize the text processor.
        
        Args:
            max_vocab_size: Maximum vocabulary size
            max_sequence_length: Maximum sequence length for padding
        """
        self.max_vocab_size = max_vocab_size
        self.max_sequence_length = max_sequence_length
        self.word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx_to_word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2
        
        # Download NLTK data if needed
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Cleaned text string
            
        Returns:
            List of tokens
        """
        tokens = word_tokenize(text)
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        return tokens
    
    def build_vocabulary(self, texts: List[str]) -> None:
        """
        Build vocabulary from text corpus.
        
        Args:
            texts: List of text strings
        """
        word_freq = Counter()
        
        for text in texts:
            cleaned = self.clean_text(text)
            tokens = self.tokenize(cleaned)
            word_freq.update(tokens)
        
        # Keep most frequent words
        most_common = word_freq.most_common(self.max_vocab_size - 2)
        
        for word, _ in most_common:
            if word not in self.word_to_idx:
                self.word_to_idx[word] = self.vocab_size
                self.idx_to_word[self.vocab_size] = word
                self.vocab_size += 1
        
        print(f"Vocabulary built with {self.vocab_size} words")
    
    def text_to_sequence(self, text: str) -> List[int]:
        """
        Convert text to sequence of indices.
        
        Args:
            text: Input text string
            
        Returns:
            List of word indices
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        sequence = [self.word_to_idx.get(token, 1) for token in tokens]  # 1 = <UNK>
        return sequence
    
    def pad_sequence(self, sequence: List[int]) -> List[int]:
        """
        Pad or truncate sequence to max_length.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Padded sequence
        """
        if len(sequence) >= self.max_sequence_length:
            return sequence[:self.max_sequence_length]
        else:
            return sequence + [0] * (self.max_sequence_length - len(sequence))  # 0 = <PAD>
    
    def texts_to_sequences(self, texts: List[str]) -> np.ndarray:
        """
        Convert multiple texts to padded sequences.
        
        Args:
            texts: List of text strings
            
        Returns:
            NumPy array of shape (len(texts), max_sequence_length)
        """
        sequences = []
        for text in texts:
            seq = self.text_to_sequence(text)
            padded = self.pad_sequence(seq)
            sequences.append(padded)
        return np.array(sequences)
    
    def save_processor(self, filepath: str) -> None:
        """Save processor to disk."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word_to_idx': self.word_to_idx,
                'idx_to_word': self.idx_to_word,
                'vocab_size': self.vocab_size,
                'max_vocab_size': self.max_vocab_size,
                'max_sequence_length': self.max_sequence_length
            }, f)
        print(f"Processor saved to {filepath}")
    
    @classmethod
    def load_processor(cls, filepath: str) -> 'TextProcessor':
        """Load processor from disk."""
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        processor = cls(
            max_vocab_size=data['max_vocab_size'],
            max_sequence_length=data['max_sequence_length']
        )
        processor.word_to_idx = data['word_to_idx']
        processor.idx_to_word = data['idx_to_word']
        processor.vocab_size = data['vocab_size']
        
        print(f"Processor loaded from {filepath}")
        return processor
