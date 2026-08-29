"""
Simple Neural Network for text classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class SimpleTextClassifier(nn.Module):
    """Simple feedforward neural network for text classification."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 50,
        hidden_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.3
    ):
        """
        Initialize the simple neural network.
        
        Args:
            vocab_size: Size of the vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layer
            num_classes: Number of output classes
            dropout: Dropout rate for regularization
        """
        super(SimpleTextClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Hidden layers
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_classes)
        
        # Dropout and batch normalization
        self.dropout = nn.Dropout(dropout)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim // 2)
        
        print(f"Simple NN initialized: {vocab_size} vocab, {embedding_dim} embeddings, {hidden_dim} hidden")
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length)
            
        Returns:
            Dictionary with logits and (optionally) loss
        """
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # Global average pooling (mean over sequence length)
        pooled = embedded.mean(dim=1)  # (batch_size, embedding_dim)
        
        # Hidden layers with ReLU and dropout
        hidden1 = self.fc1(pooled)
        hidden1 = self.batch_norm1(hidden1)
        hidden1 = F.relu(hidden1)
        hidden1 = self.dropout(hidden1)
        
        hidden2 = self.fc2(hidden1)
        hidden2 = self.batch_norm2(hidden2)
        hidden2 = F.relu(hidden2)
        hidden2 = self.dropout(hidden2)
        
        # Output layer
        logits = self.fc3(hidden2)  # (batch_size, num_classes)
        
        return {'logits': logits}
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions without calculating loss.
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted class labels
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            predictions = torch.argmax(outputs['logits'], dim=-1)
        return predictions


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(
    vocab_size: int,
    embedding_dim: int = 50,
    hidden_dim: int = 64,
    num_classes: int = 4,
    dropout: float = 0.3
) -> SimpleTextClassifier:
    """
    Create a simple text classifier.
    
    Args:
        vocab_size: Size of the vocabulary
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of hidden layer
        num_classes: Number of output classes
        dropout: Dropout rate
        
    Returns:
        SimpleTextClassifier instance
    """
    model = SimpleTextClassifier(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout
    )
    return model
