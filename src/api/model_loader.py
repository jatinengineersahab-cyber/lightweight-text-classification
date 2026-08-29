"""
Model loading utilities for the API.
"""

import torch
import sys
import os
import pickle
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    from src.models.simple_nn import create_model
except ImportError:
    from models.simple_nn import create_model


class ModelLoader:
    """Class to load and manage the trained model and processor."""
    
    def __init__(
        self,
        model_path: str = None,
        processor_path: str = None,
        device: str = None
    ):
        """Initialize the model loader."""
        # Set default paths
        if model_path is None:
            model_path = str(Path(__file__).parent.parent.parent / 'models' / 'model_for_deployment.pt')
        if processor_path is None:
            processor_path = str(Path(__file__).parent.parent.parent / 'models' / 'text_processor.pkl')
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.model_path = model_path
        self.processor_path = processor_path
        self.model = None
        self.processor = None
        self.label_mapping = {
            0: 'World',
            1: 'Sports',
            2: 'Business',
            3: 'Sci/Tech'
        }
        
        print(f"ModelLoader initialized with device: {self.device}")
    
    def load_model(self) -> None:
        """Load the trained model."""
        try:
            # Check if model file exists
            if not Path(self.model_path).exists():
                print(f"Model file not found at {self.model_path}")
                print("Creating a new untrained model for demonstration...")
                # Create untrained model for demonstration
                self.model = create_model(
                    vocab_size=3002,  # Default vocab size
                    embedding_dim=32,
                    hidden_dim=64,
                    num_classes=4,
                    dropout=0.3
                )
                self.model = self.model.to(self.device)
                self.model.eval()
                print("Untrained model created (for demonstration only)")
                return
            
            print(f"Loading model from {self.model_path}...")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Get model configuration
            model_config = checkpoint.get('model_config', {})
            vocab_size = model_config.get('vocab_size', 3002)
            embedding_dim = model_config.get('embedding_dim', 32)
            hidden_dim = model_config.get('hidden_dim', 64)
            num_classes = model_config.get('num_classes', 4)
            dropout = model_config.get('dropout', 0.3)
            
            # Create model
            self.model = create_model(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                dropout=dropout
            )
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded successfully on {self.device}")
            print(f"Model accuracy from checkpoint: {checkpoint.get('test_accuracy', 'N/A')}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_processor(self) -> None:
        """Load the text processor."""
        try:
            # Check if processor file exists
            if not Path(self.processor_path).exists():
                print(f"Processor not found at {self.processor_path}")
                print("Creating new processor for demonstration...")
                # Create new processor for demonstration
                from src.preprocessing.text_processor import TextProcessor
                self.processor = TextProcessor(
                    max_vocab_size=3000,
                    max_sequence_length=50
                )
                print("New processor created (for demonstration only)")
                return
            
            print(f"Loading processor from {self.processor_path}...")
            from src.preprocessing.text_processor import TextProcessor
            self.processor = TextProcessor.load_processor(self.processor_path)
            print("Processor loaded successfully")
        except Exception as e:
            print(f"Error loading processor: {e}")
            # Fallback to creating new processor
            print("Creating fallback processor...")
            from src.preprocessing.text_processor import TextProcessor
            self.processor = TextProcessor(
                max_vocab_size=3000,
                max_sequence_length=50
            )
            print("Fallback processor created")
    
    def load_all(self) -> None:
        """Load both model and processor."""
        self.load_processor()
        self.load_model()
        print("Model and processor loaded successfully!")
    
    def is_loaded(self) -> bool:
        """Check if model and processor are loaded."""
        return self.model is not None and self.processor is not None
    
    def get_device(self) -> str:
        """Get the device the model is loaded on."""
        return self.device
    
    def get_label_mapping(self) -> dict:
        """Get the label mapping."""
        return self.label_mapping


# Global model loader instance
_model_loader = None


def get_model_loader() -> ModelLoader:
    """Get the global model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
        _model_loader.load_all()
    return _model_loader


def initialize_model_loader(
    model_path: str = None,
    processor_path: str = None,
    device: str = None
) -> ModelLoader:
    """Initialize the global model loader with custom paths."""
    global _model_loader
    _model_loader = ModelLoader(model_path, processor_path, device)
    _model_loader.load_all()
    return _model_loader
