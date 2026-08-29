"""
Entry point for Hugging Face Spaces deployment.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.api.main import app

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))  # Default to 7860 for Hugging Face Spaces
    uvicorn.run(app, host="0.0.0.0", port=port)
