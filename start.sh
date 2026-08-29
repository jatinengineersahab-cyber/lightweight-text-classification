#!/bin/bash

echo "============================================"
echo "Lightweight Text Classification - Quick Start"
echo "============================================"
echo ""

echo "Step 1: Navigate to project directory"
cd "$(dirname "$0")"
echo "Current directory: $(pwd)"
echo ""

echo "Step 2: Create virtual environment (if not exists)"
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created successfully!"
else
    echo "Virtual environment already exists."
fi
echo ""

echo "Step 3: Activate virtual environment"
source venv/bin/activate
echo "Virtual environment activated."
echo ""

echo "Step 4: Install dependencies"
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt
echo ""

echo "Step 5: Verify installation"
echo "Verifying Python packages..."
python -c "import torch; import fastapi; import pandas; print('All core dependencies installed successfully!')"
echo ""

echo "============================================"
echo "Setup Complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "1. Run data exploration: jupyter notebook notebooks/01_data_exploration.ipynb"
echo "2. Run model training: jupyter notebook notebooks/02_training.ipynb"
echo "3. Test the API: uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "For detailed instructions, see README.md"
echo "============================================"
