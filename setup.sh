#!/bin/bash
# Setup script for local development

echo "Setting up Excavator Frame Prediction project..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p checkpoints
mkdir -p runs
mkdir -p visualizations
mkdir -p evaluation_results

echo ""
echo "Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To train the model:"
echo "  python src/train.py --config config.yaml"
echo ""
echo "For Google Colab, open excavator_frame_prediction.ipynb"
