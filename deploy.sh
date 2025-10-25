#!/bin/bash
# Deployment script for Speaker Diarization System
# Usage: ./deploy.sh

echo "================================================"
echo "Speaker Diarization System - Deployment"
echo "================================================"

# Create directory structure
mkdir -p logs
mkdir -p audio_files
mkdir -p results

# Copy required files (you'll need these on the server)
REQUIRED_FILES=(
    "full_file_diarization.py"
    "server_dual.py"
    "viewer_results.html"
    "advanced_audio_preprocessor.py"
)

echo "Checking required files..."
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "❌ Missing: $file"
        exit 1
    fi
done
echo "✅ All required files present"

# Check Python dependencies
echo ""
echo "Checking Python dependencies..."
python3 -c "import torch, torchaudio, pyannote.audio, fastapi, uvicorn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Missing Python dependencies"
    echo "Install with:"
    echo "  pip3 install torch torchaudio --index-url https://download.pytorch.org/whl/cu121"
    echo "  pip3 install pyannote.audio==3.4.0 fastapi uvicorn noisereduce scipy"
    exit 1
fi
echo "✅ Python dependencies installed"

echo ""
echo "================================================"
echo "✅ Deployment ready!"
echo "================================================"
echo ""
echo "Quick start:"
echo "  1. Put audio files in: ./audio_files/"
echo "  2. Start system: ./start.sh"
echo "  3. Monitor logs: ./logs.sh"
echo ""
