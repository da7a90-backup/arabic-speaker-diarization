#!/bin/bash
# Process audio file helper

if [ $# -eq 0 ]; then
    echo "Usage: ./process.sh <audio_file.wav> [--preprocess] [--token YOUR_TOKEN]"
    echo ""
    echo "Examples:"
    echo "  ./process.sh audio_files/interview.wav --token hf_xxx"
    echo "  ./process.sh audio_files/noisy.wav --preprocess --token hf_xxx"
    exit 1
fi

AUDIO_FILE=$1
shift  # Remove first argument
ARGS="$@"  # Capture remaining arguments

if [ ! -f "$AUDIO_FILE" ]; then
    echo "❌ File not found: $AUDIO_FILE"
    exit 1
fi

# Check if token is provided
if [[ ! "$ARGS" =~ --token ]]; then
    echo "❌ ERROR: --token parameter required"
    echo ""
    echo "Usage: ./process.sh <audio_file> --token YOUR_HF_TOKEN [--preprocess]"
    echo ""
    echo "Get token from: https://huggingface.co/settings/tokens"
    exit 1
fi

BASENAME=$(basename "$AUDIO_FILE" .wav)
LOG_FILE="logs/${BASENAME}_$(date +%Y%m%d_%H%M%S).log"

echo "Processing: $AUDIO_FILE"
echo "Log file: $LOG_FILE"
echo ""

nohup python3 full_file_diarization.py "$AUDIO_FILE" $ARGS --batch-size 64 > "$LOG_FILE" 2>&1 &
PID=$!

echo "✅ Started processing (PID: $PID)"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_FILE"
echo ""
