#!/bin/bash
# Start Speaker Diarization System

echo "Starting Speaker Diarization System..."

# Start web server
echo "Starting web server..."
nohup python3 server_dual.py > logs/server.log 2>&1 &
SERVER_PID=$!
echo $SERVER_PID > logs/server.pid
echo "✅ Web server started (PID: $SERVER_PID)"

# Get server IP
SERVER_IP=$(hostname -I | awk '{print $1}')
echo ""
echo "================================================"
echo "✅ System Running"
echo "================================================"
echo ""
echo "Web Viewer: http://${SERVER_IP}:8765/"
echo ""
echo "Process audio:"
echo "  python3 full_file_diarization.py audio_files/your_file.wav --batch-size 64 > logs/diarization.log 2>&1 &"
echo ""
echo "Monitor logs:"
echo "  ./logs.sh"
echo ""
echo "Stop system:"
echo "  ./stop.sh"
echo ""
