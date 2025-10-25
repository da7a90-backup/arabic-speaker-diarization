#!/bin/bash
# Stop Speaker Diarization System

echo "Stopping system..."

# Stop server
if [ -f logs/server.pid ]; then
    SERVER_PID=$(cat logs/server.pid)
    kill $SERVER_PID 2>/dev/null && echo "✅ Web server stopped" || echo "⚠️  Server not running"
    rm logs/server.pid
else
    pkill -f server_dual.py && echo "✅ Web server stopped" || echo "⚠️  Server not running"
fi

# Stop any running diarization
pkill -f full_file_diarization.py && echo "✅ Diarization stopped" || echo "⚠️  No diarization running"

echo ""
echo "System stopped"
