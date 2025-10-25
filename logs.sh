#!/bin/bash
# Monitor logs

echo "Available logs:"
echo "  1. Server logs"
echo "  2. Diarization logs"
echo "  3. All logs (tail -f)"
echo ""
read -p "Choose (1-3): " choice

case $choice in
    1)
        echo "=== Server Logs (Ctrl+C to exit) ==="
        tail -f logs/server.log
        ;;
    2)
        echo "=== Diarization Logs (Ctrl+C to exit) ==="
        tail -f logs/diarization.log
        ;;
    3)
        echo "=== All Logs (Ctrl+C to exit) ==="
        tail -f logs/*.log
        ;;
    *)
        echo "Invalid choice"
        ;;
esac
