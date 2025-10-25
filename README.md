# Arabic Speaker Diarization System

Production-ready speaker diarization pipeline for Arabic audio with web-based timeline viewer.

## Features

- **48x realtime processing** (347 min audio → 7.2 min processing)
- **Handles 6+ hour files** without chunking
- **Multi-speaker overlap detection** with timeline visualization
- **Web-based interactive viewer** with dual timeline and playback controls
- **Optional audio preprocessing** for noisy recordings
- **Optimized for GPU** (RTX A6000 tested)

## Requirements

- **NVIDIA GPU** (16GB+ VRAM recommended)
- **Python 3.10+**
- **CUDA 12.1**
- **HuggingFace Account** with token

## Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/da7a90-backup/arabic-speaker-diarization.git
cd arabic-speaker-diarization
```

### 2. Install Dependencies
```bash
# PyTorch with CUDA support
pip3 install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Diarization and server dependencies
pip3 install pyannote.audio==3.4.0 fastapi uvicorn noisereduce scipy pyloudnorm
```

### 3. Get HuggingFace Token

1. Create account at [huggingface.co](https://huggingface.co)
2. Get token from [Settings → Access Tokens](https://huggingface.co/settings/tokens)
3. Accept terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

### 4. Deploy System
```bash
# Verify setup
./deploy.sh

# Start web server
./start.sh
```

### 5. Process Audio
```bash
# Put your audio files in audio_files/ directory
mkdir -p audio_files
cp your_audio.wav audio_files/

# Process with token
./process.sh audio_files/your_audio.wav --token hf_YourTokenHere

# Or with preprocessing for noisy audio
./process.sh audio_files/noisy_audio.wav --preprocess --token hf_YourTokenHere
```

## Usage

### Basic Processing
```bash
python3 full_file_diarization.py <audio_file> --token <hf_token> [OPTIONS]
```

**Required Arguments:**
- `audio_file` - Path to audio file (.wav, .mp3, etc.)
- `--token` - Your HuggingFace token (required)

**Optional Arguments:**
- `--preprocess` - Enable audio preprocessing (noise reduction, normalization)
- `--batch-size N` - Batch size for processing (default: 64, higher = faster but more VRAM)
- `-o, --output FILE` - Custom output filename

### Examples
```bash
# Basic processing
python3 full_file_diarization.py audio_files/interview.wav --token hf_xxx

# With preprocessing
python3 full_file_diarization.py audio_files/noisy.wav --token hf_xxx --preprocess

# Custom batch size (for more VRAM)
python3 full_file_diarization.py audio_files/long.wav --token hf_xxx --batch-size 128

# Custom output filename
python3 full_file_diarization.py audio.wav --token hf_xxx -o custom_results.json

# Run in background with logs
python3 full_file_diarization.py audio.wav --token hf_xxx > logs/processing.log 2>&1 &
```

### Using Helper Scripts
```bash
# Process with helper (easier)
./process.sh audio_files/interview.wav --token hf_xxx

# With preprocessing
./process.sh audio_files/noisy.wav --preprocess --token hf_xxx

# Monitor logs interactively
./logs.sh

# Stop all processes
./stop.sh
```

## Web Viewer

After processing, access the interactive viewer:
```
http://YOUR_SERVER_IP:8765/
```

**Features:**
- Dual timeline view (overview + detailed)
- Click timeline to jump to timestamp
- Playback speed controls (0.5x - 2x)
- Speaker color coding
- Overlap detection highlighting
- Real-time audio streaming

## Output Files

Processing generates three files:

1. **`<filename>_results.json`** - Metadata and statistics
```json
   {
     "duration": 20820.0,
     "num_speakers": 4,
     "num_segments": 1247,
     "overlap_segments": 89,
     "processing_time_seconds": 432.5,
     "speedup_vs_realtime": 48.13
   }
```

2. **`<filename>_segments.json`** - Detailed segment data
```json
   [
     {
       "start": 0.5,
       "end": 3.2,
       "speaker": "SPEAKER_00",
       "is_overlap": false,
       "overlapping_with": []
     }
   ]
```

3. **`<filename>.rttm`** - Standard RTTM format for research/benchmarking

## System Management

### Start System
```bash
./start.sh
```
Starts the web server on port 8765

### Monitor Logs
```bash
./logs.sh
# Choose:
#   1. Server logs
#   2. Diarization logs
#   3. All logs

# Or directly:
tail -f logs/server.log
tail -f logs/diarization.log
```

### Stop System
```bash
./stop.sh
```
Stops web server and all diarization processes

### Check Status
```bash
# Check if server is running
ps aux | grep server_dual

# Check processing jobs
ps aux | grep full_file_diarization
```

## Performance

### Benchmarks (RTX A6000, 48GB VRAM)

| Duration | Processing Time | Speedup |
|----------|----------------|---------|
| 58 min   | 1.2 min        | 48x     |
| 347 min  | 7.2 min        | 48x     |
| 6+ hours | ~8 min         | 48x     |

**Factors affecting speed:**
- GPU VRAM (more = larger batches)
- CPU cores (16+ recommended)
- Audio duration (scales linearly)

### Optimization Tips
```bash
# For 48GB VRAM (RTX A6000)
--batch-size 128

# For 24GB VRAM (RTX 3090/4090)
--batch-size 64

# For 16GB VRAM
--batch-size 32

# For CPU-heavy servers
# Edit full_file_diarization.py:
torch.set_num_threads(32)  # Adjust based on your CPU cores
```

## Audio Preprocessing

Use `--preprocess` for recordings with:
- Background noise
- Music/ambient sound
- Poor recording quality
- Echo/reverb

**Preprocessing applies:**
- Noise reduction (spectral gating)
- Loudness normalization (-23 LUFS)
- High-pass filtering (80Hz)
```bash
./process.sh noisy_audio.wav --preprocess --token hf_xxx
```

## Troubleshooting

### Token Errors
```bash
# Error: "401 Client Error: Unauthorized"
# Solution: Check your token and accept terms
https://huggingface.co/pyannote/speaker-diarization-3.1
```

### Out of Memory
```bash
# Reduce batch size
python3 full_file_diarization.py audio.wav --token hf_xxx --batch-size 32
```

### Slow Processing
```bash
# Check GPU usage
nvidia-smi

# Check if using GPU
# Should see: "Pipeline on cuda with 48GB VRAM"
```

### Server Won't Start
```bash
# Check if port 8765 is in use
lsof -i :8765

# Kill existing process
pkill -f server_dual
./start.sh
```

## Architecture

### Backend
- **Diarization**: pyannote.audio 3.4 with custom configuration
- **Embeddings**: SpeechBrain ECAPA-TDNN (via pipeline)
- **VAD**: pyannote segmentation-3.0
- **Clustering**: Agglomerative clustering with optimized thresholds

### Server
- **Framework**: FastAPI
- **Streaming**: HTTP range requests for efficient audio delivery
- **Port**: 8765

### Frontend
- **UI**: Vanilla JavaScript (no framework dependencies)
- **Rendering**: HTML5 Canvas for timelines
- **Audio**: Web Audio API

## Project Structure
```
arabic-speaker-diarization/
├── full_file_diarization.py      # Main diarization script
├── server_dual.py                 # FastAPI web server
├── viewer_results.html            # Interactive web viewer
├── advanced_audio_preprocessor.py # Audio preprocessing
├── deploy.sh                      # Deployment verification
├── start.sh                       # Start system
├── stop.sh                        # Stop system
├── process.sh                     # Process audio helper
├── logs.sh                        # Log monitoring
├── audio_files/                   # Input audio directory
├── logs/                          # Log files
└── README.md                      # This file
```

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## License

MIT License - see LICENSE file for details

## Support

- **Issues**: [GitHub Issues](https://github.com/da7a90-backup/arabic-speaker-diarization/issues)
- **Pyannote Docs**: [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- **HuggingFace**: [pyannote models](https://huggingface.co/pyannote)

## Acknowledgments

- [pyannote.audio](https://github.com/pyannote/pyannote-audio) - Speaker diarization toolkit
- [SpeechBrain](https://speechbrain.github.io/) - ECAPA-TDNN embeddings
- [HuggingFace](https://huggingface.co/) - Model hosting

---

**Made with ❤️ for Arabic audio processing**
