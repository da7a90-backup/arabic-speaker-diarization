#!/usr/bin/env python3
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import json

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return FileResponse("viewer_results.html")

@app.get("/api/audio")
async def get_audio(file: str):
    """Serve audio file with range request support"""
    audio_path = Path(file)
    if not audio_path.exists():
        return {"error": "Audio file not found"}
    return FileResponse(audio_path, media_type="audio/wav", headers={"Accept-Ranges": "bytes"})

@app.get("/api/file")
async def get_file(file: str):
    """Serve JSON files"""
    file_path = Path(file)
    if not file_path.exists():
        return {"error": "File not found"}
    
    with open(file_path, 'r') as f:
        return json.load(f)

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting Diarization Viewer Server...")
    print("📊 Open: http://YOUR_IP:8765/?audio=arabic1_preprocessed.wav&results=arabic1_preprocessed_results.json\n")
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")
