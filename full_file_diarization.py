import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pathlib import Path
import json
import logging
import argparse
from datetime import datetime
import time
import os

try:
    from advanced_audio_preprocessor import AudioPreprocessor
    HAS_PREPROCESSOR = True
except:
    HAS_PREPROCESSOR = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def detect_overlaps(segments):
    """Detect overlaps"""
    for i, seg in enumerate(segments):
        overlapping_with = []
        for j, other_seg in enumerate(segments):
            if i != j and seg['start'] < other_seg['end'] and seg['end'] > other_seg['start']:
                if other_seg['speaker'] not in overlapping_with:
                    overlapping_with.append(other_seg['speaker'])
        seg['is_overlap'] = len(overlapping_with) > 0
        seg['overlapping_with'] = overlapping_with
    return segments

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', help='Path to audio file')
    parser.add_argument('--token', '--hf-token', required=True, help='HuggingFace token')
    parser.add_argument('--preprocess', action='store_true', help='Enable audio preprocessing')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for processing')
    parser.add_argument('-o', '--output', help='Output filename')
    args = parser.parse_args()
    
    audio_path = args.audio
    if not Path(audio_path).exists():
        logger.error(f"File not found: {audio_path}")
        return
    
    if args.preprocess and HAS_PREPROCESSOR:
        logger.info("🎵 Preprocessing audio...")
        preprocessor = AudioPreprocessor()
        audio_path = Path(audio_path).stem + "_preprocessed.wav"
        preprocessor.process(args.audio, audio_path)
        logger.info(f"✅ Preprocessed: {audio_path}\n")
    
    # CPU Threading optimization
    logger.info("🔧 Optimizing CPU threading (64 threads for 124 vCPUs)...")
    torch.set_num_threads(16)
    os.environ['OMP_NUM_THREADS'] = '16'
    os.environ['MKL_NUM_THREADS'] = '16'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create custom config with larger batch size
    logger.info(f"📦 Creating config with batch_size={args.batch_size}...")
    config_path = Path("optimized_config.yaml")
    config_yaml = f"""version: 3.1.0
pipeline:
  name: pyannote.audio.pipelines.SpeakerDiarization
  params:
    clustering: AgglomerativeClustering
    embedding: speechbrain/spkrec-ecapa-voxceleb
    embedding_batch_size: {args.batch_size}
    embedding_exclude_overlap: true
    segmentation: pyannote/segmentation-3.0
    segmentation_batch_size: {args.batch_size}
params:
  clustering:
    method: centroid
    min_cluster_size: 15
    threshold: 0.7153814381597874
  segmentation:
    min_duration_off: 0.5817029604921046
    threshold: 0.4442333667381752
"""
    
    with open(config_path, 'w') as f:
        f.write(config_yaml)
    
    logger.info("📦 Loading pipeline...")
    try:
        pipeline = Pipeline.from_pretrained(config_path, token=args.token)
        logger.info(f"   ✅ Using batch_size={args.batch_size}")
    except Exception as e:
        logger.warning(f"   Custom config failed: {e}")
        logger.info("   Falling back to default...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=args.token
        )
    
    pipeline.to(device)
    logger.info(f"✅ Pipeline on {device} with 48GB VRAM\n")
    
    audio_stem = Path(audio_path).stem
    output_file = args.output or f"{audio_stem}_results.json"
    segments_file = f"{audio_stem}_segments.json"
    
    # Pre-load audio
    logger.info("📂 Pre-loading audio into memory...")
    waveform, sample_rate = torchaudio.load(audio_path)
    total_duration_actual = waveform.shape[1] / sample_rate
    logger.info(f"   Duration: {total_duration_actual/60:.1f} minutes\n")
    
    logger.info("⚡ Starting optimized diarization...\n")
    start_time = time.time()
    
    try:
        with ProgressHook() as hook:
            output = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=hook)
    except Exception as e:
        logger.error(f"\n❌ Diarization failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    elapsed = time.time() - start_time
    logger.info(f"\n✅ Diarization completed in {elapsed/60:.1f} minutes")
    
    # Extract segments
    diarization = output.speaker_diarization
    segments = []
    
    logger.info("📊 Extracting segments...")
    for segment, track, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            'start': float(segment.start),
            'end': float(segment.end),
            'duration': float(segment.duration),
            'speaker': speaker,
            'track': track
        })
    
    logger.info(f"   Found {len(segments)} segments")
    
    # Detect overlaps
    logger.info("🔍 Detecting overlaps...")
    segments = detect_overlaps(segments)
    overlap_count = sum(1 for s in segments if s['is_overlap'])
    logger.info(f"   Found {overlap_count} overlapping segments")
    
    # Add speaker indices
    speakers = sorted(set(seg['speaker'] for seg in segments))
    for seg in segments:
        seg['speaker_index'] = speakers.index(seg['speaker'])
    
    logger.info(f"🎤 Detected {len(speakers)} unique speakers")
    
    # Calculate metrics
    total_duration = max(seg['end'] for seg in segments) if segments else 0
    overlap_duration = sum(seg['end'] - seg['start'] for seg in segments if seg['is_overlap'])
    overlap_ratio = overlap_duration / total_duration if total_duration > 0 else 0
    
    # Save segments
    logger.info(f"💾 Saving results...")
    with open(segments_file, 'w') as f:
        json.dump(segments, f, indent=2)
    
    # Save results
    results = {
        'audio_file': str(audio_path),
        'timestamp': datetime.now().isoformat(),
        'duration': float(total_duration),
        'num_speakers': len(speakers),
        'num_segments': len(segments),
        'overlap_segments': overlap_count,
        'overlap_ratio': float(overlap_ratio),
        'processing_time_seconds': elapsed,
        'speedup_vs_realtime': total_duration / elapsed,
        'batch_size_used': args.batch_size,
        'cpu_threads': 16,
        'embedding_model': 'speechbrain/spkrec-ecapa-voxceleb (via pipeline)',
        'output_files': {
            'segments': segments_file,
            'results': output_file
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n{'='*70}")
    logger.info("✅ DONE!")
    logger.info(f"{'='*70}")
    logger.info(f"Duration: {total_duration/60:.1f} minutes")
    logger.info(f"Speakers: {len(speakers)}")
    logger.info(f"Segments: {len(segments)}")
    logger.info(f"Overlaps: {overlap_count} segments ({overlap_ratio*100:.1f}% of time)")
    logger.info(f"Processing time: {elapsed/60:.1f} minutes")
    logger.info(f"Speedup: {total_duration/elapsed:.2f}x realtime")
    logger.info(f"\n📄 Results: {output_file}")
    logger.info(f"📄 Segments: {segments_file}")

if __name__ == "__main__":
    main()
