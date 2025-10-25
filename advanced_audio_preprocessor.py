#!/usr/bin/env python3
"""
Advanced Audio Preprocessor for Speaker Diarization
Implements state-of-the-art preprocessing techniques for multi-speaker meetings
"""
import torch
import torchaudio
import numpy as np
import noisereduce as nr
from pathlib import Path
import logging
from typing import Tuple, Optional
import pyloudnorm as pyln

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """
    Advanced audio preprocessing for optimal diarization performance
    Optimized for Clubhouse/Houseparty-style meetings with 6-10 speakers
    """
    
    def __init__(
        self,
        target_sample_rate: int = 16000,
        target_lufs: float = -18.0,  # Optimal for speech processing
        noise_reduction_strength: float = 0.8,
        enable_speech_enhancement: bool = True,
        enable_normalization: bool = True,
        enable_denoising: bool = True,
    ):
        self.target_sample_rate = target_sample_rate
        self.target_lufs = target_lufs
        self.noise_reduction_strength = noise_reduction_strength
        self.enable_speech_enhancement = enable_speech_enhancement
        self.enable_normalization = enable_normalization
        self.enable_denoising = enable_denoising
        
        # Initialize loudness meter
        self.meter = pyln.Meter(target_sample_rate)
        
        logger.info("AudioPreprocessor initialized")
        logger.info(f"  Target sample rate: {target_sample_rate} Hz")
        logger.info(f"  Target loudness: {target_lufs} LUFS")
        logger.info(f"  Noise reduction: {'ON' if enable_denoising else 'OFF'}")
        logger.info(f"  Speech enhancement: {'ON' if enable_speech_enhancement else 'OFF'}")
    
    def load_audio(self, audio_path: str) -> Tuple[torch.Tensor, int]:
        """Load and convert to mono if needed"""
        logger.info(f"Loading audio from: {audio_path}")
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            logger.info("  Converting stereo to mono")
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        logger.info(f"  Original: {sample_rate} Hz, {waveform.shape[1]/sample_rate:.2f}s")
        return waveform, sample_rate
    
    def resample(self, waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
        """Resample to target sample rate"""
        if orig_sr != self.target_sample_rate:
            logger.info(f"  Resampling: {orig_sr} Hz → {self.target_sample_rate} Hz")
            resampler = torchaudio.transforms.Resample(orig_sr, self.target_sample_rate)
            waveform = resampler(waveform)
        return waveform
    
    def normalize_loudness(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Normalize audio to target LUFS using EBU R128 standard
        Best practice for speech processing: -16 to -20 LUFS
        """
        if not self.enable_normalization:
            return waveform
        
        logger.info(f"  Normalizing loudness to {self.target_lufs} LUFS")
        
        # Convert to numpy for pyloudnorm
        audio_np = waveform.squeeze().numpy()
        
        # Measure current loudness
        try:
            current_loudness = self.meter.integrated_loudness(audio_np)
            logger.info(f"    Current loudness: {current_loudness:.1f} LUFS")
            
            # Normalize to target LUFS
            normalized = pyln.normalize.loudness(audio_np, current_loudness, self.target_lufs)
            
            # Prevent clipping
            peak = np.abs(normalized).max()
            if peak > 0.99:
                logger.info(f"    Preventing clipping (peak: {peak:.3f})")
                normalized = normalized * (0.99 / peak)
            
            logger.info(f"    Normalized to: {self.target_lufs} LUFS")
            return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
        
        except Exception as e:
            logger.warning(f"    Loudness normalization failed: {e}, using peak normalization")
            return self.peak_normalize(waveform)
    
    def peak_normalize(self, waveform: torch.Tensor, target_peak: float = -1.0) -> torch.Tensor:
        """Fallback: Peak normalization"""
        peak = waveform.abs().max()
        if peak > 0:
            target_amplitude = 10 ** (target_peak / 20)
            waveform = waveform * (target_amplitude / peak)
        return waveform
    
    def reduce_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Advanced noise reduction using spectral gating
        Removes stationary and non-stationary noise
        """
        if not self.enable_denoising:
            return waveform
        
        logger.info("  Applying noise reduction")
        
        # Convert to numpy
        audio_np = waveform.squeeze().numpy()
        
        try:
            # Use non-stationary noise reduction for dynamic environments
            # This adapts to changing noise conditions (like meetings)
            reduced = nr.reduce_noise(
                y=audio_np,
                sr=self.target_sample_rate,
                stationary=False,  # Non-stationary for meeting environments
                prop_decrease=self.noise_reduction_strength,
                freq_mask_smooth_hz=500,  # Smooth frequency masking
                time_mask_smooth_ms=50,   # Smooth temporal masking
            )
            
            logger.info(f"    Noise reduction applied (strength: {self.noise_reduction_strength})")
            return torch.tensor(reduced, dtype=torch.float32).unsqueeze(0)
        
        except Exception as e:
            logger.warning(f"    Noise reduction failed: {e}")
            return waveform
    
    def enhance_speech(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Speech enhancement using spectral subtraction and filtering
        Optimized for voice frequency range
        """
        if not self.enable_speech_enhancement:
            return waveform
        
        logger.info("  Applying speech enhancement")
        
        try:
            # Apply high-pass filter to remove low-frequency noise
            # Human voice typically starts at ~85 Hz
            highpass = torchaudio.transforms.Highpass(
                sample_rate=self.target_sample_rate,
                cutoff_freq=85
            )
            enhanced = highpass(waveform)
            
            # Apply low-pass filter to remove high-frequency noise
            # Human voice typically below 8000 Hz
            lowpass = torchaudio.transforms.Lowpass(
                sample_rate=self.target_sample_rate,
                cutoff_freq=8000
            )
            enhanced = lowpass(enhanced)
            
            # Apply pre-emphasis to boost higher frequencies
            # This helps with speaker differentiation
            preemphasis_coef = 0.97
            enhanced_np = enhanced.squeeze().numpy()
            emphasized = np.append(
                enhanced_np[0],
                enhanced_np[1:] - preemphasis_coef * enhanced_np[:-1]
            )
            
            logger.info("    Speech enhancement complete")
            return torch.tensor(emphasized, dtype=torch.float32).unsqueeze(0)
        
        except Exception as e:
            logger.warning(f"    Speech enhancement failed: {e}")
            return waveform
    
    def process(self, audio_path: str, output_path: Optional[str] = None) -> Tuple[torch.Tensor, int]:
        """
        Complete preprocessing pipeline
        
        Steps:
        1. Load audio (convert to mono)
        2. Resample to target rate
        3. Noise reduction (spectral gating)
        4. Speech enhancement (filtering + pre-emphasis)
        5. Loudness normalization (LUFS)
        
        Returns:
            Preprocessed waveform and sample rate
        """
        logger.info("="*70)
        logger.info("AUDIO PREPROCESSING PIPELINE")
        logger.info("="*70)
        
        # Step 1: Load
        waveform, orig_sr = self.load_audio(audio_path)
        
        # Step 2: Resample
        waveform = self.resample(waveform, orig_sr)
        
        # Step 3: Noise reduction (before enhancement for better results)
        waveform = self.reduce_noise(waveform)
        
        # Step 4: Speech enhancement
        waveform = self.enhance_speech(waveform)
        
        # Step 5: Loudness normalization (last to ensure consistent levels)
        waveform = self.normalize_loudness(waveform)
        
        # Save if output path provided
        if output_path:
            logger.info(f"  Saving preprocessed audio to: {output_path}")
            torchaudio.save(output_path, waveform, self.target_sample_rate)
        
        logger.info("="*70)
        logger.info("PREPROCESSING COMPLETE")
        logger.info("="*70)
        
        return waveform, self.target_sample_rate
    
    def analyze_audio_quality(self, waveform: torch.Tensor) -> dict:
        """
        Analyze audio quality metrics
        Useful for debugging preprocessing results
        """
        audio_np = waveform.squeeze().numpy()
        
        # Calculate metrics
        rms = np.sqrt(np.mean(audio_np ** 2))
        peak = np.abs(audio_np).max()
        crest_factor = 20 * np.log10(peak / rms) if rms > 0 else 0
        
        try:
            loudness = self.meter.integrated_loudness(audio_np)
        except:
            loudness = None
        
        metrics = {
            'rms': float(rms),
            'peak': float(peak),
            'peak_db': 20 * np.log10(peak) if peak > 0 else -np.inf,
            'crest_factor_db': float(crest_factor),
            'loudness_lufs': loudness,
            'duration_s': len(audio_np) / self.target_sample_rate,
        }
        
        logger.info("\nAudio Quality Metrics:")
        logger.info(f"  Duration: {metrics['duration_s']:.2f}s")
        logger.info(f"  Peak: {metrics['peak']:.3f} ({metrics['peak_db']:.1f} dBFS)")
        logger.info(f"  RMS: {metrics['rms']:.3f}")
        logger.info(f"  Crest Factor: {metrics['crest_factor_db']:.1f} dB")
        if loudness:
            logger.info(f"  Loudness: {loudness:.1f} LUFS")
        
        return metrics


def main():
    """Example usage"""
    import sys
    
    if len(sys.argv) < 2:
        print("\nUsage: python advanced_audio_preprocessor.py <input.wav> [output.wav]")
        print("\nExample:")
        print("  python advanced_audio_preprocessor.py meeting.wav meeting_preprocessed.wav")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Create preprocessor
    preprocessor = AudioPreprocessor(
        target_sample_rate=16000,
        target_lufs=-18.0,  # Optimal for speech
        noise_reduction_strength=0.8,
        enable_speech_enhancement=True,
        enable_normalization=True,
        enable_denoising=True,
    )
    
    # Process audio
    waveform, sr = preprocessor.process(input_path, output_path)
    
    # Analyze quality
    metrics = preprocessor.analyze_audio_quality(waveform)
    
    print("\n✅ Preprocessing complete!")
    if output_path:
        print(f"📁 Output saved to: {output_path}")


if __name__ == "__main__":
    main()
