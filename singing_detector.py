import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
import json
import csv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SingingVocalDetector:
    """
    Production-ready Singing Vocal Detection pipeline.
    Uses pyannote.audio for voice activity detection with acoustic feature enhancement.
    """

    def __init__(
        self,
        frame_duration_ms: int = 150,
        hop_duration_ms: Optional[int] = None,
        rms_threshold: float = 0.005,
        singing_confidence_threshold: float = 0.6,
        min_segment_duration: float = 0.5,
    ):
        # Validate parameters
        if frame_duration_ms <= 0:
            raise ValueError("frame_duration_ms must be positive")
        if rms_threshold < 0:
            raise ValueError("rms_threshold must be non-negative")
        if singing_confidence_threshold < 0 or singing_confidence_threshold > 1:
            raise ValueError("singing_confidence_threshold must be between 0 and 1")
        if min_segment_duration < 0:
            raise ValueError("min_segment_duration must be non-negative")
        
        self.frame_duration_ms = frame_duration_ms
        self.hop_duration_ms = hop_duration_ms or max(10, frame_duration_ms // 3)
        self.rms_threshold = rms_threshold
        self.singing_confidence_threshold = singing_confidence_threshold
        self.min_segment_duration = min_segment_duration

        # Model instance
        self.pyannote_pipeline = None
        
        self._load_models()

    def _load_models(self):
        """Load pyannote.audio model for voice activity detection"""
        logger.info("Loading pyannote.audio VAD pipeline...")
        
        try:
            from pyannote.audio.pipelines import VoiceActivityDetection
            
            # Try with authentication first, fallback without
            try:
                self.pyannote_pipeline = VoiceActivityDetection(
                    segmentation="pyannote/segmentation",
                    use_auth_token=True
                )
            except Exception:
                self.pyannote_pipeline = VoiceActivityDetection(
                    segmentation="pyannote/segmentation"
                )
            
            # Configure pipeline parameters
            self.pyannote_pipeline.instantiate({
                "onset": 0.5, "offset": 0.5,
                "min_duration_on": 0.1, "min_duration_off": 0.1
            })
            
            logger.info("✓ PyAnnote.audio loaded successfully")
            
        except ImportError as e:
            logger.error("PyAnnote.audio not installed. Install with: pip install pyannote.audio")
            raise ImportError("PyAnnote.audio required for functionality") from e
        except Exception as e:
            logger.error(f"Failed to load PyAnnote.audio: {e}")
            raise

    def _chunk_audio(self, y: np.ndarray, sr: int) -> List[Dict]:
        """Slice waveform into overlapping frames with validation"""
        if len(y) == 0:
            return []
        
        frame_samples = int((self.frame_duration_ms / 1000.0) * sr)
        hop_samples = int((self.hop_duration_ms / 1000.0) * sr)
        
        if frame_samples <= 0 or hop_samples <= 0:
            raise ValueError("Invalid frame or hop duration for given sample rate")
        
        frames = []
        total_samples = len(y)
        
        for start in range(0, total_samples, hop_samples):
            end = start + frame_samples
            frame = y[start:end]
            
            # Pad short frames
            if len(frame) < frame_samples:
                frame = np.pad(frame, (0, frame_samples - len(frame)))
            
            frames.append({
                "start_time": round(start / sr, 6),
                "end_time": round(min(end, total_samples) / sr, 6),
                "audio_data": frame
            })
            
            if start >= total_samples:
                break
        
        return frames

    @staticmethod
    def _calculate_rms(frame: np.ndarray) -> float:
        """Calculate RMS energy with numerical stability"""
        return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2) + 1e-12))

    def _remove_silence(self, frames: List[Dict]) -> List[Dict]:
        """Remove silent frames based on RMS threshold"""
        non_silent = []
        for frame in frames:
            rms_val = self._calculate_rms(frame["audio_data"])
            frame["rms_energy"] = rms_val
            if rms_val >= self.rms_threshold:
                non_silent.append(frame)
        return non_silent

    def _detect_voice_activity(self, frames: List[Dict], sr: int) -> List[Dict]:
        """Detect voice activity using pyannote.audio"""
        if not frames:
            return []

        import torch
        
        logger.info(f"Running voice activity detection on {len(frames)} frames...")
        
        try:
            # Process full audio for better temporal context
            full_waveform = np.concatenate([f["audio_data"] for f in frames])
            audio_dict = {
                "waveform": torch.from_numpy(full_waveform).unsqueeze(0).float(),
                "sample_rate": sr
            }
            
            vad_result = self.pyannote_pipeline(audio_dict)
            timeline = vad_result.get_timeline()
            
            # Map VAD results back to frames
            for frame in frames:
                duration = frame["end_time"] - frame["start_time"]
                
                # Calculate overlap with voice activity segments
                active_duration = sum(
                    max(0.0, min(frame["end_time"], seg.end) - max(frame["start_time"], seg.start))
                    for seg in timeline
                )
                
                vad_prob = min(0.9, active_duration / (duration + 1e-12))
                enhanced_prob = self._enhance_singing_probability(frame["audio_data"], sr, vad_prob)
                
                frame["singing_probability"] = float(enhanced_prob)
                frame["is_singing"] = enhanced_prob >= self.singing_confidence_threshold
                
        except Exception as e:
            logger.error(f"Voice activity detection failed: {e}")
            # Fallback: mark all frames as non-singing
            for frame in frames:
                frame["singing_probability"] = 0.0
                frame["is_singing"] = False
        
        singing_count = sum(1 for f in frames if f["is_singing"])
        logger.info(f"Detected singing in {singing_count}/{len(frames)} frames")
        return frames

    def _enhance_singing_probability(self, waveform: np.ndarray, sr: int, base_prob: float) -> float:
        """Enhance probability using acoustic features that indicate singing"""
        try:
            import librosa
            
            # Zero crossing rate (lower for singing)
            zcr = librosa.feature.zero_crossing_rate(waveform)[0].mean()
            zcr_factor = max(0.0, (0.2 - zcr) * 0.5)  # Boost for low ZCR
            
            # RMS energy (moderate energy preferred for singing)
            rms = float(np.sqrt(np.mean(waveform ** 2)))
            rms_factor = min(0.2, rms * 2.0)  # Boost for moderate energy
            
            # Spectral centroid (musical content tends to have higher centroid)
            spectral_centroid = librosa.feature.spectral_centroid(y=waveform, sr=sr)[0].mean()
            centroid_factor = 0.1 if spectral_centroid > 1000 else 0.0
            
            enhanced_prob = base_prob + zcr_factor + rms_factor + centroid_factor
            return min(0.95, max(0.05, enhanced_prob))
            
        except Exception as e:
            logger.warning(f"Feature enhancement failed: {e}")
            return base_prob

    def _merge_consecutive_segments(self, frames: List[Dict]) -> List[Dict]:
        """Merge consecutive singing frames into segments"""
        if not frames:
            return []
        
        segments = []
        current_segment = None
        
        for frame in frames:
            if frame["is_singing"]:
                if current_segment is None:
                    current_segment = {
                        "start": frame["start_time"],
                        "end": frame["end_time"],
                        "frames": [frame],
                    }
                else:
                    current_segment["end"] = frame["end_time"]
                    current_segment["frames"].append(frame)
            else:
                if current_segment is not None:
                    self._finalize_segment(current_segment)
                    segments.append(current_segment)
                    current_segment = None
        
        # Handle final segment
        if current_segment is not None:
            self._finalize_segment(current_segment)
            segments.append(current_segment)
        
        return segments

    def _finalize_segment(self, segment: Dict) -> None:
        """Add computed fields to a segment"""
        segment["duration"] = segment["end"] - segment["start"]
        segment["confidence_scores"] = [f["singing_probability"] for f in segment["frames"]]
        segment["confidence"] = float(np.mean(segment["confidence_scores"]))
        segment["audio_data"] = np.concatenate([f["audio_data"] for f in segment["frames"]])

    def _filter_segments(self, segments: List[Dict]) -> List[Dict]:
        """Filter segments by duration and quality metrics"""
        filtered = []
        
        for segment in segments:
            # Duration filter
            if segment["duration"] < self.min_segment_duration:
                continue
            
            # Quality filters
            if not self._validate_segment_quality(segment):
                continue
            
            filtered.append(segment)
        
        logger.info(f"Filtered {len(segments)} -> {len(filtered)} segments")
        return filtered

    def _validate_segment_quality(self, segment: Dict) -> bool:
        """Validate segment quality using multiple criteria"""
        # Check confidence consistency
        confidences = segment["confidence_scores"]
        if len(confidences) > 1:
            conf_std = np.std(confidences)
            if conf_std > 0.4:  # Too much variation in confidence
                return False
        
        # Check energy consistency
        try:
            rms_values = [f.get("rms_energy", 0) for f in segment["frames"]]
            if rms_values:
                rms_mean = np.mean(rms_values)
                if rms_mean < self.rms_threshold * 2:  # Too quiet overall
                    return False
        except Exception:
            pass
        
        return True

    def _format_output(self, segments: List[Dict]) -> List[Dict]:
        """Format segments for output"""
        intervals = []
        
        for segment in segments:
            intervals.append({
                "start": round(segment["start"], 3),
                "end": round(segment["end"], 3),
                "confidence": round(segment["confidence"], 3),
                "duration": round(segment["duration"], 3)
            })
        
        # Sort by start time
        intervals.sort(key=lambda x: x["start"])
        return intervals

    def process_audio(self, audio_data: np.ndarray, sample_rate: int) -> List[Dict]:
        """
        Main processing pipeline for audio arrays
        
        Args:
            audio_data: Audio waveform as numpy array
            sample_rate: Sample rate in Hz
            
        Returns:
            List of singing intervals with start, end, confidence, and duration
        """
        if len(audio_data) == 0:
            logger.warning("Empty audio data provided")
            return []
        
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        
        logger.info(f"Processing {len(audio_data)/sample_rate:.2f}s of audio...")
        
        # Processing pipeline
        frames = self._chunk_audio(audio_data, sample_rate)
        if not frames:
            return []
        
        non_silent_frames = self._remove_silence(frames)
        if not non_silent_frames:
            logger.info("No non-silent frames found")
            return []
        
        scored_frames = self._detect_voice_activity(non_silent_frames, sample_rate)
        segments = self._merge_consecutive_segments(scored_frames)
        filtered_segments = self._filter_segments(segments)
        intervals = self._format_output(filtered_segments)
        
        total_singing_time = sum(interval["duration"] for interval in intervals)
        audio_duration = len(audio_data) / sample_rate
        percentage = (total_singing_time / audio_duration * 100) if audio_duration > 0 else 0
        
        logger.info(f"Processing complete: {len(intervals)} intervals, "
                   f"{total_singing_time:.2f}s/{audio_duration:.2f}s ({percentage:.1f}%)")
        
        return intervals

    def process_audio_file(self, audio_path: str, sample_rate: Optional[int] = None) -> List[Dict]:
        """
        Process audio file and return singing intervals
        
        Args:
            audio_path: Path to audio file
            sample_rate: Target sample rate (None for file's native rate)
            
        Returns:
            List of singing intervals
        """
        try:
            import librosa
            audio_data, file_sr = librosa.load(audio_path, sr=sample_rate)
            return self.process_audio(audio_data, file_sr)
        except Exception as e:
            logger.error(f"Failed to process audio file {audio_path}: {e}")
            raise

    def save_results(self, intervals: List[Dict], output_path: str, format_type: str = "json") -> None:
        """Save results to file"""
        try:
            if format_type.lower() == "json":
                with open(output_path, "w") as f:
                    json.dump(intervals, f, indent=2)
            elif format_type.lower() == "csv":
                if intervals:
                    with open(output_path, "w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=["start", "end", "confidence", "duration"])
                        writer.writeheader()
                        writer.writerows(intervals)
                else:
                    # Create empty CSV with headers
                    with open(output_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["start", "end", "confidence", "duration"])
            else:
                raise ValueError("format_type must be 'json' or 'csv'")
                
            logger.info(f"Results saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Singing Vocal Detection")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--output", "-o", default="results.json", help="Output file path")
    parser.add_argument("--format", "-f", choices=["json", "csv"], default="json", 
                       help="Output format")
    parser.add_argument("--confidence", "-c", type=float, default=0.6,
                       help="Singing confidence threshold (0-1)")
    parser.add_argument("--min-duration", "-d", type=float, default=0.5,
                       help="Minimum segment duration in seconds")
    
    args = parser.parse_args()
    
    try:
        # Create detector with custom parameters if provided
        detector = SingingVocalDetector(
            singing_confidence_threshold=args.confidence,
            min_segment_duration=args.min_duration
        )
        
        # Process audio
        intervals = detector.process_audio_file(args.audio_file)
        
        # Display results
        if intervals:
            total_time = sum(i["duration"] for i in intervals)
            print(f"\nFound {len(intervals)} singing segments:")
            print(f"Total singing time: {total_time:.2f}s")
            for i, interval in enumerate(intervals, 1):
                print(f"  {i:2d}. {interval['start']:6.2f}s - {interval['end']:6.2f}s "
                     f"({interval['duration']:5.2f}s, conf: {interval['confidence']:.3f})")
        else:
            print("\nNo singing segments detected")
        
        # Save results
        detector.save_results(intervals, args.output, args.format)
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)