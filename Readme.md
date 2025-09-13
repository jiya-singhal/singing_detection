# 🎤 Singing Vocal Detection System

Production-ready AI system for detecting singing segments in audio files.

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Authentication (Required for best results)
```bash
# Get token from: https://huggingface.co/settings/tokens
# Accept conditions at: https://huggingface.co/pyannote/segmentation

huggingface-cli login
# OR set environment variable:
export HF_TOKEN="your_token_here"
```

### 3. Basic Usage
```bash
# Test with your audio file
python singing_detector.py your_audio.wav

# Adjust sensitivity
python singing_detector.py your_audio.wav --confidence 0.4

# Save as CSV
python singing_detector.py your_audio.wav --format csv --output results.csv
```

## 📊 Example Output
```
Found 5 singing segments:
Total singing time: 45.30s
  1.   12.50s →   18.20s ( 5.70s, conf: 0.823)
  2.   25.10s →   32.40s ( 7.30s, conf: 0.756)
  3.   41.80s →   48.90s ( 7.10s, conf: 0.891)
  4.   55.20s →   61.70s ( 6.50s, conf: 0.734)
  5.   68.30s →   86.80s (18.50s, conf: 0.812)
```

## ⚙️ Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--confidence` | 0.6 | Singing confidence threshold (0.1-0.9) |
| `--min-duration` | 0.5 | Minimum segment duration (seconds) |
| `--format` | json | Output format (json/csv) |
| `--output` | results.json | Output filename |

## 🎯 Parameter Tuning

**More Sensitive (catches more):**
```bash
python singing_detector.py audio.wav --confidence 0.3 --min-duration 0.2
```

**More Conservative (high quality only):**
```bash
python singing_detector.py audio.wav --confidence 0.8 --min-duration 1.0
```

## 📁 Supported Formats
- WAV, MP3, FLAC, M4A, OGG, AAC
- Any format supported by librosa

## 🔧 Troubleshooting

**"No singing detected":**
- Try lower confidence: `--confidence 0.3`
- Check audio has sufficient volume
- Ensure singing is prominent in mix

**Authentication errors:**
- Visit https://huggingface.co/pyannote/segmentation
- Click "Agree and access repository"
- Login with: `huggingface-cli login`

**Memory issues with large files:**
- Process in chunks for files >10 minutes
- Use higher frame duration: modify `frame_duration_ms=300`
