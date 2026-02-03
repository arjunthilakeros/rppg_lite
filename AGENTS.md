# FacePhys Demo - Enhanced rPPG Monitor

## Project Overview

This is an enhanced browser-based remote photoplethysmography (rPPG) monitoring application that extracts heart rate, heart rate variability (HRV), stress levels, and respiratory rate from facial video feeds via a standard webcam.

**Key Features:**
- Real-time Heart Rate (HR) monitoring
- Heart Rate Variability (HRV) analysis (SDNN, RMSSD, pNN50, SD1, SD2)
- Respiratory Rate estimation
- Stress Level assessment
- Signal Quality Index (SQI) validation
- AI-generated health reports with JSON export
- All processing happens locally in the browser (privacy-preserving)

## Architecture

### Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│  VIDEO INPUT → FACE DETECT → rPPG MODEL → SIGNAL PROCESSING    │
│   (Webcam)    (BlazeFace)   (FacePhys)   (BVP/Filtering)       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  HRV/RR/STRESS → HEALTH METRICS → JSON EXPORT/AI REPORT        │
│   (hrv_worker)   (main.js)        (Save Function)              │
└─────────────────────────────────────────────────────────────────┘
```

### File Structure

```
FacePhys-Demo/
├── index.html              # Main UI (Windows 95/98 style)
├── main.js                 # Main application logic
├── inference_worker.js     # FacePhys model inference (LiteRT)
├── psd_worker.js          # PSD analysis and HR calculation
├── hrv_worker.js          # HRV, Respiratory Rate, Stress calculation
├── plot_worker.js         # Real-time plotting
├── health_report.js       # AI health report generator
├── models/                # TensorFlow Lite models
│   ├── model.tflite       # FacePhys rPPG model
│   ├── proj.tflite        # Projection model for visualization
│   ├── sqi_model.tflite   # Signal Quality Index model
│   ├── psd_model.tflite   # Power Spectral Density model
│   └── state.gz           # Initial model state
└── resource/              # Static assets
```

### Worker Architecture

The application uses a multi-threaded architecture with Web Workers:

1. **inference_worker.js**
   - Loads FacePhys model using LiteRT
   - Processes 36x36 face crops
   - Outputs BVP signal and SSM state trajectories
   - Runs at ~30 FPS

2. **psd_worker.js**
   - Performs PSD analysis on 450-sample BVP buffer
   - Calculates Heart Rate using Welch's method
   - Computes Signal Quality Index (SQI)
   - Sends HR data to HRV worker

3. **hrv_worker.js** (NEW)
   - Accumulates RR intervals from HR data
   - Calculates time-domain HRV metrics:
     - SDNN: Standard deviation of NN intervals
     - RMSSD: Root mean square of successive differences
     - pNN50: % of intervals differing > 50ms
   - Calculates nonlinear HRV metrics (SD1, SD2 from Poincaré plot)
   - Estimates Respiratory Rate from RSA (Respiratory Sinus Arrhythmia)
   - Computes Stress Index from sympathovagal balance

4. **plot_worker.js**
   - Offscreen canvas rendering
   - BVP waveform display
   - PSD spectrum visualization
   - HR trend graph

### Data Flow

1. Video frames are captured from webcam at 30 FPS
2. BlazeFace detects face bounding box with Kalman filtering
3. Face region is cropped and resized to 36x36
4. FacePhys model extracts BVP signal from color changes
5. BVP signal is buffered (450 samples = 15 seconds)
6. PSD analysis computes HR and SQI every 500ms
7. Valid HR values are sent to HRV worker
8. HRV worker accumulates RR intervals and computes metrics
9. Health report is generated on save with all metrics

## HRV Calculation Details

### Time Domain Metrics

- **SDNN (Standard Deviation of NN intervals)**: Overall HRV measure
  - Normal: 50-100ms (short-term recording)
  - Low: < 30ms (may indicate stress)
  
- **RMSSD (Root Mean Square of Successive Differences)**: Parasympathetic activity
  - Normal: 25-50ms
  - High: > 50ms (strong recovery state)
  - Low: < 25ms (sympathetic dominance)

- **pNN50 (Percentage of NN50)**: % of intervals differing > 50ms
  - Normal: 5-15%

### Nonlinear Metrics

- **SD1**: Short-term variability from Poincaré plot (parasympathetic)
- **SD2**: Long-term variability from Poincaré plot (sympathetic + parasympathetic)
- **SD1/SD2 Ratio**: Sympathovagal balance indicator

### Respiratory Rate Estimation

Uses zero-crossing detection on successive RR interval differences:
- RSA (Respiratory Sinus Arrhythmia) causes HR to vary with breathing
- Normal range: 12-20 breaths/minute
- Falls back to HR/4.5 heuristic if insufficient data

### Stress Analysis

Stress Index is derived from RMSSD:
- **Low Stress**: RMSSD > 40ms (relaxed, parasympathetic dominant)
- **Moderate Stress**: RMSSD 25-40ms (balanced)
- **High Stress**: RMSSD < 25ms (sympathetic dominant)

## Health Report Format

The exported JSON contains:

```json
{
  "timestamp": "2026-02-03T17:00:00.000Z",
  "vitals": {
    "heart_rate": { "value": 72.5, "unit": "BPM", "status": "NORMAL" },
    "signal_quality": { "value": 0.85, "percentage": 85, "status": "GOOD" },
    "breathing_rate": { "value": 16, "unit": "breaths/min", "status": "NORMAL" }
  },
  "hrv": {
    "time_domain": { "sdnn": 52.3, "rmssd": 35.1, "pnn50": 12.5, "recording_class": "short-term" },
    "nonlinear": { "sd1": 24.8, "sd2": 68.4 },
    "interpretation": { "overall": "HEALTHY" }
  },
  "stress_analysis": {
    "stress_level": "low",
    "stress_index": 25.5,
    "sympathovagal_balance": 0.36
  },
  "ai_health_report": {
    "generated_at": "...",
    "report_text": "...",
    "disclaimer": "..."
  }
}
```

## UI Components

### Main Stats Display
- **HR (BPM)**: Heart rate from PSD peak detection
- **SQI**: Signal quality index (0-1, threshold 0.38)
- **SDNN**: HRV overall variability
- **RMSSD**: Parasympathetic activity indicator
- **Stress**: LOW (green), MODERATE (orange), HIGH (red)

### Secondary Stats
- **Resp. (br/min)**: Respiratory rate estimation
- **Rec. Time**: Valid recording duration (MM:SS)
- **Latency**: Model inference time in ms
- **FPS**: Video capture frame rate

### Visualizations
- **ROI**: Cropped face region fed to model
- **ATTN**: Attention heatmap from model
- **Heart State**: 3D SSM state trajectory
- **BVP Waveform**: Real-time blood volume pulse
- **PSD Spectrum**: Frequency domain with HR peak
- **HR Trend**: 5-minute heart rate history

## Usage

1. Click "Start" to begin camera capture
2. Position face in frame (red bounding box indicates detection)
3. Wait for SQI > 0.38 for reliable readings
4. Record for at least 30 seconds for HRV metrics
5. Click "SAVE (.ZIP)" to export data and health report

## Dependencies

- `@mediapipe/tasks-vision`: Face detection
- `@litertjs/core`: TensorFlow Lite runtime
- `jszip`: Data export compression

## Browser Requirements

- Chrome/Edge/Firefox (recent versions)
- WebGL support for GPU acceleration
- Web Workers support
- getUserMedia API for camera access
- Service Worker for PWA functionality

## Privacy

- All processing occurs locally in the browser
- No data is transmitted to any server
- Video data never leaves the device
- Works offline after initial load

## Model Credits

Based on FacePhys research by Kegang Wang et al.
- Paper: https://github.com/user-attachments/files/24302692/FacePhys2025.pdf
- Original Python SDK: https://github.com/KegangWangCCNU/open-rppg
