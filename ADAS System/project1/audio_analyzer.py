"""
AI-Assisted Audio Perception Module
Pipeline: Load → Normalize → YAMNet Classification → Vehicle Detection →
          Dominant Segment Selection → Noise Filtering → STFT → Doppler → Risk

Uses: librosa, scipy, numpy, noisereduce, tensorflow-hub (YAMNet)
"""

import os
import numpy as np
import librosa
import noisereduce as nr
from scipy.signal import butter, sosfilt

import csv

# ── Lazy TensorFlow import (heavy — only import once) ────────────────────────
tf = None

def _ensure_tf():
    global tf
    if tf is None:
        import tensorflow as _tf
        tf = _tf

# ── Audio duration cap ──────────────────────────────────────────────────────────
MAX_AUDIO_DURATION = 10.0   # seconds — cap analysis to this length
DOPPLER_SR = 22050          # sample rate for Doppler analysis (lower = faster)

# Ensure ffmpeg from imageio-ffmpeg is on PATH (needed for mp3 decoding)
try:
    import imageio_ffmpeg
    _ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    if _ffmpeg_dir not in os.environ.get('PATH', ''):
        os.environ['PATH'] = _ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
except ImportError:
    pass

# ── Lazy-loaded YAMNet ───────────────────────────────────────────────────────────
_yamnet_model = None
_yamnet_classes = None

YAMNET_SR = 16000  # YAMNet expects 16 kHz mono

# Vehicle-related YAMNet class names (lowercase substrings to match)
VEHICLE_KEYWORDS = [
    'vehicle', 'car', 'truck', 'bus', 'motorcycle', 'engine',
    'motor vehicle', 'automobile', 'traffic', 'honk', 'horn',
    'tire', 'skid', 'screech', 'siren', 'ambulance', 'fire truck',
    'race car', 'revving', 'idling', 'accelerating',
]

VEHICLE_CONFIDENCE_THRESHOLD = 0.08  # YAMNet scores are typically low; 0.08 is meaningful


def _load_yamnet():
    """Load YAMNet model and class map (lazy, first call only)."""
    global _yamnet_model, _yamnet_classes

    if _yamnet_model is not None:
        return

    import tensorflow_hub as hub

    print("[Audio] Loading YAMNet model...")
    _yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

    # Load class names from the model's assets
    class_map_path = _yamnet_model.class_map_path().numpy().decode('utf-8')
    _yamnet_classes = []
    with open(class_map_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            _yamnet_classes.append(row[2])  # display_name column

    print(f"[Audio] YAMNet loaded — {len(_yamnet_classes)} classes")


def _classify_audio(audio_16k: np.ndarray) -> dict:
    """
    Run YAMNet on 16kHz mono audio.
    Returns: {
        'vehicle_detected': bool,
        'confidence': float (0-1),
        'vehicle_class': str,
        'scores': np.ndarray (frames × classes),
        'vehicle_frames': list[int]  -- frame indices where vehicle detected
    }
    """
    _ensure_tf()
    _load_yamnet()

    waveform = tf.cast(audio_16k, tf.float32)
    scores, embeddings, spectrogram = _yamnet_model(waveform)
    scores_np = scores.numpy()  # shape: (num_frames, 521)

    # Find vehicle-related class indices
    vehicle_indices = []
    for i, cls_name in enumerate(_yamnet_classes):
        name_lower = cls_name.lower()
        if any(kw in name_lower for kw in VEHICLE_KEYWORDS):
            vehicle_indices.append(i)

    if not vehicle_indices:
        return {
            'vehicle_detected': False,
            'confidence': 0.0,
            'vehicle_class': '',
            'scores': scores_np,
            'vehicle_frames': [],
        }

    # Max vehicle score per frame
    vehicle_scores = scores_np[:, vehicle_indices]  # (frames, num_vehicle_classes)
    max_per_frame = np.max(vehicle_scores, axis=1)  # (frames,)
    best_frame = int(np.argmax(max_per_frame))
    best_score = float(max_per_frame[best_frame])

    # Which class was best
    best_class_local = int(np.argmax(vehicle_scores[best_frame]))
    best_class_name = _yamnet_classes[vehicle_indices[best_class_local]]

    # Frames where vehicle is above threshold
    vehicle_frames = list(np.where(max_per_frame >= VEHICLE_CONFIDENCE_THRESHOLD)[0])

    return {
        'vehicle_detected': best_score >= VEHICLE_CONFIDENCE_THRESHOLD,
        'confidence': round(best_score, 3),
        'vehicle_class': best_class_name,
        'scores': scores_np,
        'vehicle_frames': vehicle_frames,
    }


def _extract_dominant_segment(audio: np.ndarray, sr: int,
                               vehicle_frames: list, yamnet_hop: float = 0.48) -> np.ndarray:
    """
    Extract the audio segment with highest vehicle presence.
    YAMNet uses 0.96s windows with 0.48s hop by default.
    """
    if not vehicle_frames:
        return audio

    # Convert frame indices to sample ranges
    starts = [int(f * yamnet_hop * sr) for f in vehicle_frames]
    ends = [min(int((f * yamnet_hop + 0.96) * sr), len(audio)) for f in vehicle_frames]

    # Find contiguous or near-contiguous groups (within 1s gap)
    gap_samples = int(1.0 * sr)
    groups = []
    g_start, g_end = starts[0], ends[0]
    for s, e in zip(starts[1:], ends[1:]):
        if s - g_end <= gap_samples:
            g_end = e
        else:
            groups.append((g_start, g_end))
            g_start, g_end = s, e
    groups.append((g_start, g_end))

    # Pick the longest group
    best = max(groups, key=lambda g: g[1] - g[0])
    segment = audio[best[0]:best[1]]

    # Ensure minimum length (0.5s)
    min_len = int(0.5 * sr)
    if len(segment) < min_len:
        return audio  # too short, use full audio

    return segment


# ── Signal Processing Helpers ────────────────────────────────────────────────────
SPEED_OF_SOUND = 343.0
BAND_LOW = 50
BAND_HIGH = 2000
SMOOTHING_WINDOW = 5
DOPPLER_THRESHOLD = 0.5
N_FFT = 1024      # reduced from 2048 for faster STFT
HOP_LENGTH = 512
MAX_NOISE_REDUCE_SAMPLES = 5 * DOPPLER_SR  # cap noisereduce to 5s (expensive op)


def _bandpass(audio: np.ndarray, sr: int) -> np.ndarray:
    nyq = sr / 2.0
    low = max(BAND_LOW / nyq, 0.001)
    high = min(BAND_HIGH / nyq, 0.999)
    sos = butter(4, [low, high], btype='band', output='sos')
    return sosfilt(sos, audio).astype(np.float32)


def _dominant_frequencies(S_mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    peak_bins = np.argmax(S_mag, axis=0)
    return freqs[peak_bins]


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if len(arr) < window:
        window = len(arr)
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='same')


def _doppler_analysis(audio: np.ndarray, sr: int) -> dict:
    """Run the Doppler pipeline on a pre-filtered audio segment."""
    # Band-pass
    audio = _bandpass(audio, sr)

    # Noise reduction — cap length to avoid excessive processing time
    if len(audio) > MAX_NOISE_REDUCE_SAMPLES:
        audio_for_nr = audio[:MAX_NOISE_REDUCE_SAMPLES]
        audio_for_nr = nr.reduce_noise(y=audio_for_nr, sr=sr, prop_decrease=0.6)
        audio = np.concatenate([audio_for_nr, audio[MAX_NOISE_REDUCE_SAMPLES:]])
    else:
        audio = nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.6)

    # STFT
    S = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    S_mag = np.abs(S)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # Frequency tracking
    dom_freqs = _dominant_frequencies(S_mag, freqs)

    if len(dom_freqs) < 2:
        return {'status': 'stationary', 'velocity': 0.0, 'risk': 'LOW'}

    # Doppler
    delta_f = np.diff(dom_freqs)
    mean_delta = float(np.mean(delta_f))

    if mean_delta > DOPPLER_THRESHOLD:
        status = "approaching"
    elif mean_delta < -DOPPLER_THRESHOLD:
        status = "receding"
    else:
        status = "stationary"

    # Velocity
    base_freq = float(np.mean(dom_freqs[:max(10, len(dom_freqs) // 10)]))
    if base_freq < 1.0:
        base_freq = 1.0

    raw_velocities = SPEED_OF_SOUND * (delta_f / base_freq)
    smoothed = _moving_average(raw_velocities, SMOOTHING_WINDOW)
    velocity = float(np.mean(np.abs(smoothed)))
    velocity = round(float(min(velocity, 50.0)), 1)

    # Risk
    if status == "approaching":
        if velocity > 8:
            risk = "HIGH"
        elif velocity > 3:
            risk = "MEDIUM"
        else:
            risk = "LOW"
    else:
        risk = "LOW"

    return {'status': status, 'velocity': velocity, 'risk': risk, 'audio': audio}


# ── Main Entry Point ─────────────────────────────────────────────────────────────
def analyze(file_path: str) -> dict:
    """
    Full AI-assisted Doppler analysis pipeline.
    1. Load + Normalize (capped to MAX_AUDIO_DURATION)
    2. YAMNet classification (16 kHz)
    3. Vehicle detection gate
    4. Dominant segment selection
    5. Doppler analysis (22050 Hz)
    6. Risk classification
    """

    # 1 ── Load for YAMNet (directly at 16 kHz — skip costly resample) ────
    audio_16k, _ = librosa.load(file_path, sr=YAMNET_SR, mono=True,
                                 duration=MAX_AUDIO_DURATION)

    # 2 ── Normalize ───────────────────────────────────────────────────────
    peak = np.max(np.abs(audio_16k))
    if peak > 0:
        audio_16k = audio_16k / peak

    # 3 ── YAMNet Classification ───────────────────────────────────────────
    classification = _classify_audio(audio_16k)

    # 4 ── Vehicle Detection Gate ──────────────────────────────────────────
    if not classification['vehicle_detected']:
        return {
            'status': 'no_vehicle_detected',
            'velocity': 0.0,
            'risk': 'NONE',
            'vehicle_detected': False,
            'confidence': classification['confidence'],
            'vehicle_class': '',
            'message': 'No vehicle sounds detected in audio',
        }

    # 5 ── Load for Doppler at lower SR (faster STFT + noise reduction) ───
    audio_doppler, sr = librosa.load(file_path, sr=DOPPLER_SR, mono=True,
                                      duration=MAX_AUDIO_DURATION)
    peak = np.max(np.abs(audio_doppler))
    if peak > 0:
        audio_doppler = audio_doppler / peak

    # 6 ── Dominant Segment Selection ──────────────────────────────────────
    segment = _extract_dominant_segment(audio_doppler, sr, classification['vehicle_frames'])

    # 7 ── Doppler Analysis ────────────────────────────────────────────────
    result = _doppler_analysis(segment, sr)

    # Build message
    status = result['status']
    velocity = result['velocity']
    if status == 'approaching':
        msg = f"Vehicle approaching at ~{velocity} m/s"
    elif status == 'receding':
        msg = f"Vehicle receding at ~{velocity} m/s"
    else:
        msg = f"Vehicle detected ({classification['vehicle_class']}) — stationary"

    return {
        'status': status,
        'velocity': velocity,
        'risk': result['risk'],
        'vehicle_detected': True,
        'confidence': classification['confidence'],
        'vehicle_class': classification['vehicle_class'],
        'message': msg,
    }
