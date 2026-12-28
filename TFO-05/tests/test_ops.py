import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tfo5.audio_ops import blur, crop, mask_segments
from tfo5.common import mata_layers, window_layers, valid_audio_tokens

def test_blur_preserves_rms_and_smooths():
    rng = np.random.default_rng(0); w = (0.1 * rng.standard_normal(16000 * 3)).astype(np.float32)   # realistic amplitude, no clipping
    b = blur(w, 20); assert abs(np.sqrt((b ** 2).mean()) - np.sqrt((w ** 2).mean())) < 1e-3
    # high-frequency content removed: correlation with a 1 kHz tone drops
    # spectral centroid drops (broadband energy smeared); output stays in [-1, 1]
    def centroid(x): X = np.abs(np.fft.rfft(x)); f = np.fft.rfftfreq(len(x), 1 / 16000); return (f * X).sum() / X.sum()
    assert centroid(b) < 0.25 * centroid(w) and np.abs(b).max() <= 1
    assert np.corrcoef(np.diff(b), np.diff(w))[0, 1] < 0.5

def test_crop_and_mask():
    w = np.arange(16000 * 10, dtype=np.float32); c = crop(w, 2.0, 5.0); assert len(c) == 16000 * 3 and c[0] == 32000
    m = mask_segments(np.ones(16000 * 2, np.float32), 0.5, 100, np.random.default_rng(1)); assert abs((m == 0).mean() - 0.5) < 0.05

def test_layer_maps():
    assert mata_layers(28) == list(range(10, 21)) and mata_layers(32) == list(range(11, 24)) and mata_layers(36) == list(range(13, 27)) and mata_layers(30) == list(range(11, 22))
    assert mata_layers(32, literal=True) == list(range(10, 21)); assert window_layers(32) == list(range(15, 28)); assert valid_audio_tokens("voxtral", 10.0) == 125 and valid_audio_tokens("qwenomni", 10.0) == 250
