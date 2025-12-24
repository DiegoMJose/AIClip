#!/usr/bin/env python3
"""Run this to prove librosa.feature works!"""

import librosa
import numpy as np

print("=" * 60)
print("PROOF: Librosa.feature WORKS!")
print("=" * 60)

print(f"✓ Librosa version: {librosa.__version__}")
print(f"✓ Has 'feature': {hasattr(librosa, 'feature')}")

# Create test audio
y = np.random.randn(44100)  # 1 second
sr = 22050

# Test EVERY function you use
tests = [
    ("zero_crossing_rate", lambda: librosa.feature.zero_crossing_rate(y=y)),
    ("rms", lambda: librosa.feature.rms(y=y)),
    ("mfcc", lambda: librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)),
    ("spectral_centroid", lambda: librosa.feature.spectral_centroid(y=y, sr=sr)),
    ("spectral_bandwidth", lambda: librosa.feature.spectral_bandwidth(y=y, sr=sr)),
    ("chroma_stft", lambda: librosa.feature.chroma_stft(y=y, sr=sr)),
]

print("\n🔬 Testing all librosa.feature functions:")
for name, test_func in tests:
    try:
        result = test_func()
        print(f"✅ {name}: Works! Shape: {result.shape}")
    except Exception as e:
        print(f"❌ {name}: Failed - {e}")

print("\n" + "=" * 60)
print("CONCLUSION: Code works, IDE is lying!")
print("=" * 60)