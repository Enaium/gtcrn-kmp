#!/usr/bin/env python3
"""Regenerates the GTCRN golden vectors used by the JVM test.

The Kotlin implementation frames the input exactly like this script:
reflect padding of 256 samples, square-root Hann windows of 512 samples every
256 samples, the streaming GTCRN ONNX model with its three caches, and
overlap-add with the same window. The first frame only covers the padding, so
its first half is dropped; the last frame's second half is emitted by flush().

Run from the repository root:

    python3 tools/generate_golden.py [path/to/gtcrn_simple.onnx]

Requires numpy and onnxruntime.
"""

import pathlib
import sys

import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = (
    pathlib.Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "gtcrn-kmp" / "src" / "commonMain" / "resources" / "gtcrn_simple.onnx"
)
OUT_DIR = ROOT / "gtcrn-kmp" / "src" / "jvmTest" / "resources" / "golden"

N_FFT = 512
HOP = 256
SAMPLE_RATE = 16_000
LENGTH = 16_000

WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def make_signal() -> np.ndarray:
    n = np.arange(LENGTH, dtype=np.float64)
    signal = (
        0.45 * np.sin(2.0 * np.pi * 440.0 * n / SAMPLE_RATE)
        + 0.25 * np.sin(2.0 * np.pi * 1733.0 * n / SAMPLE_RATE)
        + 0.10 * np.sin(2.0 * np.pi * 37.7 * n / SAMPLE_RATE)
        + 0.05 * np.sin(2.0 * np.pi * 6000.0 * n / SAMPLE_RATE)
    )
    return signal.astype(np.float32)


def main() -> None:
    x = make_signal()
    padded = np.pad(x, (HOP, HOP), mode="reflect")

    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    conv_cache = np.zeros([2, 1, 16, 16, 33], dtype=np.float32)
    tra_cache = np.zeros([2, 3, 1, 1, 16], dtype=np.float32)
    inter_cache = np.zeros([2, 1, 33, 16], dtype=np.float32)

    ola = np.zeros(N_FFT, dtype=np.float32)
    envelope = np.zeros(N_FFT, dtype=np.float32)
    output = []
    emitted = 0
    frames = 0
    for start in range(0, len(padded) - N_FFT + 1, HOP):
        frame = (padded[start : start + N_FFT] * WINDOW).astype(np.float32)
        spectrum = np.fft.rfft(frame)
        mix = np.zeros([1, 257, 1, 2], dtype=np.float32)
        mix[0, :, 0, 0] = spectrum.real.astype(np.float32)
        mix[0, :, 0, 1] = spectrum.imag.astype(np.float32)

        enh, conv_cache, tra_cache, inter_cache = session.run(
            [],
            {
                "mix": mix,
                "conv_cache": conv_cache,
                "tra_cache": tra_cache,
                "inter_cache": inter_cache,
            },
        )
        enhanced = np.fft.irfft(enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1], n=N_FFT)
        ola += (enhanced.astype(np.float32) * WINDOW)
        envelope += WINDOW * WINDOW

        if frames > 0:
            count = min(HOP, len(x) - emitted)
            output.extend(ola[:count] / np.maximum(envelope[:count], 1e-8))
            emitted += count
        ola = np.concatenate([ola[HOP:], np.zeros(HOP, dtype=np.float32)])
        envelope = np.concatenate([envelope[HOP:], np.zeros(HOP, dtype=np.float32)])
        frames += 1

    count = min(HOP, len(x) - emitted)
    output.extend(ola[:count] / np.maximum(envelope[:count], 1e-8))
    emitted += count
    assert emitted == len(x), (emitted, len(x))

    y = np.asarray(output, dtype=np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x.tofile(OUT_DIR / "gtcrn_input.f32")
    y.tofile(OUT_DIR / "gtcrn_output.f32")
    print(f"model:  {MODEL}")
    print(f"frames: {frames}")
    print(f"input:  {x.size} samples -> {OUT_DIR / 'gtcrn_input.f32'}")
    print(f"output: {y.size} samples, peak {np.abs(y).max():.4f} -> {OUT_DIR / 'gtcrn_output.f32'}")


if __name__ == "__main__":
    main()
