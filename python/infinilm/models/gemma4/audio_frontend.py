"""Independent deterministic 16 kHz HTK magnitude Log-Mel frontend.

Implements the installed checkpoint's 20 ms semicausal analysis. No model or
Transformers dependency is used here; NumPy performs the host audio frontend.
"""
import numpy as np


class Gemma4AudioFrontend:
    sampling_rate = 16000
    frame_length = 320
    hop_length = 160
    fft_length = 512
    feature_size = 128

    def __init__(self):
        self.window = np.hanning(self.frame_length + 1)[:-1].astype(np.float32)
        mel_max = 2595.0 * np.log10(1.0 + 8000.0 / 700.0)
        mel_points = np.linspace(0.0, mel_max, self.feature_size + 2)
        hz = 700.0 * (np.power(10, mel_points / 2595.0) - 1.0)
        bins = np.linspace(0, self.sampling_rate // 2, self.fft_length // 2 + 1)
        differences = np.diff(hz)
        slopes = hz[None, :] - bins[:, None]
        rising = -slopes[:, :-2] / differences[:-1]
        falling = slopes[:, 2:] / differences[1:]
        self.filters = np.maximum(np.zeros(1), np.minimum(rising, falling))
        self.mel_floor = np.array(0.001, dtype=np.float64)

    def __call__(self, waveform, *, sampling_rate=16000,
                 pad_to_multiple_of=None, max_length=None):
        x = np.asarray(waveform)
        if sampling_rate != self.sampling_rate or x.ndim != 1 or x.dtype != np.float32:
            raise ValueError('[Gemma4Audio] expected mono float32 waveform at 16000 Hz')
        if not np.isfinite(x).all():
            raise ValueError('[Gemma4Audio] waveform contains NaN or Inf')
        if max_length is not None:
            if max_length < 0:
                raise ValueError('[Gemma4Audio] max_length must be nonnegative')
            x = x[:max_length]
        real_samples = len(x)
        if pad_to_multiple_of is not None:
            if pad_to_multiple_of < 1:
                raise ValueError('[Gemma4Audio] pad multiple must be positive')
            target = ((len(x) + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
            x = np.pad(x, (0, target - len(x)))
        padded = np.pad(x, (self.frame_length // 2, 0))
        count = max(0, (len(padded) - (self.frame_length + 1)) // self.hop_length + 1)
        if count:
            frames = np.lib.stride_tricks.as_strided(
                padded, shape=(1, count, self.frame_length + 1),
                strides=(padded.strides[0] * len(padded),
                         padded.strides[0] * self.hop_length, padded.strides[0]),
                writeable=False)[..., :-1]
            spectrum = np.fft.rfft(frames * self.window, n=self.fft_length, axis=-1)
            features = np.log(np.matmul(np.abs(spectrum), self.filters) + self.mel_floor)[0]
        else:
            features = np.empty((0, self.feature_size), dtype=np.float64)
        # Last sample in each 321-point unfold must precede the true end.
        ends = np.arange(count) * self.hop_length + self.frame_length
        mask = ends < real_samples + self.frame_length // 2
        features = features.astype(np.float32) * mask[:, None]
        return {'input_features': features[None], 'input_features_mask': mask[None]}


def extract_log_mel(waveform, **kwargs):
    return Gemma4AudioFrontend()(waveform, **kwargs)
