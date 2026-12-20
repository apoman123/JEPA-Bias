"""Log-mel spectrogram front-end for the PreVer-Bias acoustic encoder."""

from __future__ import annotations

import torch
import torch.nn as nn


def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    """Convert Hz to the mel scale (O'Shaughnessy approximation).

    Args:
        hz: Frequency tensor in Hz.

    Returns:
        Tensor of the same shape in mel.
    """
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    """Convert mel scale to Hz.

    Args:
        mel: Mel-scale tensor.

    Returns:
        Tensor of the same shape in Hz.
    """
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Build a triangular mel filterbank.

    Args:
        sample_rate: Waveform sample rate in Hz.
        n_fft: STFT window size in samples.
        n_mels: Number of mel bands.
        f_min: Lowest filter center frequency in Hz.
        f_max: Highest filter center frequency in Hz (default: sr/2).

    Returns:
        Filterbank tensor of shape (n_mels, n_fft // 2 + 1).
    """
    if f_max is None:
        f_max = sample_rate / 2.0
    f_min = max(f_min, 0.0)
    f_max = min(f_max, sample_rate / 2.0)

    mel_points = hz_to_mel(torch.linspace(f_min, f_max, n_mels + 2))
    hz_points = mel_to_hz(mel_points)
    bins = torch.floor((n_fft + 1) * hz_points / sample_rate).long()

    filterbank = torch.zeros(n_mels, n_fft // 2 + 1, dtype=torch.float32)
    for i in range(n_mels):
        left, center, right = bins[i].item(), bins[i + 1].item(), bins[i + 2].item()
        center = max(left + 1, min(center, n_fft // 2))
        right = max(center + 1, min(right, n_fft // 2 + 1))
        if center > left:
            filterbank[i, left:center] = (
                torch.arange(center - left, dtype=torch.float32) / (center - left)
            )
        if right > center:
            filterbank[i, center:right] = (
                torch.arange(right - center, 0, -1, dtype=torch.float32) / (right - center)
            )
    return filterbank


class LogMelFrontend(nn.Module):
    """Compute log-mel spectrogram features from raw waveforms.

    Batch members must share the same waveform length (pad on the caller
    side); variable-length handling is a corpus-prep responsibility.

    Args:
        sample_rate: Waveform sample rate in Hz (default 16000).
        n_fft: STFT window size (default 400 = 25 ms at 16 kHz).
        hop: STFT hop size (default 160 = 10 ms at 16 kHz).
        n_mels: Number of mel bands (proposal Appendix D: 128).
        f_min: Lowest filter center frequency in Hz.
        f_max: Highest filter center frequency in Hz.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop: int = 160,
        n_mels: int = 128,
        f_min: float = 20.0,
        f_max: float | None = None,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop = hop
        self.n_mels = n_mels
        self.register_buffer(
            "mel_filterbank",
            mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max),
            persistent=False,
        )

    def frames_to_seconds(self, n_frames: int) -> float:
        """Convert a frame count to seconds (approximate, center=True STFT)."""
        return n_frames * self.hop / self.sample_rate

    def seconds_to_frames(self, seconds: float) -> int:
        """Convert seconds to an approximate frame count."""
        return max(1, int(round(seconds * self.sample_rate / self.hop)))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute log-mel features.

        Args:
            waveform: Float tensor of shape (B, T) in [-1, 1].

        Returns:
            Log-mel tensor of shape (B, n_mels, n_frames).
        """
        if waveform.dim() != 2:
            raise ValueError(f"expected (B, T) waveform, got shape {tuple(waveform.shape)}")
        window = torch.hann_window(self.n_fft, device=waveform.device, dtype=waveform.dtype)
        specs = []
        for x in waveform:
            stft = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            specs.append(stft.abs().pow(2))
        power = torch.stack(specs, dim=0)  # (B, F, T_frames) complex magnitude^2
        mel = power.transpose(1, 2) @ self.mel_filterbank.to(power.device).T  # (B, T, n_mels)
        return torch.log(mel + 1e-5).transpose(1, 2)  # (B, n_mels, T)