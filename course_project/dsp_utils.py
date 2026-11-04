"""
dsp_utils.py -- GIVEN helper functions for the EN.520.344 speech denoising project.

You do not need to change anything in this file, but please read it: every
function is short and the comments explain the signal-processing idea behind it.

Conventions used everywhere
---------------------------
* A discrete-time signal x[n] is a 1-D NumPy array.  x[0] is the first sample.
* fs is the sampling rate in Hz (16000 for all project files).
  Sample n happens at time t = n / fs seconds.
* omega (w) is the normalized angular frequency in rad/sample.
  An analog frequency F (Hz) corresponds to  omega = 2*pi*F/fs  (Lecture 1).
  omega = pi  <->  F = fs/2 = 8000 Hz (the highest frequency we can represent).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile


# ===========================================================================
# 1. DTFT and inverse DTFT
# ===========================================================================

def dtft(x, omegas, n0=0):
    """Evaluate the DTFT  X(e^{jw}) = sum_n x[n] e^{-jwn}  directly (Lecture 4).

    Parameters
    ----------
    x      : array with the samples x[n0], x[n0+1], ..., x[n0+N-1]
    omegas : array of frequencies (rad/sample) at which X is evaluated
    n0     : time index of the first sample (use n0 < 0 for non-causal x)

    Returns
    -------
    X : complex array, X[k] = X(e^{j omegas[k]})

    This is a literal implementation of the formula: for every frequency it
    multiplies x[n] by the complex exponential e^{-jwn} and adds everything up.
    It costs N * len(omegas) multiplications, so only use it on SHORT signals
    (a few thousand samples).  For long signals use fast_dtft().
    """
    x = np.asarray(x, dtype=float)
    n = n0 + np.arange(len(x))
    E = np.exp(-1j * np.outer(omegas, n))     # row k holds e^{-j w_k n} for all n
    return E @ x                              # row k: sum_n x[n] e^{-j w_k n}


def fast_dtft(x, K=None):
    """Sample the DTFT of x[0..N-1] at K equally spaced frequencies

        omega_k = 2*pi*k/K,   k = 0, 1, ..., K-1     (covering one period [0, 2*pi))

    The values are IDENTICAL to dtft(x, omega_k), but they are computed with the
    Fast Fourier Transform (FFT) algorithm, which is thousands of times faster
    for long signals.  You will learn how the FFT works later in the course;
    for now treat it as "a fast way to evaluate the DTFT on a uniform grid".

    K is the number of frequency points on [0, 2*pi).  It must be at least
    len(x).  If K is not given, K = len(x) = N is used, which gives one point
    every fs/N Hz -- fine for all plots in this project.  (A larger K just
    gives a denser grid; x is padded with zeros to length K.)

    Returns
    -------
    omegas : array of the K frequencies in [0, 2*pi)
    X      : complex array of DTFT values X(e^{j omega_k})
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if K is None:
        K = N
    if K < N:
        raise ValueError(f"K={K} must be >= len(x)={N}")
    omegas = 2 * np.pi * np.arange(K) / K
    X = np.fft.fft(x, n=K)          # x is padded with zeros up to length K
    return omegas, X


def idtft(X, N):
    """Inverse DTFT from K uniform DTFT samples X(e^{j 2 pi k / K}).

    The inverse DTFT is the integral

        x[n] = 1/(2 pi) * integral over one period of X(e^{jw}) e^{jwn} dw.

    We only know X at the K grid points, so the integral is replaced by a sum
    (a Riemann sum with step dw = 2 pi / K):

        x[n] ~= 1/K * sum_{k=0}^{K-1} X(e^{j w_k}) e^{j w_k n},   n = 0..N-1

    np.fft.ifft computes exactly this sum, fast.

    IMPORTANT: the result is exact only if the true signal is no longer than K
    samples.

    Returns the first N samples as a REAL array.  All signals in this project
    are real; the computed result has an imaginary part of only round-off size
    (~1e-16), which is dropped here.  (If X is not the DTFT of a real signal,
    the imaginary part is large, and an error is raised instead.)
    """
    x = np.fft.ifft(X)[:N]
    if np.max(np.abs(x.imag)) > 1e-6 * max(np.max(np.abs(x.real)), 1e-12):
        raise ValueError("idtft: the result is not a real signal. Is X the DTFT of a real signal "
                         "(the same values at w and 2*pi - w)?")
    return x.real


# ===========================================================================
# 2. The filter (GIVEN)
# ===========================================================================

def make_filter(fc_hz, fs, num_taps=101):
    """Return the impulse response h[n] of the filter used in this project.

    The filter is an LTI system: filtering x[n] means the convolution
    y[n] = x[n] * h[n], and in the frequency domain Y(e^{jw}) = X(e^{jw}) H(e^{jw}).
    fc_hz is a frequency (in Hz) that you choose; Task 2.1 shows what it does.

    The output y = np.convolve(x, h) has N + M - 1 samples and is shifted by
    D = (num_taps-1)/2 samples (50 samples = 3 ms for 101 samples; you cannot
    hear this).  To compare it sample-by-sample with a length-N signal, use
        y_aligned = y[D : D + N]

    Parameters
    ----------
    fc_hz    : frequency setting in Hz (0 < fc_hz < fs/2)
    fs       : sampling rate in Hz
    num_taps : filter length M (use an odd number)

    Returns
    -------
    h : array of length num_taps, the impulse response h[0], ..., h[M-1]

    Extra information (not needed for the project)
    ----------------------------------------------
    This kind of filter is called a "low-pass filter" and fc_hz its "cutoff
    frequency"; you will study filters like this later in the course.  It is
    made from h_ideal[n] = sin(wc n) / (pi n), wc = 2*pi*fc/fs: num_taps samples
    of it are kept, shifted to start at n = 0 (hence the shift D above), and
    the ends are tapered smoothly (a "Hamming window").
    """
    M = int(num_taps)
    wc = 2 * np.pi * fc_hz / fs                        # fc in rad/sample
    n = np.arange(M) - (M - 1) / 2                     # centred time axis
    h_ideal = (wc / np.pi) * np.sinc(wc * n / np.pi)   # = sin(wc n)/(pi n)
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(M) / (M - 1))   # Hamming
    h = h_ideal * window
    return h / np.sum(h)


# ===========================================================================
# 3. Audio: reading, writing, listening
# ===========================================================================

def load_wav(path):
    """Read a wav file.  Returns (x, fs) with x a float array in [-1, 1]."""
    fs, x = wavfile.read(path)
    if x.ndim > 1:                     # stereo -> mono
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x / float(np.iinfo(x.dtype).max)
    return x.astype(float), fs


def save_wav(path, x, fs):
    """Write a float signal to a 16-bit wav file.

    Samples outside [-1, 1] cannot be stored, so the signal is scaled down if
    needed (a message is printed).
    """
    x = np.real(np.asarray(x, dtype=complex)).astype(float)
    peak = np.max(np.abs(x))
    if peak > 1.0:
        print(f"save_wav: peak {peak:.2f} > 1, scaling signal by {1/peak:.3f}")
        x = x / peak
    wavfile.write(path, fs, (x * 32767).astype(np.int16))


def listen(x, fs, label=""):
    """Show an audio player for x in the notebook.

    The volume is NOT normalized: a quiet signal sounds quiet, so you can
    compare loudness between players.  (Signals louder than 1 are scaled
    down to avoid distortion, and a note is printed.)
    Use headphones and keep the volume constant while comparing.
    """
    from IPython.display import Audio, display
    x = np.real(np.asarray(x, dtype=complex)).astype(float)
    peak = np.max(np.abs(x))
    note = ""
    if peak > 1.0:
        x = x / peak
        note = f"  (scaled down by {peak:.2f} to avoid clipping)"
    print(f"▶ {label}{note}")
    display(Audio(x, rate=fs, normalize=False))


# ===========================================================================
# 4. Plotting
# ===========================================================================

def plot_waveform(x, fs, ax=None, label=None, t_start=0.0, **kwargs):
    """Plot x[n] against time t = n/fs (seconds).

    t_start : time of the first sample (useful when plotting a segment)
    kwargs  : passed on to ax.plot (e.g. alpha=0.7, color="C1")
    Returns the axis, so several signals can be drawn on the same axis.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    t = t_start + np.arange(len(x)) / fs
    ax.plot(t, np.real(x), label=label, **kwargs)
    ax.set_xlabel("time t (s)")
    ax.set_ylabel("amplitude")
    ax.grid(True, alpha=0.3)
    if label is not None:
        ax.legend(loc="upper right")
    return ax


def to_db(X):
    """Magnitude in decibels: 20*log10(|X|).

    Why dB?  The DTFT magnitude of speech spans a huge range: the strongest
    components are thousands of times larger than the weak ones.  On a linear
    axis the weak ones all look like 0.  The logarithm compresses this range:
        |X| x 10   ->  +20 dB        |X| x 2   ->  about +6 dB
        |X| x 0.1  ->  -20 dB        |X| x 0.5 ->  about -6 dB
        |X| x 0.01 ->  -40 dB        |X| x 1   ->   0 dB
    Differences in dB are ratios of magnitudes: "20 dB lower" = 10 times smaller.
    (A tiny constant avoids log10(0) = -infinity.)
    """
    return 20 * np.log10(np.abs(X) + 1e-12)


def plot_magnitude(omegas, X, fs=None, db=True, ax=None, label=None,
                   full_range=False, **kwargs):
    """Plot the magnitude |X(e^{jw})| of a DTFT.

    Parameters
    ----------
    omegas     : frequencies in rad/sample (e.g. from fast_dtft)
    X          : complex DTFT values at those frequencies
    fs         : if given, a second x-axis with F in Hz is drawn on top
    db         : True -> 20*log10|X| in dB (see to_db),  False -> linear |X|
    ax         : matplotlib axis to draw on (a new figure is made if None)
    label      : legend label
    full_range : False -> show 0 <= w <= pi (enough for real signals)
                 True  -> show the whole period 0 <= w < 2*pi
    kwargs     : passed on to ax.plot (e.g. color, alpha, linewidth)

    The bottom axis shows w/pi, so 1.0 means w = pi (= fs/2 Hz).
    Returns the axis, so several spectra can be drawn on the same axis.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.5))
    omegas = np.asarray(omegas)
    mag = to_db(X) if db else np.abs(X)
    keep = np.ones_like(omegas, dtype=bool) if full_range else (omegas <= np.pi)
    ax.plot(omegas[keep] / np.pi, mag[keep], label=label, **kwargs)
    ax.set_xlabel(r"$\omega / \pi$   (normalized frequency)")
    ax.set_ylabel(r"$|X(e^{j\omega})|$ (dB)" if db else r"$|X(e^{j\omega})|$")
    ax.grid(True, alpha=0.3)
    _add_hz_axis(ax, fs)
    if label is not None:
        ax.legend(loc="upper right")
    return ax


def _add_hz_axis(ax, fs):
    """Add a top x-axis in Hz (once per axis): F = (w/pi) * fs/2."""
    if fs is None or getattr(ax, "_has_hz_axis", False):
        return
    top = ax.secondary_xaxis("top", functions=(lambda w: w * fs / 2,
                                               lambda f: 2 * f / fs))
    top.set_xlabel("F (Hz)")
    ax._has_hz_axis = True
