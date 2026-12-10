"""Acoustic Messenger - 2-tone FSK (0 = 1000 Hz, 1 = 2000 Hz) over sound.

Usage:
  python acoustic_messenger.py validate
  python acoustic_messenger.py transmit --bits 10110011... --out tx.wav [--play]
  python acoustic_messenger.py decode rec.wav --nbits 32 --start 0.50     # manual start
  python acoustic_messenger.py decode rec.wav --nbits 32 --auto           # auto sync (preamble)
  python acoustic_messenger.py decode rec.wav --truth BITS --log trials.csv --label dist_1m
  python acoustic_messenger.py record --seconds 8 --out rec.wav           # needs sounddevice
"""
import argparse, csv, os, sys
import numpy as np
from scipy.io import wavfile

FS, F0, F1, TB = 44100, 1000.0, 2000.0, 0.1
PREAMBLE = [1, 0, 1, 0, 1, 1, 0, 0]          # known bits used only for auto-sync


# ---------------------------------------------------------------- DFT
def dft(x):
    """Direct O(N^2) DFT: X[k] = sum_n x[n] exp(-j 2 pi k n / N)."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N) @ x


def validate_dft(fs=8000, N=256):
    """Compare direct DFT with np.fft.fft; check tone lands in the right bin."""
    rng = np.random.default_rng(0)
    lines = []
    for name, x in [("random", rng.standard_normal(N)),
                    ("impulse", np.eye(1, N, 5)[0]),
                    ("tone 1000 Hz", np.sin(2 * np.pi * 1000 * np.arange(N) / fs))]:
        err = np.max(np.abs(dft(x) - np.fft.fft(x)))
        lines.append(f"{name:14s} max|DFT - FFT| = {err:.2e}  {'PASS' if err < 1e-9 else 'FAIL'}")
    x = np.sin(2 * np.pi * 1000 * np.arange(N) / fs)
    k = int(np.argmax(np.abs(dft(x))[:N // 2]))
    lines.append(f"tone peak bin k={k} -> f = k*fs/N = {k * fs / N:.1f} Hz (expected 1000.0)")
    return "\n".join(lines)


# ---------------------------------------------------------------- Tx
def modulate(bits, fs=FS, tb=TB, f0=F0, f1=F1, amp=0.8):
    """Phase-continuous FSK; consecutive equal bits give one continuous tone."""
    spb = int(round(tb * fs))
    freq = np.repeat([f1 if b else f0 for b in bits], spb)
    phase = 2 * np.pi * np.cumsum(freq) / fs
    return amp * np.sin(phase)


def make_message(payload, fs=FS, tb=TB, f0=F0, f1=F1, lead=0.5, tail=0.5, with_preamble=True):
    bits = (PREAMBLE if with_preamble else []) + list(payload)
    sig = modulate(bits, fs, tb, f0, f1)
    z = lambda s: np.zeros(int(s * fs))
    start = lead + (len(PREAMBLE) * tb if with_preamble else 0)   # payload start (s)
    return np.concatenate([z(lead), sig, z(tail)]), start


def save_wav(path, x, fs=FS):
    wavfile.write(path, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def load_wav(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.abs(x).max() > 0:
        x /= np.abs(x).max()
    return fs, x


# ---------------------------------------------------------------- Rx
def tone_mag(seg, f, fs):
    """|direct DFT| of one segment at frequency f (normalised so a unit sine ~ 0.5)."""
    n = np.arange(len(seg))
    return abs(np.sum(seg * np.exp(-2j * np.pi * f * n / fs))) / len(seg)


def demodulate(x, fs, start, nbits, tb=TB, f0=F0, f1=F1):
    """Compare magnitudes near f0 and f1 inside each bit interval."""
    spb = int(round(tb * fs))
    s0 = int(round(start * fs))
    bits, mags = [], []
    for i in range(nbits):
        seg = x[s0 + i * spb: s0 + (i + 1) * spb]
        if len(seg) < spb:
            seg = np.pad(seg, (0, spb - len(seg)))
        m0, m1 = tone_mag(seg, f0, fs), tone_mag(seg, f1, fs)
        bits.append(int(m1 > m0))
        mags.append((m0, m1))
    return bits, np.array(mags)


def auto_sync(x, fs, tb=TB, f0=F0, f1=F1, max_search=None, step_div=20):
    """Find the payload start by scoring the known preamble at many offsets."""
    spb = int(round(tb * fs))
    step = max(1, spb // step_div)
    n = len(x) - len(PREAMBLE) * spb
    if max_search:
        n = min(n, int(max_search * fs))
    best, best_s = -1e9, 0
    for s in range(0, max(n, 1), step):
        _, m = demodulate(x, fs, s / fs, len(PREAMBLE), tb, f0, f1)
        score = sum((m[i, 1] - m[i, 0]) * (1 if b else -1) for i, b in enumerate(PREAMBLE))
        if score > best:
            best, best_s = score, s
    return (best_s + len(PREAMBLE) * spb) / fs   # payload start time


def ber(tx, rx):
    tx, rx = np.array(tx), np.array(rx)
    return float(np.mean(tx != rx))


def log_trial(path, **row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- CLI
def parse_bits(s):
    return [int(c) for c in s if c in "01"]


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    t = sub.add_parser("transmit")
    t.add_argument("--bits", default=None, help="payload bits; default = random 32")
    t.add_argument("--out", default="tx.wav"); t.add_argument("--tb", type=float, default=TB)
    t.add_argument("--f0", type=float, default=F0); t.add_argument("--f1", type=float, default=F1)
    t.add_argument("--play", action="store_true")
    d = sub.add_parser("decode")
    d.add_argument("wav"); d.add_argument("--nbits", type=int, default=32)
    d.add_argument("--start", type=float, help="manual payload start time (s)")
    d.add_argument("--auto", action="store_true"); d.add_argument("--tb", type=float, default=TB)
    d.add_argument("--f0", type=float, default=F0); d.add_argument("--f1", type=float, default=F1)
    d.add_argument("--truth", help="transmitted bits (for BER)"); d.add_argument("--log")
    d.add_argument("--label", default="")
    r = sub.add_parser("record")
    r.add_argument("--seconds", type=float, default=8); r.add_argument("--out", default="rec.wav")
    a = p.parse_args()

    if a.cmd == "validate":
        print(validate_dft())
    elif a.cmd == "transmit":
        bits = parse_bits(a.bits) if a.bits else list(np.random.randint(0, 2, 32))
        x, start = make_message(bits, FS, a.tb, a.f0, a.f1)
        save_wav(a.out, x)
        print("payload:", "".join(map(str, bits)), f"\nsaved {a.out}; payload starts at {start:.3f} s")
        if a.play:
            import sounddevice as sd
            sd.play(x, FS); sd.wait()
    elif a.cmd == "decode":
        fs, x = load_wav(a.wav)
        if a.auto or a.start is None:
            start = auto_sync(x, fs, a.tb, a.f0, a.f1)
            print(f"auto-sync: payload start = {start:.3f} s")
        else:
            start = a.start
        bits, mags = demodulate(x, fs, start, a.nbits, a.tb, a.f0, a.f1)
        print("decoded:", "".join(map(str, bits)))
        if a.truth:
            tr = parse_bits(a.truth)
            b = ber(tr, bits)
            print(f"BER = {int(round(b * len(tr)))}/{len(tr)} = {b:.4f}")
            if a.log:
                log_trial(a.log, label=a.label, wav=a.wav, nbits=len(tr), start=round(start, 4), ber=b)
    elif a.cmd == "record":
        import sounddevice as sd
        print("recording..."); y = sd.rec(int(a.seconds * FS), FS, 1); sd.wait()
        save_wav(a.out, y[:, 0]); print("saved", a.out)


if __name__ == "__main__":
    main()
