"""Simulated controlled experiments (prediction -> >=3 settings -> >=3 trials each).
Run:  python run_experiments.py      -> results/ (plots + trials.csv)
Real acoustic trials: use `acoustic_messenger.py decode ... --log real_trials.csv`.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from acoustic_messenger import *

OUT = "results"; os.makedirs(OUT, exist_ok=True)
NB, NT = 64, 5                       # payload bits per trial, trials per setting


def channel(x, fs, snr_db=None, tone=None, rng=None):
    """Additive white noise at given SNR (dB) and/or a tonal interferer (f_hz, rel_amp)."""
    y = x.copy()
    if tone:
        f, a = tone
        y += a * 0.8 * np.sin(2 * np.pi * f * np.arange(len(y)) / fs + rng.uniform(0, 6.28))
    if snr_db is not None:
        p = 0.8 ** 2 / 2
        y += rng.standard_normal(len(y)) * np.sqrt(p / 10 ** (snr_db / 10))
    return y


def trial(seed, tb=TB, f0=F0, f1=F1, fs=FS, snr=None, tone=None, offset_frac=0.0):
    rng = np.random.default_rng(seed)
    bits = list(rng.integers(0, 2, NB))
    x, start = make_message(bits, fs, tb, f0, f1, with_preamble=False, lead=0.3, tail=0.3)
    start = 0.3
    y = channel(x, fs, snr, tone, rng)
    rx, _ = demodulate(y, fs, start + offset_frac * tb, NB, tb, f0, f1)
    return ber(bits, rx)


EXPERIMENTS = {
 "bit_duration": dict(
    title="Bit duration (white noise SNR = -10 dB)", xlabel="bit duration (ms)", log=True,
    series={"noise -10 dB": [(tb * 1000, dict(tb=tb, snr=-10)) for tb in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)]}),
 "tone_separation": dict(
    title="Tone separation (f0 = 1000 Hz, bit = 20 ms, 1/T = 50 Hz)", xlabel="f1 - f0 (Hz)", log=True,
    series={"SNR -10 dB": [(d, dict(tb=0.02, f1=1000 + d, snr=-10)) for d in (1000, 200, 100, 50, 25, 10, 5)],
            "SNR -20 dB": [(d, dict(tb=0.02, f1=1000 + d, snr=-20)) for d in (1000, 200, 100, 50, 25, 10, 5)]}),
 "interference": dict(
    title="Background interference (bit = 20 ms)", xlabel="interference level", log=False,
    series={"white noise: SNR dB (-> weaker left)": [(s, dict(tb=0.02, snr=s)) for s in (20, 0, -10, -15, -20)],
            "tone @1000 Hz: rel. amplitude": [(a, dict(tb=0.02, tone=(1000, a))) for a in (0.1, 0.3, 0.6, 1.0, 1.5)],
            "tone @1500 Hz (between): rel. amplitude": [(a, dict(tb=0.02, tone=(1500, a))) for a in (0.1, 0.3, 0.6, 1.0, 1.5)]}),
 "timing_offset": dict(
    title="Timing offset of bit boundaries (bit = 100 ms)", xlabel="start error (fraction of a bit)", log=False,
    series={"clean": [(o, dict(offset_frac=o)) for o in (0, 0.1, 0.25, 0.5, 0.75)],
            "SNR 0 dB": [(o, dict(offset_frac=o, snr=0)) for o in (0, 0.1, 0.25, 0.5, 0.75)]}),
}


def run_all():
    rows = []
    for name, ex in EXPERIMENTS.items():
        plt.figure(figsize=(6.5, 4))
        for sname, settings in ex["series"].items():
            xs, means, lo, hi = [], [], [], []
            for xv, kw in settings:
                b = [trial(1000 * i + 7, **kw) for i in range(NT)]
                for i, v in enumerate(b):
                    rows.append(dict(experiment=name, series=sname, setting=xv, trial=i + 1, ber=v))
                xs.append(xv); means.append(np.mean(b)); lo.append(np.mean(b) - min(b)); hi.append(max(b) - np.mean(b))
            plt.errorbar(xs, means, yerr=[lo, hi], marker="o", capsize=3, label=sname)
        if ex["log"]: plt.xscale("log")
        plt.axhline(0.5, color="gray", ls=":", lw=1); plt.ylim(-0.03, 0.6)
        plt.xlabel(ex["xlabel"]); plt.ylabel("BER (mean, min-max of 5 trials)")
        plt.title(ex["title"], fontsize=10); plt.grid(alpha=.3); plt.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(f"{OUT}/exp_{name}.png", dpi=150); plt.close()
    import csv
    with open(f"{OUT}/trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    # summary
    import collections
    agg = collections.defaultdict(list)
    for r in rows: agg[(r["experiment"], r["series"], r["setting"])].append(r["ber"])
    with open(f"{OUT}/summary.txt", "w") as f:
        for k, v in agg.items():
            f.write(f"{k[0]:16s} {k[1]:42s} {k[2]:>8}  mean BER={np.mean(v):.3f}  trials={['%.2f' % q for q in v]}\n")
    print(open(f"{OUT}/summary.txt").read())


def figures():
    # 1) waveform + spectrum of "1011" (the example from the brief)
    bits = [1, 0, 1, 1]
    x = modulate(bits); t = np.arange(len(x)) / FS
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(t, x, lw=.8); ax[0].set_xlim(.08, .12)
    ax[0].axvline(.1, color="r", ls=":", lw=1)
    ax[0].set_title("Waveform of 1011, zoom at bit1->bit2 (red = boundary)", fontsize=9); ax[0].set_xlabel("time (s)")
    f = np.fft.rfftfreq(len(x), 1 / FS); X = np.abs(np.fft.rfft(x)) / len(x) * 2
    ax[1].plot(f, X); ax[1].set_xlim(0, 4000); ax[1].set_title("Spectrum of whole message (FFT)")
    ax[1].set_xlabel("frequency (Hz)")
    _, m = demodulate(np.concatenate([x, np.zeros(10)]), FS, 0, 4)
    w = .35; idx = np.arange(4)
    ax[2].bar(idx - w / 2, m[:, 0], w, label="near 1000 Hz"); ax[2].bar(idx + w / 2, m[:, 1], w, label="near 2000 Hz")
    ax[2].set_xticks(idx); ax[2].set_xticklabels([f"bit {i+1}" for i in idx]); ax[2].legend(loc="lower right"); ax[2].set_ylim(0,.55)
    ax[2].set_title("Magnitude per bit interval -> decision")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_waveform_spectrum.png", dpi=150); plt.close()

    # 2) spectrogram of a 32-bit message
    rng = np.random.default_rng(3); pl = list(rng.integers(0, 2, 32))
    y, _ = make_message(pl); plt.figure(figsize=(8, 3.5))
    plt.specgram(y+1e-9*np.random.randn(len(y)), NFFT=2048, Fs=FS, noverlap=1536, cmap="magma"); plt.ylim(0, 4000)
    plt.xlabel("time (s)"); plt.ylabel("Hz"); plt.title("Spectrogram of transmitted message")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_spectrogram.png", dpi=150); plt.close()

    # 3) failure cause: frequency resolution 1/T vs bit duration (leakage / merging of tones)
    plt.figure(figsize=(8, 3.8))
    for tb, c in [(0.1, "C0"), (0.01, "C1"), (0.002, "C3")]:
        n = int(tb * FS); seg = np.sin(2 * np.pi * 1000 * np.arange(n) / FS) * 0.8
        Z = np.abs(np.fft.rfft(seg, 1 << 16)) / n * 2; ff = np.fft.rfftfreq(1 << 16, 1 / FS)
        plt.plot(ff, Z, c, label=f"T={tb*1000:g} ms (resolution 1/T = {1/tb:g} Hz)")
    plt.axvline(2000, color="k", ls="--", lw=.8); plt.text(2020, .5, "2000 Hz tone")
    plt.xlim(0, 4000); plt.xlabel("Hz"); plt.ylabel("magnitude"); plt.legend(fontsize=8)
    plt.title("Failure cause: short interval -> wide main lobe/leakage (1000 Hz tone, zero-padded FFT)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_failure_resolution.png", dpi=150); plt.close()

    # 4) timing-offset failure: magnitudes when start is shifted by half a bit
    pl = [1, 0, 1, 1, 0, 0, 1, 0]; x, _ = make_message(pl, with_preamble=False, lead=0.3)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for a, off in zip(ax, (0, 0.5)):
        rx, m = demodulate(x, FS, 0.3 + off * TB, 8)
        a.bar(np.arange(8) - .2, m[:, 0], .4, label="1000 Hz"); a.bar(np.arange(8) + .2, m[:, 1], .4, label="2000 Hz")
        a.set_title(f"start error {off} bit -> {''.join(map(str, rx))} (true {''.join(map(str, pl))})", fontsize=9)
    ax[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig_failure_timing.png", dpi=150); plt.close()


if __name__ == "__main__":
    with open(f"{OUT}/dft_validation.txt", "w") as f: f.write(validate_dft())
    print(validate_dft()); figures(); run_all()
