# Acoustic Messenger (Signals & Systems term project, option A)

2-tone FSK: 0 = 1000 Hz, 1 = 2000 Hz, 0.1 s per bit. Requires: numpy, scipy, matplotlib (+ sounddevice for play/record).

## Run
    python acoustic_messenger.py validate                       # direct DFT vs FFT
    python run_experiments.py                                   # simulated experiments -> results/
    # Real acoustic test (laptop A -> laptop B)
    python acoustic_messenger.py transmit --bits 10110011010101001110001011110000 --out tx.wav --play
    # laptop B records (Audacity / phone / `record --seconds 8`), then:
    python acoustic_messenger.py decode rec.wav --nbits 32 --auto  --truth <bits> --log real_trials.csv --label dist_1m
    python acoustic_messenger.py decode rec.wav --nbits 32 --start 1.3 --truth <bits> --log real_trials.csv   # manual start

Message = 0.5 s silence + 8-bit preamble (for optional auto-sync) + payload + silence. For manual start use payload start time (1.3 s in tx.wav).
BER = incorrect bits / transmitted bits (payload only).

## Signal path
bits -> phase-continuous FSK (spb = tb*fs samples) -> WAV -> speaker/air/mic -> WAV ->
per bit interval: direct DFT magnitude at 1000 Hz and 2000 Hz -> larger one wins -> bits -> BER.

## Key theory (for individual questions)
- Bin spacing fs/N = 1/T. A bit of T = 0.1 s gives 10 Hz resolution; 1000 and 2000 Hz fall exactly on bins (100 and 200 whole cycles) -> no leakage.
- Shorter T -> wider main lobe (1/T) and less energy (N samples) -> more noise errors; tones closer than ~1/T blur together.
- Timing offset of half a bit puts two bits in one window -> magnitudes comparable -> ~25% BER (wrong half the time on bit changes).
- Tone interferer at f0 or f1 corrupts the decision; noise between the tones barely matters because we only look at two bins.

## Experiments provided (choose 3, one per student)
1 bit duration, 2 tone separation, 3 interference, 4 timing offset (simulated here, 5 settings x 5 trials).
Distance/position needs REAL recordings: use `decode --log`, >=3 settings x >=3 trials.
Write your prediction before running each. Include a failure case (results/fig_failure_*.png).

## Honest limits
results/ are from a software channel (additive noise/tones). Your report must also include real speaker->mic trials (>=32 bits).
Disclose AI use in your brief AI-use statement; each of you must be able to explain every line.
