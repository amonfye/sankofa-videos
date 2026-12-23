"""Sankofa sound design: voice reverb + generative ambient bed (no loop) + intro hit + outro swell.
usage: python3 sounddesign.py in.wav out.wav seed
"""
import sys, numpy as np, scipy.io.wavfile as w
from scipy.signal import butter, sosfilt, fftconvolve

inp, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(seed)
sr, x = w.read(inp)
x = x.astype(np.float64) / 32768.0
v = x.mean(axis=1)  # voice is mono
n = len(v); t = np.arange(n) / sr

def hp(a, f, o=2): return sosfilt(butter(o, f, 'hp', fs=sr, output='sos'), a)
def lp(a, f, o=2): return sosfilt(butter(o, f, 'lp', fs=sr, output='sos'), a)
def bp(a, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'bp', fs=sr, output='sos'), a)

# --- voice cleanup: rumble cut + slight presence
v = hp(v, 75, 4)
v = v + 0.12 * bp(v, 2500, 5000)

# --- reverb: synthetic stereo IR (small hall, RT60 ~1.3 s, 25 ms predelay)
L = int(1.6 * sr); ti = np.arange(L) / sr
env = np.exp(-6.9 * ti / 1.3)
pre = int(0.025 * sr)
irs = []
for _ in range(2):
    nz = rng.standard_normal(L) * env
    nz = lp(hp(nz, 250), 6500)
    ir = np.zeros(L + pre); ir[pre:] = nz
    irs.append(ir / np.sqrt(np.sum(ir ** 2)))
wet = np.stack([fftconvolve(v, ir)[:n] for ir in irs], 1)
dry = np.stack([v, v], 1)
voice = dry + 0.16 * wet  # subtle

# --- voice envelope for ducking
e = np.abs(v); k = int(0.25 * sr)
e = np.convolve(e, np.ones(k) / k, 'same'); e = e / (e.max() + 1e-9)
duck = 1 - 0.55 * np.clip(e * 4, 0, 1)
duck = np.convolve(duck, np.ones(k) / k, 'same')

# --- generative pad: slow non-repeating chord changes (D minor modal), detuned partials
roots = [146.83, 130.81, 116.54, 174.61, 155.56, 110.0]  # D3 C3 Bb2 F3 Eb3 A2
chords = {146.83: [1, 1.2, 1.5], 130.81: [1, 1.25, 1.5], 116.54: [1, 1.25, 1.5],
          174.61: [1, 1.2, 1.5], 155.56: [1, 1.25, 1.5], 110.0: [1, 1.2, 1.5]}
pad = np.zeros((n, 2))
pos = 0; prev = None
while pos < n:
    dur = int(rng.uniform(9, 15) * sr)
    r = rng.choice([c for c in roots if c != prev]); prev = r
    seg = min(n - pos + int(3 * sr), dur + int(3 * sr))
    ts = np.arange(seg) / sr
    fade = np.minimum(1, ts / 3) * np.minimum(1, (seg / sr - ts) / 3)
    s = np.zeros((seg, 2))
    for ratio in chords[r]:
        for oct_, g in ((0.5, 0.25), (1, 0.5), (2, 0.18)):
            f = r * ratio * oct_
            for ch, det in ((0, -0.3), (1, 0.3)):
                ph = rng.uniform(0, 2 * np.pi)
                lfo = 0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.05, 0.15) * ts + ph)
                s[:, ch] += g * lfo * np.sin(2 * np.pi * (f + det) * ts + ph)
    s *= fade[:, None]
    end = min(n, pos + seg)
    pad[pos:end] += s[:end - pos]
    pos += dur
pad = np.stack([lp(pad[:, i], 1800) for i in range(2)], 1)

# --- wind / night air: brown-ish filtered noise with slow random swells
air = np.stack([bp(np.cumsum(rng.standard_normal(n)) * 0.002, 200, 1500) for _ in range(2)], 1)
sw = lp(rng.standard_normal(n), 0.2, 1); sw = 0.6 + 0.4 * sw / (np.abs(sw).max() + 1e-9)
air *= sw[:, None]

def rms(a): return np.sqrt(np.mean(a ** 2)) + 1e-12
vr = rms(v[np.abs(v) > 0.01]) if np.any(np.abs(v) > 0.01) else rms(v)
bed = pad / rms(pad) * vr * 10 ** (-20 / 20) + air / rms(air) * vr * 10 ** (-30 / 20)
bed *= duck[:, None]

# --- intro low hit (0 s) and outro swell + fade
hit_len = int(2.5 * sr); th = np.arange(hit_len) / sr
f0 = 55 * np.exp(-th * 0.6)
hit = np.sin(2 * np.pi * np.cumsum(f0) / sr) * np.exp(-th * 2.2)
hit += 0.3 * lp(rng.standard_normal(hit_len), 400) * np.exp(-th * 8)
hit = hit / np.abs(hit).max() * vr * 10 ** (-6 / 20) * 2.5
bed[:hit_len] += hit[:, None]
fi = int(1.5 * sr); bed[:fi] *= np.linspace(0, 1, fi)[:, None] ** 0.5
# outro: last 4 s swell then fade to 0 in final 1.8 s
o1, o2 = n - int(4 * sr), n - int(1.8 * sr)
bed[o1:o2] *= np.linspace(1, 1.6, o2 - o1)[:, None]
bed[o2:] *= np.linspace(1.6, 0, n - o2)[:, None]

mix = voice + bed
# fade very end to guarantee clean stop
fe = int(0.3 * sr); mix[-fe:] *= np.linspace(1, 0, fe)[:, None]
# soft limit
peak = np.abs(mix).max()
mix = mix / peak * 0.89
w.write(out, sr, (mix * 32767).astype(np.int16))
