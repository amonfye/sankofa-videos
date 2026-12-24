"""Sankofa sound design v2.
- reverb de base tres legere sur la voix
- automation de reverb (throws) sur les mots importants (chiffres, dates, noms propres, mots forts, fins de phrase)
- petits impacts graves sur les chiffres/dates cles
- whooshes sur les changements de plan
- nappe d'ambiance generative (pas de boucle), ducking sous la voix, intro hit, outro swell
usage: python3 sounddesign2.py in.wav words.json cuts.txt out.wav seed [throws_log.txt]
"""
import sys, json, re, numpy as np, scipy.io.wavfile as w
from scipy.signal import butter, sosfilt, fftconvolve

inp, wjson, cutsf, out, seed = sys.argv[1:6]
logf = sys.argv[6] if len(sys.argv) > 6 else None
seed = int(seed)
rng = np.random.default_rng(seed)
sr, x = w.read(inp)
x = x.astype(np.float64) / 32768.0
v = x.mean(axis=1); n = len(v)

def hp(a, f, o=2): return sosfilt(butter(o, f, 'hp', fs=sr, output='sos'), a)
def lp(a, f, o=2): return sosfilt(butter(o, f, 'lp', fs=sr, output='sos'), a)
def bp(a, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'bp', fs=sr, output='sos'), a)
def rms(a): return np.sqrt(np.mean(a ** 2)) + 1e-12

def make_ir(rt, pre, lo, hi, length):
    L = int(length * sr); ti = np.arange(L) / sr
    env = np.exp(-6.9 * ti / rt)
    irs = []
    for _ in range(2):
        nz = lp(hp(rng.standard_normal(L) * env, lo), hi)
        ir = np.zeros(L + int(pre * sr)); ir[int(pre * sr):] = nz
        irs.append(ir / np.sqrt(np.sum(ir ** 2)))
    return irs

# --- voice cleanup
v = hp(v, 75, 4)
v = v + 0.12 * bp(v, 2500, 5000)
vr = rms(v[np.abs(v) > 0.01])

# --- 1) base reverb: tres legere, courte
ir_room = make_ir(0.9, 0.018, 300, 6000, 1.2)
room = np.stack([fftconvolve(v, ir)[:n] for ir in ir_room], 1)
voice = np.stack([v, v], 1) + 0.045 * room

# --- 2) selection des mots importants
words = json.load(open(wjson))
KEY = set("""roi reine rois reines empire guerre mort morte mourir meurt tué tuée tués exil exilé exilée
brûlée brûlé vive esclaves esclave esclavage interdit interdite secret secrète secrets justice sorciers
colonial coloniale colons colonisation france française français britannique britanniques portugais
trahi trahison prison résistance résister combattu combat armée sang feu dieu christ ancêtres ancêtre
liberté libres libre fuite peuple millions million siècle siècles jamais toujours seul seule tabouret
or masque train chaise servante""".split())
toks = []
for i, wd in enumerate(words):
    raw = wd["w"]; clean = re.sub(r"[^\wÀ-ÿ']", "", raw).lower()
    prev = words[i - 1]["w"] if i else "."
    sent_start = prev.endswith((".", "?", "!")) or i == 0
    gap_after = (words[i + 1]["s"] - wd["e"]) if i + 1 < len(words) else 1.0
    sc = 0.0
    if re.search(r"\d", raw) or clean in ("millions", "million", "milliards"): sc = 3.0
    elif raw[:1].isupper() and not sent_start and len(clean) > 2: sc = 2.2
    elif clean in KEY: sc = 2.0
    if raw.endswith((".", "!", "?")) and gap_after > 0.25: sc += 1.0
    if wd["s"] < 0.4: sc = 0  # pas sur le tout premier mot
    toks.append(dict(i=i, w=raw, s=wd["s"], e=wd["e"], sc=sc, gap=gap_after))

# regroupe "4 ,2 millions" / "150 euros" : le throw porte sur la fin du groupe
for t in toks:
    if t["sc"] >= 3.0:
        j = t["i"]
        while j + 1 < len(toks) and (re.search(r"\d|^,", toks[j + 1]["w"]) or
              re.sub(r"[^\w]", "", toks[j + 1]["w"]).lower() in ("millions", "million", "euros", "ans", "siècle", "d'euros", "francs")):
            j += 1
        t["s_grp"], t["e"] = t["s"], toks[j]["e"]
        if j > t["i"] and toks[j]["w"].endswith((".", "!", "?")): t["sc"] += 1.0
        for k in range(t["i"] + 1, j + 1): toks[k]["sc"] = 0

cand = sorted([t for t in toks if t["sc"] >= 2.0], key=lambda t: -t["sc"])
chosen = []
dur = n / sr
max_throws = int(dur / 6.5)
for t in cand:
    if len(chosen) >= max_throws: break
    key = re.sub(r"[^\w]", "", t["w"]).lower()
    if any(re.sub(r"[^\w]", "", c["w"]).lower() == key for c in chosen): continue
    if all(abs(t["s"] - c["s"]) > 2.0 for c in chosen):
        chosen.append(t)
chosen.sort(key=lambda t: t["s"])

# --- 3) throws : envoi du mot vers une grande reverb sombre + un echo discret
ir_hall = make_ir(2.6, 0.035, 350, 4500, 3.2)
send = np.zeros(n)
fd = int(0.015 * sr)
for t in chosen:
    a = max(0, int((t["s"] - 0.02) * sr)); b = min(n, int((t["e"] + 0.04) * sr))
    if b - a < 2 * fd: continue
    win = np.ones(b - a); win[:fd] = np.linspace(0, 1, fd); win[-fd:] = np.linspace(1, 0, fd)
    g = 1.0 if t["sc"] >= 3 else 0.8
    send[a:b] += v[a:b] * win * g
hall = np.stack([fftconvolve(send, ir)[:n] for ir in ir_hall], 1)
# echo ping-pong discret (380 ms) sur le meme envoi
d = int(0.38 * sr); echo = np.zeros((n, 2))
sf = lp(hp(send, 400), 5000)
for k, (ch, gk) in enumerate(((0, 0.22), (1, 0.13), (0, 0.07))):
    off = d * (k + 1)
    if off < n: echo[off:, ch] += sf[:n - off] * gk
voice = voice + 0.26 * hall + echo

# --- 4) impacts graves sur les chiffres/dates cles (max 4)
hits = [t for t in chosen if re.search(r"\d", t["w"])][:4]
def sub_hit(length=1.6, f_start=70, f_end=38):
    L = int(length * sr); th = np.arange(L) / sr
    f = f_end + (f_start - f_end) * np.exp(-th * 6)
    s = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-th * 3.0)
    s += 0.25 * lp(rng.standard_normal(L), 300) * np.exp(-th * 14)
    return s / np.abs(s).max()
fx = np.zeros((n, 2))
for t in hits:
    s = sub_hit(); a = int(max(0, t["s"] - 0.03) * sr); b = min(n, a + len(s))
    fx[a:b] += (s[:b - a] * vr * 0.9)[:, None]

# --- 5) whooshes sur les changements de plan
cuts = [float(l) for l in open(cutsf).read().split() if l.strip()]
def whoosh(length=0.9):
    L = int(length * sr); th = np.arange(L) / sr
    env = np.sin(np.pi * th / length) ** 2
    nz = rng.standard_normal(L)
    lo_, hi_ = bp(nz, 300, 1200), bp(nz, 1500, 6000)
    mixw = th / length  # glisse du grave vers l'aigu
    s = (lo_ * (1 - mixw) + hi_ * mixw * 0.7) * env
    s /= np.abs(s).max()
    pan = np.linspace(-0.6, 0.6, L) * (1 if rng.random() > 0.5 else -1)
    return np.stack([s * (1 - pan) / 2, s * (1 + pan) / 2], 1) * 2
for c in cuts:
    s = whoosh(); a = int((c - 0.6) * sr)
    if a < 0 or a + len(s) > n: continue
    fx[a:a + len(s)] += s * vr * 10 ** (-17 / 20)

# --- 6) nappe generative + air (comme v1)
e = np.abs(v); k = int(0.25 * sr)
e = np.convolve(e, np.ones(k) / k, 'same'); e /= e.max() + 1e-9
duck = 1 - 0.55 * np.clip(e * 4, 0, 1); duck = np.convolve(duck, np.ones(k) / k, 'same')
roots = [146.83, 130.81, 116.54, 174.61, 155.56, 110.0]
thirds = {146.83: 1.2, 130.81: 1.25, 116.54: 1.25, 174.61: 1.2, 155.56: 1.25, 110.0: 1.2}
pad = np.zeros((n, 2)); pos = 0; prev = None
while pos < n:
    dd = int(rng.uniform(9, 15) * sr)
    r = rng.choice([c for c in roots if c != prev]); prev = r
    seg = min(n - pos + int(3 * sr), dd + int(3 * sr)); ts = np.arange(seg) / sr
    fade = np.minimum(1, ts / 3) * np.minimum(1, (seg / sr - ts) / 3)
    s = np.zeros((seg, 2))
    for ratio in (1, thirds[r], 1.5):
        for oct_, g in ((0.5, 0.25), (1, 0.5), (2, 0.18)):
            for ch, det in ((0, -0.3), (1, 0.3)):
                ph = rng.uniform(0, 2 * np.pi)
                lfo = 0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.05, 0.15) * ts + ph)
                s[:, ch] += g * lfo * np.sin(2 * np.pi * (r * ratio * oct_ + det) * ts + ph)
    s *= fade[:, None]; end = min(n, pos + seg)
    pad[pos:end] += s[:end - pos]; pos += dd
pad = np.stack([lp(pad[:, i], 1800) for i in range(2)], 1)
air = np.stack([bp(np.cumsum(rng.standard_normal(n)) * 0.002, 200, 1500) for _ in range(2)], 1)
swl = lp(rng.standard_normal(n), 0.2, 1); swl = 0.6 + 0.4 * swl / (np.abs(swl).max() + 1e-9)
air *= swl[:, None]
bed = pad / rms(pad) * vr * 10 ** (-20 / 20) + air / rms(air) * vr * 10 ** (-30 / 20)
bed *= duck[:, None]

# intro hit + fade in, outro swell
hl = int(2.5 * sr); bed[:hl] += (sub_hit(2.5, 60, 40) * vr * 1.2)[:, None]
fi = int(1.5 * sr); bed[:fi] *= np.linspace(0, 1, fi)[:, None] ** 0.5
o1, o2 = n - int(4 * sr), n - int(1.8 * sr)
bed[o1:o2] *= np.linspace(1, 1.6, o2 - o1)[:, None]
bed[o2:] *= np.linspace(1.6, 0, n - o2)[:, None]

mix = voice + bed + fx
fe = int(0.3 * sr); mix[-fe:] *= np.linspace(1, 0, fe)[:, None]
mix = mix / np.abs(mix).max() * 0.89
w.write(out, sr, (mix * 32767).astype(np.int16))
if logf:
    with open(logf, "w") as f:
        f.write("throws: " + " | ".join(f"{t['s']:.1f}s {t['w']}" for t in chosen) + "\n")
        f.write("impacts: " + " | ".join(f"{t['s']:.1f}s {t['w']}" for t in hits) + "\n")
        f.write("whooshes: " + " ".join(f"{c:.1f}" for c in cuts) + "\n")
