"""발표용 북소리를 코드로만 합성합니다. 녹음 샘플은 쓰지 않습니다.

설치:  pip install numpy scipy      (MP3로 저장하려면 ffmpeg도 필요, 없으면 WAV로 저장)
실행:  python drumroll.py                  45초
       python drumroll.py -t 30            전체 길이(초), 30~60
       python drumroll.py -o 북소리.mp3 --seed 7

구성:  조용한 연타 → 점점 크게 → 잠시 잦아듦 → 끝으로 갈수록 가장 크게 → 짧은 정적 → 마지막 한 방(심벌) → 여운
"""
import argparse
import shutil
import subprocess

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
TAIL = 5.0      # 마지막 한 방 뒤 여운(초)
GAP = 0.45      # 한 방 직전의 정적(초)


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def drum(rng, freq, dur, decay, bend, click):
    """북 가죽: 원형 막의 배음비를 쓰고, 친 직후 음이 살짝 내려간다."""
    t = np.arange(int(dur * SR)) / SR
    ratios = [1, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.501]
    glide = t + bend * 0.03 * (1 - np.exp(-t / 0.03))
    out = np.zeros_like(t)
    for i, r in enumerate(ratios):
        amp = 1 / (1 + i) ** 0.55 * rng.uniform(0.8, 1.2)
        out += amp * np.sin(2 * np.pi * freq * r * glide) * np.exp(-t / (decay / (1 + 0.55 * i)))
    stick = band(rng.standard_normal(len(t)), 700, 5000) * np.exp(-t / 0.006)
    return (out + click * stick) * np.minimum(1, t / 0.0008)


def snare(rng, hard):
    """작은북: 가죽 소리 + 울림줄 소리. 세게 칠수록 밝다."""
    t = np.arange(int(0.22 * SR)) / SR
    skin = sum(a * np.sin(2 * np.pi * f * rng.uniform(0.985, 1.015) * t) * np.exp(-t / d)
               for f, a, d in [(188, 1.0, .055), (331, .6, .035), (472, .3, .022)])
    wires = band(rng.standard_normal(len(t)), 1500, 5500 + 7000 * hard) * np.exp(-t / (.045 + .035 * hard))
    return (0.55 * skin + (0.7 + 0.9 * hard) * wires) * np.minimum(1, t / 0.0006)


def cymbal(rng, dur):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros((len(t), 2))
    for ch in range(2):
        noise = rng.standard_normal(len(t))
        out[:, ch] = band(noise, 5000, 16000) * np.exp(-t / .9) + .9 * band(noise, 1800, 6000) * np.exp(-t / 1.5)
        for f in rng.uniform(350, 9000, 90):
            out[:, ch] += .035 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / rng.uniform(.6, 2.2))
    return out * np.minimum(1, t / 0.002)[:, None]


def add(mix, sound, at, gain, pan=0.0):
    i = int(at * SR)
    n = min(len(sound), len(mix) - i)
    if n <= 0 or i < 0:
        return
    if sound.ndim == 1:
        a = (pan + 1) * np.pi / 4
        sound = sound[:, None] * np.array([np.cos(a), np.sin(a)]) * 1.414
    mix[i:i + n] += gain * sound[:n]


def hall(rng, x, seconds=1.7, wet=0.2):
    t = np.arange(int(seconds * SR)) / SR
    ir = np.stack([band(rng.standard_normal(len(t)), 120, 6500) for _ in range(2)], 1)
    ir *= np.exp(-6.9 * t / seconds)[:, None]
    ir[:int(.012 * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    return x + wet * np.stack([fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)


def make(total, seed):
    rng = np.random.default_rng(seed)
    hit = total - TAIL
    roll_end = hit - GAP
    mix = np.zeros((int(total * SR), 2))
    # 세기 곡선(전체 진행 비율, dB): 커졌다가 줄고, 끝에서 가장 커진다
    xs, ys = [0, .15, .45, .52, .66, .72, 1], [-15, -12.5, -4.5, -4.5, -11, -11, 0]
    curve = PchipInterpolator(xs, ys)
    db = lambda t: float(curve(min(1, t / roll_end)))
    grow = lambda t: (db(t) + 15) / 15                              # 0 → 1, 속도와 밝기도 따라간다
    level = lambda t: 10 ** (db(t) / 20) * min(1, t / 1.2 + .15)

    # 작은북 연타: 양손이 번갈아 치고, 간격과 세기가 조금씩 흔들린다
    bank = [[snare(rng, h) for _ in range(12)] for h in np.linspace(0, 1, 6)]
    t, k = 0.05, 0
    while t < roll_end:
        g = grow(t)
        hand = k % 2
        s = bank[min(5, int(g * 5.99))][rng.integers(12)]
        add(mix, s, t, .6 * level(t) * rng.uniform(.78, 1.1) * (1 if hand else .9), -.18 if hand else .18)
        t += (1 / (12.5 + 3 * g)) * rng.uniform(.9, 1.1)
        k += 1

    # 낮은 북 연타: 바닥을 울리는 두구두구
    toms = [drum(rng, f * rng.uniform(.99, 1.01), .5, .16, .5, .25) for f in (118, 118, 140, 140) for _ in range(3)]
    t, k = 0.1, 0
    while t < roll_end:
        g = grow(t)
        accent = 1.35 if k % 4 == 0 else .8
        add(mix, toms[(k % 4) * 3 + rng.integers(3)], t, .5 * level(t) * accent * rng.uniform(.88, 1.1),
            (-.45, -.15, .15, .45)[k % 4])
        t += (1 / (5 + 1.8 * g)) * rng.uniform(.975, 1.025)
        k += 1

    # 큰북: 심장 박동처럼 시작해 간격이 점점 좁아진다
    t = 0.6
    while t < roll_end - .1:
        g = grow(t)
        add(mix, drum(rng, 62, 1.1, .34, .7, .5), t, .55 * level(t) ** .8 * rng.uniform(.94, 1.05))
        t += 1.6 - .8 * g

    # 정적: 연타를 짧게 끊는다
    a, b = int(roll_end * SR), int((roll_end + .05) * SR)
    mix[a:b] *= np.linspace(1, 0, b - a)[:, None]
    mix[b:] = 0

    # 마지막 한 방
    for f, g in ((55, 1.5), (72, 1.2), (118, 1.0)):
        add(mix, drum(rng, f, 2.6, .6, .9, .8), hit, g)
    add(mix, snare(rng, 1), hit, 2.2)
    add(mix, cymbal(rng, TAIL), hit, 1.5)

    mix = hall(rng, mix)
    mix = sosfilt(butter(2, 32, "highpass", fs=SR, output="sos"), mix, axis=0)
    loud = np.sqrt((mix[int((roll_end - 3) * SR):int(roll_end * SR)] ** 2).mean())
    mix = np.tanh(mix / loud * .26)                                 # 연타 끝부분을 기준으로 부드럽게 압축
    mix *= 10 ** (-4 / 20) / np.abs(mix).max()
    fade = int(1.5 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    return mix, hit


def main():
    p = argparse.ArgumentParser(description="발표용 북소리 합성")
    p.add_argument("-t", "--seconds", type=float, default=45, help="전체 길이(초), 30~60")
    p.add_argument("-o", "--output", default="drumroll.mp3")
    p.add_argument("--seed", type=int, default=1, help="숫자를 바꾸면 연타의 결이 달라집니다")
    a = p.parse_args()
    if not 30 <= a.seconds <= 60:
        raise SystemExit("길이는 30~60초로 지정하세요.")
    x, hit = make(a.seconds, a.seed)
    pcm = (x * 32767).astype("<i2")
    if a.output.lower().endswith(".mp3") and shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-c:a", "libmp3lame", "-b:a", "320k", a.output], input=pcm.tobytes(), check=True)
    else:
        if a.output.lower().endswith(".mp3"):
            a.output = a.output[:-4] + ".wav"
            print("ffmpeg가 없어 WAV로 저장합니다.")
        wavfile.write(a.output, SR, pcm)
    print(f"저장 완료: {a.output} ({a.seconds:g}초, 마지막 한 방 {hit:g}초)")


if __name__ == "__main__":
    main()
