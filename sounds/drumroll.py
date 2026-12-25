"""시상 직전에 까는 잔잔한 작은북 소리를 코드로만 합성합니다. 녹음 샘플은 쓰지 않습니다.

설치:  pip install numpy scipy      (MP3로 저장하려면 ffmpeg도 필요, 없으면 WAV로 저장)
실행:  python drumroll.py                  45초
       python drumroll.py -t 30            전체 길이(초), 30~60
       python drumroll.py -o 북소리.mp3 --seed 7

구성:  작은북을 1초에 7~8번 고르게 친다. 잔잔하게 시작 → 조금 커짐 → 살짝 잦아듦 → 끝으로 갈수록 고조 → 마지막 한 방 없이 멈춤
"""
import argparse
import shutil
import subprocess

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
TAIL = 1.6      # 멈춘 뒤 잔향(초)
SLOW, FAST = 106, 118    # 처음과 끝의 빠르기(BPM, 한 박에 네 번 친다). 줄이면 느려진다


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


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


def snare(rng, hard):
    """작은북 한 타: 살살 치면 어둡고 짧게, 세게 치면 울림줄이 밝고 길게 떨린다."""
    t = np.arange(int(0.3 * SR)) / SR
    skin = sum(a * np.sin(2 * np.pi * f * rng.uniform(.99, 1.01) * t) * np.exp(-t / d)
               for f, a, d in [(196, 1.0, .05), (322, .5, .034), (455, .25, .022)])
    noise = rng.standard_normal(len(t))
    wires = band(noise, 1400, 4200 + 5000 * hard) * np.exp(-t / (.038 + .035 * hard)) * (1 - np.exp(-t / .0015))
    stick = band(noise, 900, 3500) * np.exp(-t / .003)
    return (.5 * skin + (.55 + .5 * hard) * wires + .35 * stick) * np.minimum(1, t / .0008)


def make(total, seed):
    rng = np.random.default_rng(seed)
    end = total - TAIL
    mix = np.zeros((int(total * SR), 2))
    # 세기 곡선(진행 비율, dB): 잔잔하게 커졌다가 조금 줄고, 끝으로 갈수록 고조된다
    curve = PchipInterpolator([0, .12, .45, .52, .66, .72, 1], [-13, -10, -4, -4, -8.5, -8, 0])
    accents = ([1, .42, .56, .46, .74, .42, .56, .5], [1, .42, .56, .46, .74, .5, .66, .56])   # 두 박의 16분음표

    t, k = 0.05, 0
    while t < end:
        x = t / end
        db = float(curve(x))
        power = (db + 13) / 13
        a = accents[(k // 8) % 4 == 3][k % 8]
        a += (1 - a) * .25 * power                                  # 고조될수록 고르게 촘촘해진다
        hand = k % 2
        add(mix, snare(rng, power * a), max(0, t + rng.normal(0, .003)),
            10 ** (db / 20) * a * rng.uniform(.9, 1.08), -.12 if hand else .12)
        t += 60 / (SLOW + (FAST - SLOW) * x) / 4
        k += 1

    mix = hall(rng, mix, 1.4, .2)
    mix = sosfilt(butter(2, 90, "highpass", fs=SR, output="sos"), mix, axis=0)
    mix = np.tanh(mix / np.percentile(np.abs(mix), 99.8) * .8)      # 튀는 타격만 살짝 누른다
    mix *= 10 ** (-5 / 20) / np.abs(mix).max()
    fade = int(.4 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return mix


def main():
    p = argparse.ArgumentParser(description="시상 전 작은북 합성")
    p.add_argument("-t", "--seconds", type=float, default=45, help="전체 길이(초), 30~60")
    p.add_argument("-o", "--output", default="drumroll.mp3")
    p.add_argument("--seed", type=int, default=1, help="숫자를 바꾸면 북소리의 결이 달라집니다")
    a = p.parse_args()
    if not 30 <= a.seconds <= 60:
        raise SystemExit("길이는 30~60초로 지정하세요.")
    x = make(a.seconds, a.seed)
    pcm = (x * 32767).astype("<i2")
    if a.output.lower().endswith(".mp3") and shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-c:a", "libmp3lame", "-b:a", "320k", a.output], input=pcm.tobytes(), check=True)
    else:
        if a.output.lower().endswith(".mp3"):
            a.output = a.output[:-4] + ".wav"
            print("ffmpeg가 없어 WAV로 저장합니다.")
        wavfile.write(a.output, SR, pcm)
    print(f"저장 완료: {a.output} ({a.seconds:g}초)")


if __name__ == "__main__":
    main()
