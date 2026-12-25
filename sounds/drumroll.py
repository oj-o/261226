"""시상 직전에 까는 낮은 큰북 소리를 코드로만 합성합니다. 녹음 샘플은 쓰지 않습니다.

설치:  pip install numpy scipy      (MP3로 저장하려면 ffmpeg도 필요, 없으면 WAV로 저장)
실행:  python drumroll.py                  45초
       python drumroll.py -t 30            전체 길이(초), 30~60
       python drumroll.py -o 북소리.mp3 --seed 7

구성:  큰북이 1초에 2번쯤에서 6번까지 점차 빨라진다. 잔잔하게 시작 → 조금 커짐 → 살짝 잦아듦 → 고조 → 마지막 한 방 없이 울림만 남기고 멈춤
"""
import argparse
import shutil
import subprocess

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
TAIL = 2.4      # 멈춘 뒤 울림(초)
SLOW, FAST = 2.0, 6.0    # 처음과 끝에 1초 동안 치는 횟수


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


def big_drum(rng, power, ring):
    """큰북 한 타. ring은 울림 길이(초)로, 빨라질수록 짧게 줘야 소리가 뭉개지지 않는다."""
    t = np.arange(int(1.6 * SR)) / SR
    glide = t + .012 * (1 - np.exp(-t / .03))                       # 친 직후 음이 살짝 내려간다
    # 배음을 1 : 1.5 : 2 : 3 가까이 조율해 떨리는 소리를 막는다
    skin = sum(a * np.sin(2 * np.pi * 66 * r * rng.uniform(.998, 1.002) * glide) * np.exp(-t / (ring * d))
               for r, a, d in [(1, .8, 1), (1.5, .8, .85), (2, .9, .75), (3, .75, .55), (4, .5, .42), (5, .25, .3)])
    mallet = band(rng.standard_normal(len(t)), 180, 1500) * np.exp(-t / .012)
    y = (skin + (.9 + .9 * power) * mallet) * np.minimum(1, t / .0015)
    drive = 1 + .8 * power                                          # 작은 스피커에서도 들리도록 배음을 더한다
    return np.tanh(y * drive) / drive ** .6


def make(total, seed):
    rng = np.random.default_rng(seed)
    end = total - TAIL
    mix = np.zeros((int(total * SR), 2))
    # 세기 곡선(진행 비율, dB): 잔잔하게 커졌다가 조금 줄고, 끝으로 갈수록 고조된다
    curve = PchipInterpolator([0, .12, .45, .52, .66, .72, 1], [-12, -9.5, -4, -4, -8, -7.5, 0])

    t, k = 0.05, 0
    while t < end:
        x = t / end
        rate = SLOW * (FAST / SLOW) ** x                            # 일정한 비율로 점점 빨라진다
        db = float(curve(x))
        power = (db + 12) / 12
        accent = (1, .7, .85, .7)[k % 4]
        accent += (1 - accent) * .4 * power
        y = big_drum(rng, power * accent, np.interp(rate, [2, 6], [.27, .11]))
        add(mix, y, max(0, t + rng.normal(0, .003)), 10 ** (db / 20) * accent * rng.uniform(.95, 1.05),
            -.15 if k % 2 else .15)
        t += 1 / rate
        k += 1

    send = sosfilt(butter(2, 95, "highpass", fs=SR, output="sos"), mix, axis=0)
    mix = mix + hall(rng, send, 2.3, .38) - send                    # 약간의 공연장 울림. 가장 낮은 음은 빼서 뭉개지지 않게 한다
    mix = sosfilt(butter(2, 38, "highpass", fs=SR, output="sos"), mix, axis=0)
    mix = np.tanh(mix / np.percentile(np.abs(mix), 99.8) * .8)      # 튀는 타격만 살짝 누른다
    mix *= 10 ** (-4 / 20) / np.abs(mix).max()
    fade = int(.6 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return mix


def main():
    p = argparse.ArgumentParser(description="시상 전 큰북 합성")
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
