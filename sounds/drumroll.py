"""발표용 북소리를 코드로만 합성합니다. 녹음 샘플은 쓰지 않습니다.

설치:  pip install numpy scipy      (MP3로 저장하려면 ffmpeg도 필요, 없으면 WAV로 저장)
실행:  python drumroll.py                  45초
       python drumroll.py -t 30            전체 길이(초), 30~60
       python drumroll.py -o 북소리.mp3 --seed 7

구성:  큰북이 1~2초 간격으로 천천히 울린다. 점점 크게 → 잠시 잦아듦 → 끝에서 가장 크게 → 한 박 쉼 → 마지막 한 방 → 여운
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
BEAT = 1.0      # 한 박(초). 늘리면 더 느려진다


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


def big_hit(rng, power):
    """큰북 여러 대를 거의 동시에 친다. 세게 칠수록 북채 소리와 높은 울림이 는다."""
    out = np.zeros((int(3.2 * SR), 2))
    # 1 : 1.5 : 2 : 3으로 조율해 북끼리 부딪쳐 떨리는 소리를 막는다
    for freq, gain, decay, players in ((52, 1.0, .9, 2), (78, .8, .7, 2), (104, .7, .5, 2), (156, .5, .32, 2)):
        for _ in range(players):
            y = drum(rng, freq * rng.uniform(.998, 1.002), 3.0, decay, .6, .15 + .55 * power)
            add(out, y, rng.uniform(0, .012), gain / players, rng.uniform(-.5, .5))
    # 배음을 더해 작은 스피커에서도 낮은 북이 들리게 한다
    return np.tanh(out * (1.0 + .9 * power)) / (1.0 + .5 * power)


def make(total, seed):
    rng = np.random.default_rng(seed)
    hit = total - TAIL
    mix = np.zeros((int(total * SR), 2))
    # 세기 곡선(전체 진행 비율, dB): 커졌다가 줄고, 끝에서 가장 커진다
    curve = PchipInterpolator([0, .15, .45, .52, .66, .72, 1], [-14, -12, -5, -5, -12, -11, 0])

    # 1초 박을 마지막 한 방에서 거꾸로 센다. 네 박이 한 마디이고, 한 방 직전 한 박은 쉰다
    for k in range(int(hit / BEAT), 1, -1):
        t = hit - k * BEAT
        db = float(curve(t / hit))
        beat = -k % 4
        power = (db + 14) / 14
        accent = {0: 1.0, 1: .55, 2: .8, 3: .55}[beat]
        accent += (1 - accent) * .6 * max(0, t / hit - .8) / .2     # 끝에서는 모든 박을 힘껏
        if beat in (1, 3) and db < -7:                              # 조용한 곳은 두 박에 한 번만
            continue
        gain = 10 ** (db / 20)
        add(mix, big_hit(rng, power * accent), t + rng.uniform(0, .008), gain * accent)
        if beat == 3 and db > -4 and k > 2:                         # 큰 곳에서만 다음 마디로 넘어가는 반 박
            add(mix, big_hit(rng, power * .4), t + BEAT / 2, gain * .45)

    # 마지막 한 방
    add(mix, big_hit(rng, 1), hit, 1.5)
    add(mix, drum(rng, 52, 4.0, 1.4, .6, .6), hit, .6)
    add(mix, cymbal(rng, TAIL), hit, .5)

    mix = hall(rng, mix, 3.4, .34)
    mix = sosfilt(butter(2, 30, "highpass", fs=SR, output="sos"), mix, axis=0)
    mix = np.tanh(mix / np.percentile(np.abs(mix), 99.5) * 1.1)      # 부드러운 압축
    mix *= 10 ** (-3 / 20) / np.abs(mix).max()
    fade = int(1.5 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    return mix, hit


def main():
    p = argparse.ArgumentParser(description="발표용 북소리 합성")
    p.add_argument("-t", "--seconds", type=float, default=45, help="전체 길이(초), 30~60")
    p.add_argument("-o", "--output", default="drumroll.mp3")
    p.add_argument("--seed", type=int, default=1, help="숫자를 바꾸면 북소리의 결이 달라집니다")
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
