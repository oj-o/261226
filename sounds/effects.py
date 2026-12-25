"""행사에서 자주 쓰는 일반 효과음 6종을 코드로만 합성합니다. 녹음 샘플은 쓰지 않습니다.

실행:  python effects.py      이 폴더에 fx-*.mp3 저장
필요:  numpy, scipy, ffmpeg, 같은 폴더의 drumroll.py와 fanfare.py
"""
import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfilt

from drumroll import SR, add, band, hall
from fanfare import cymbal, hz, midi


def silence(sec):
    return np.zeros((int(sec * SR), 2))


def applause(rng):
    """박수: 여러 사람이 제각각의 빠르기로 친다"""
    total, mix = 7.5, silence(7.5)
    bank = []
    for _ in range(60):
        t = np.arange(int(.06 * SR)) / SR
        f = rng.uniform(800, 2300)
        y = band(rng.standard_normal(len(t)), f * .6, f * 1.7) * np.exp(-t / rng.uniform(.005, .012)) * np.minimum(1, t / .0004)
        bank.append(y / np.abs(y).max())
    for _ in range(70):
        start, stop = rng.uniform(0, .9), total - rng.uniform(.6, 3.0)
        rate, gain, pan, mine = rng.uniform(3.2, 5.2), rng.uniform(.25, 1), rng.uniform(-.9, .9), rng.integers(0, 60, 4)
        t = start
        while t < stop:
            add(mix, bank[rng.choice(mine)], t, gain * rng.uniform(.7, 1.1) * min(1, (stop - t) / .8 + .2), pan)
            t += rng.normal(1 / rate, .012)
    return hall(rng, mix, 1.3, .35)


def chime(m, sec=1.8):
    t = np.arange(int(sec * SR)) / SR
    return sum(a * np.sin(2 * np.pi * hz(m) * r * t) * np.exp(-t / d)
               for r, a, d in [(1, 1, .5), (2, .25, .3), (3.98, .3, .12), (9.2, .08, .03)]) * np.minimum(1, t / .0015)


def correct(rng):
    """정답: 딩동댕"""
    mix = silence(2.6)
    for i, (n, sec) in enumerate([("C5", 1.2), ("E5", 1.2), ("G5", 2.0)]):
        add(mix, chime(midi(n), sec), .02 + i * .26, .8)
    add(mix, chime(midi("C6"), 2.0), .02 + 2 * .26, .25)
    return hall(rng, mix, 1.2, .2)


def wrong(rng):
    """오답: 땡"""
    mix, t = silence(2.2), np.arange(int(2.0 * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * 415 * r * t + p) * np.exp(-t / d)
            for r, a, d, p in [(1, 1, .55, 0), (1.008, .7, .5, 1), (1.51, .5, .3, 2), (2.33, .55, .22, .5), (3.62, .4, .12, 1), (5.4, .3, .05, 0)])
    add(mix, y * np.minimum(1, t / .001), .02, .8)
    return hall(rng, mix, 1.0, .15)


def bell(rng):
    """종소리: 시작과 주목을 알리는 큰 종"""
    mix, t = silence(5.0), np.arange(int(4.9 * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * 330 * r * t) * np.exp(-t / d)
            for r, a, d in [(.5, .5, 2.2), (1, 1, 1.6), (1.19, .5, 1.1), (1.5, .4, .9), (2, .6, .8), (2.52, .25, .45), (3.01, .25, .35), (4.1, .15, .2)])
    add(mix, y * np.minimum(1, t / .001), .02, .6)
    return hall(rng, mix, 2.2, .25)


def crash(rng):
    """심벌"""
    mix = silence(4.0)
    add(mix, cymbal(rng, 3.9), .02, 1)
    return mix


def whoosh(rng):
    """휙: 화면이나 순서를 넘길 때"""
    n = int(.9 * SR)
    t = np.arange(n) / n
    out = silence(1.3)
    noise = rng.standard_normal(n)
    y = np.zeros(n)
    centers = np.geomspace(250, 6500, 14)                            # 대역을 차례로 지나가게 해 쓸고 가는 소리를 만든다
    path = np.log(250) + (np.log(6500) - np.log(250)) * np.sin(np.pi * t ** 1.2) ** 1.5
    for c in centers:
        y += band(noise, c * .75, c * 1.33) * np.exp(-((path - np.log(c)) / .33) ** 2)
    y *= np.sin(np.pi * t) ** 1.6
    pan = (2 * t) * np.pi / 4
    out[int(.02 * SR):int(.02 * SR) + n] = y[:, None] * np.stack([np.cos(pan), np.sin(pan)], 1)
    return hall(rng, out, .8, .15)


if __name__ == "__main__":
    for i, f in enumerate([applause, correct, wrong, bell, crash, whoosh]):
        x = f(np.random.default_rng(100 + i))
        x = sosfilt(butter(2, 60, "highpass", fs=SR, output="sos"), x, axis=0)
        x = np.tanh(x / np.percentile(np.abs(x), 99.9) * .8)
        x *= 10 ** (-4 / 20) / np.abs(x).max()
        n = int(.35 * SR)
        x[-n:] *= np.linspace(1, 0, n)[:, None]
        name = f"fx-{f.__name__}.mp3"
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "libmp3lame", "-b:a", "320k", name],
                          input=(x * 32767).astype("<i2").tobytes()).returncode:
            sys.exit("MP3로 저장하지 못했습니다.")
        print(name, f.__doc__)
