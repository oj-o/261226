"""수상 빵빠레 5종을 코드로만 합성합니다. 멜로디는 새로 만들었고 녹음 샘플은 쓰지 않습니다.

실행:  python fanfare.py            이 폴더에 fanfare-1.mp3 ~ fanfare-5.mp3 저장
필요:  numpy, scipy, ffmpeg, 같은 폴더의 drumroll.py
"""
import re
import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfilt

from drumroll import SR, add, band, hall

NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(n):
    k, acc, o = re.fullmatch(r"([A-G])([#b]?)(\d)", n).groups()
    return NAMES[k] + (acc == "#") - (acc == "b") + 12 * (int(o) + 1)


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def brass(rng, m, dur, power=1.0, swell=False):
    """금관: 세게 불수록 높은 배음이 늘어난다. 세 명이 함께 부는 느낌으로 조금씩 어긋나게 겹친다."""
    f0, rel = hz(m), .13
    n = int((dur + rel) * SR)
    t = np.arange(n) / SR
    if swell:
        env = np.interp(t, [0, dur * .8, dur, dur + rel], [.12, 1, 1, 0])
    else:
        env = np.interp(t, [0, .035, .12, max(.13, dur), max(.13, dur) + rel], [0, 1, .8, .74, 0])
    out = np.zeros((n, 2))
    for player in range(3):
        late = int(rng.uniform(0, .012) * SR)
        cents = rng.uniform(-6, 6) - 35 * np.exp(-t / .022)
        vib = 9 * np.clip((t - .3) / .4, 0, 1) * np.sin(2 * np.pi * rng.uniform(4.8, 5.6) * t + rng.uniform(0, 6))
        ph = 2 * np.pi * np.cumsum(f0 * 2 ** ((cents + vib) / 1200)) / SR
        y = np.zeros(n)
        for h in range(1, min(26, int(13000 / f0)) + 1):
            f = h * f0
            body = 1 + 1.3 * np.exp(-((f - 1150) / 650) ** 2) + .7 * np.exp(-((f - 2500) / 900) ** 2)
            y += body * h ** -.75 * env ** (1 + .13 * h) * np.exp(-f / (3200 + 2600 * power)) * np.sin(h * ph + rng.uniform(0, 6.28))
        y += .05 * env * band(rng.standard_normal(n), 900, 5000)
        a = ((player - 1) * .35 + 1) * np.pi / 4
        y = np.concatenate([np.zeros(late), y])[:n]
        out += y[:, None] * [np.cos(a), np.sin(a)]
    return out * power * .16


def cymbal(rng, dur):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros((len(t), 2))
    for ch in range(2):
        noise = rng.standard_normal(len(t))
        out[:, ch] = band(noise, 5000, 16000) * np.exp(-t / .9) + .9 * band(noise, 1800, 6000) * np.exp(-t / 1.5)
        for f in rng.uniform(350, 9000, 90):
            out[:, ch] += .035 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / rng.uniform(.6, 2.2))
    return out * np.minimum(1, t / 0.002)[:, None]


def snare(rng, hard):
    """작은북: 가죽 소리 + 울림줄 소리. 세게 칠수록 밝다."""
    t = np.arange(int(0.22 * SR)) / SR
    skin = sum(a * np.sin(2 * np.pi * f * rng.uniform(0.985, 1.015) * t) * np.exp(-t / d)
               for f, a, d in [(188, 1.0, .055), (331, .6, .035), (472, .3, .022)])
    wires = band(rng.standard_normal(len(t)), 1500, 5500 + 7000 * hard) * np.exp(-t / (.045 + .035 * hard))
    return (0.55 * skin + (0.7 + 0.9 * hard) * wires) * np.minimum(1, t / 0.0006)


def bell(rng, m, dur=2.2):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * hz(m) * r * t) * np.exp(-t / d)
            for r, a, d in [(1, 1, .75), (2.0, .45, .5), (2.76, .3, .28), (5.4, .16, .12)])
    return y * np.minimum(1, t / .001) * .5


def pluck(rng, m, dur=1.4):
    t = np.arange(int(dur * SR)) / SR
    y = sum(h ** -1.4 * np.sin(2 * np.pi * hz(m) * h * t) * np.exp(-t * (2.2 + 1.3 * h)) for h in range(1, 9))
    return y * np.minimum(1, t / .002) * .5


def kettle(rng, m, dur=1.8):
    """팀파니: 일반 북과 달리 배음이 1 : 1.5 : 2 : 3에 가까워 화음에 섞인다."""
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * rng.uniform(.9, 1.1) * np.sin(2 * np.pi * hz(m) * r * t) * np.exp(-t / d)
            for r, a, d in [(1, 1, .55), (1.5, .8, .45), (2, .55, .32), (3, .3, .18)])
    return (y + .3 * band(rng.standard_normal(len(t)), 300, 2500) * np.exp(-t / .012)) * np.minimum(1, t / .0015)


def chip(m, dur, duty=.25):
    """게임기풍 사각파. 거친 겹침 잡음이 없도록 배음을 더해서 만든다."""
    t = np.arange(int(dur * SR)) / SR
    y = sum(2 / (np.pi * h) * np.sin(np.pi * h * duty) * np.cos(2 * np.pi * hz(m) * h * t)
            for h in range(1, int(15000 / hz(m)) + 1))
    return y * np.interp(t, [0, .003, .06, dur - .012, dur], [0, 1, .7, .55, 0])


class Song:
    def __init__(self, bpm, seconds, seed):
        self.b, self.rng = 60 / bpm, np.random.default_rng(seed)
        self.mix = np.zeros((int(seconds * SR), 2))

    def put(self, y, beat, gain=1.0, pan=0.0):
        add(self.mix, y, .05 + beat * self.b, gain, pan)

    def horns(self, beat, dur, notes, power=1.0, gap=.92, swell=False):
        for n in notes.split():
            self.put(brass(self.rng, midi(n), dur * self.b * gap, power, swell), beat)

    def timp(self, beat, note, gain=.8):
        self.put(kettle(self.rng, midi(note)), beat, gain)

    def roll(self, beat, dur, note, a=.15, b=.7, rate=13):
        n = int(dur * self.b * rate)
        for i in range(n):
            self.timp(beat + dur * i / n, note, (a + (b - a) * i / n) * self.rng.uniform(.85, 1.1))

    def snares(self, beats, gain=.7):
        for x in beats:
            self.put(snare(self.rng, .7), x, gain * self.rng.uniform(.9, 1.05), .1)

    def crash(self, beat, gain=.6, dur=4.0):
        self.put(cymbal(self.rng, dur), beat, gain)

    def rise(self, beat, dur, gain=.4):
        n = int(dur * self.b * SR)
        y = np.stack([band(self.rng.standard_normal(n), 3000, 13000) for _ in range(2)], 1) * .8
        self.put(y * (np.linspace(0, 1, n) ** 2.5)[:, None], beat, gain)

    def done(self, wet=.22):
        x = hall(self.rng, self.mix, 2.0, wet)
        x = sosfilt(butter(2, 35, "highpass", fs=SR, output="sos"), x, axis=0)
        x = np.tanh(x / np.percentile(np.abs(x), 99.5) * .75)
        x *= 10 ** (-3 / 20) / np.abs(x).max()
        n = int(1.2 * SR)
        x[-n:] *= np.linspace(1, 0, n)[:, None] ** 2
        return x


def classic():
    """1. 정통 트럼펫: 셋잇단 신호 뒤에 화음으로 마무리"""
    s, t = Song(116, 8.6, 11), 1 / 3
    for i in range(3):
        s.horns(i * t, t, "G4 E4 C4", .8, .7)
    s.horns(1, 1, "C5 G4 E4 C3", 1)
    s.horns(2, .5, "E5 C5 G4 C3", .9, .8); s.horns(2.5, .5, "D5 B4 G4 G3", .85, .8)
    s.horns(3, 1.5, "G5 E5 C5 C3", 1.05); s.horns(4.5, .5, "E5 C5 G4 C3", .85, .8)
    s.horns(5, 1, "A5 F5 C5 F3", 1); s.horns(6, .5, "F5 D5 A4 D3", .9, .8); s.horns(6.5, .5, "E5 C5 A4 A3", .9, .8)
    s.horns(7, 1, "D5 B4 G4 G3 G2", 1)
    for i in range(3):
        s.horns(8 + i * t, t, "G5 D5 B4 G3", .95, .7)
    s.horns(9, 5, "C6 G5 E5 C5 C4 G3 C3", 1.15, 1)
    for b, n in [(1, "C2"), (3, "C2"), (5, "F2"), (7, "G2")]:
        s.timp(b, n)
    s.snares([0, t, 2 * t, 1, 3, 5, 7, 8, 8 + t, 8 + 2 * t])
    s.roll(7.5, 1.5, "G2", .1, .6); s.timp(9, "C2", 1.4); s.crash(9, .8)
    return s.done()


def short():
    """2. 짧은 팡파르: 이름을 부른 직후 바로 쓰기 좋은 빰 빠밤"""
    s = Song(126, 4.6, 22)
    s.horns(0, .5, "C5 G4 E4 C3", 1, .75); s.horns(.5, .25, "C5 G4 E4", .8, .7); s.horns(.75, .25, "D5 A4 F4", .85, .7)
    s.horns(1, .75, "F5 C5 A4 F3", 1, .85); s.horns(1.75, .25, "G5 D5 B4 G3", 1, .8)
    s.horns(2.25, 4, "C6 G5 E5 C5 G3 C3", 1.2, 1)
    s.snares([0, .5, .75, 1, 1.75]); s.timp(0, "C2", .9); s.timp(1, "F2", .9); s.timp(1.75, "G2", .9)
    s.timp(2.25, "C2", 1.5); s.crash(2.25, .9)
    return s.done()


def grand():
    """3. 웅장한 시상식: 느린 금관 화음과 팀파니"""
    s = Song(80, 12.8, 33)
    s.roll(0, 1, "C2", .08, .5)
    s.horns(1, 1.5, "C5 G4 E4 C3 C2", 1); s.horns(2.5, .5, "G4 E4 C4 C3", .8, .85)
    s.horns(3, 1.5, "D5 A4 F4 D3 D2", 1); s.horns(4.5, .5, "F5 A4 D4 D3", .85, .85)
    s.horns(5, 1, "E5 C5 A4 A3 A2", 1); s.horns(6, 1, "A5 F5 C5 F3 F2", 1.05)
    s.horns(7, 1.5, "G5 C5 D5 G3 G2", 1.05); s.horns(8.5, .5, "G5 D5 B4 G3 G2", 1.05, .85)
    s.horns(9, 6, "E6 C6 G5 E5 C5 G4 G3 C3 C2", 1.15, 1)
    for b, n in [(1, "C2"), (3, "D2"), (5, "A2"), (6, "F2"), (7, "G2")]:
        s.timp(b, n, 1)
    s.crash(1, .4); s.roll(7.25, 1.75, "G2", .15, .8); s.rise(7, 2, .3)
    s.timp(9, "C2", 1.6); s.crash(9, 1, 5); s.timp(10, "G2", .8); s.timp(11, "C2", 1.1)
    for i, n in enumerate("C6 G6 E6 C7".split()):
        s.put(bell(s.rng, midi(n), 3), 9 + i * .5, .5, .3 - .2 * i)
    return s.done(.3)


def game():
    """4. 게임 클리어풍: 통통 튀는 전자음"""
    s = Song(144, 4.6, 44)
    runs = ["F5 A5 C6 A5", "G5 B5 D6 B5", "A5 C6 E6 C6", "B5 D6 G6 D6"]
    for k, (run, low) in enumerate(zip(runs, ["F3", "G3", "A3", "G3"])):
        for i, n in enumerate(run.split()):
            s.put(chip(midi(n), .23 * s.b), k + i / 4, .5, .25)
            s.put(chip(midi(n) - 12, .23 * s.b, .5), k + i / 4 + .125, .16, -.4)
        for i in (0, .5):
            s.put(chip(midi(low), .42 * s.b, .5), k + i, .55)
    for b, d, notes in [(4, .22, "E6 C6 G5"), (4.25, .22, "E6 C6 G5"), (4.75, 3.2, "G6 E6 C6 G5")]:
        for i, n in enumerate(notes.split()):
            s.put(chip(midi(n), d * s.b, (.25, .5, .25, .5)[i]), b, .36, (.3, -.3, .1, -.1)[i])
        s.put(chip(midi("C3"), d * s.b, .5), b, .6)
    for i in range(12):
        s.put(chip(midi("C6 E6 G6 C7".split()[i % 4]), .1 * s.b), 4.75 + i * .125, .2 * (1 - i / 14), (-1) ** i * .5)
    s.snares([.5, 1.5, 2.5, 3.5, 4, 4.25, 4.75], .5)
    for b in (0, 1, 2, 3, 4.75):
        s.timp(b, "C2", .6)
    return s.done(.1)


def sparkle():
    """5. 반짝이는 축하: 하프와 종소리, 부드럽게 커지는 금관"""
    s = Song(100, 8.6, 55)
    scale = [60 + 12 * o + k for o in range(3) for k in (0, 2, 4, 7, 9)] + [96]
    for i, m in enumerate(scale):
        s.put(pluck(s.rng, m), i * .1, .55, -.6 + i * .08)
    s.rise(0, 2, .22)
    for b, notes, low in [(2, "A4 F4 C4 F3", "F2"), (4, "B4 G4 D4 G3", "G2")]:
        s.horns(b, 2, notes, .7, 1, True); s.timp(b, low, .6)
    for b, n in [(2, "C6"), (2.5, "F6"), (3, "A6"), (3.5, "G6"), (4, "D6"), (4.5, "G6"), (5, "B6"), (5.5, "D7")]:
        s.put(bell(s.rng, midi(n)), b, .62, .25)
    s.rise(4, 2, .4); s.roll(5, 1, "G2", .1, .5)
    s.horns(6, 5, "G5 E5 C5 G4 C4 C3", 1.05, 1); s.timp(6, "C2", 1.3); s.crash(6, .75)
    for i, m in enumerate([84, 88, 91, 96, 91, 96, 100, 103]):
        s.put(bell(s.rng, m, 3), 6 + i * .25, .55, (-1) ** i * .4)
    return s.done(.3)


if __name__ == "__main__":
    for i, f in enumerate([classic, short, grand, game, sparkle], 1):
        pcm = (f() * 32767).astype("<i2").tobytes()
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-",
                            "-c:a", "libmp3lame", "-b:a", "320k", f"fanfare-{i}.mp3"], input=pcm)
        if r.returncode:
            sys.exit("MP3로 저장하지 못했습니다.")
        print(f"fanfare-{i}.mp3  {f.__doc__}")
