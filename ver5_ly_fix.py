"""Slow-blink ASCII animation.

Put this next to eye3.jpg, then:
    py ver4_export.py                         play in the terminal (Ctrl+C to stop)
    py ver4_export.py --width 220 --height 61 play at another resolution
    py ver4_export.py --noise 0.25            override noise intensity from CLI
    py ver4_export.py --save                  write each frame to frames/*.txt
    py ver4_export.py --gif                   write blink.gif (preview)
    py ver4_export.py --dur                   write blink.dur (for ly animation)
    py ver4_export.py --dur --fg 13           set foreground color index in .dur
Needs: pip install pillow numpy
"""
import argparse
import gzip
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

# ==================================================
# CONFIGURATION
# ==================================================
# WIDTH, HEIGHT = 162, 45        # ASCII resolution

WIDTH, HEIGHT = 192, 54

BRIGHTNESS = 1.1
CONTRAST = 1.5
SHARPNESS = 2.8
AUTOCONTRAST_CUTOFF = 1        # None = off
INVERT = False

# Noise intensity & contour masking controls
NOISE_AMOUNT = 0.05            # 0.0 = none; ~0.1-0.25 subtle, 0.4+ heavy
NOISE_SCALE = 1.0              # 1.0 = fine per-cell grain; >1.0 = coarser blocks
NOISE_SEED = None              # None = random each frame; int = reproducible
NOISE_CONTOUR_ONLY = True      # True = apply noise only along original contours
NOISE_CONTOUR_THRESHOLD = 180  # pixels darker than this (0..255) count as contour
NOISE_CONTOUR_DILATE = 0       # odd pixel radius to expand mask around strokes (0/1 = none)

GRADIENT = "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "

INPUT_FILE = "eye3.jpg"

# Timing (seconds)
FPS = 20
OPEN_HOLD = 4
CLOSING = 1
CLOSED_HOLD = 0.4
OPENING = 2.0

# ==================================================
# EYE SHAPE  (x, y points in pixels of the source image)
# Only change these if you change the drawing.
# ==================================================
# bottom edge of the upper lid / eyeliner, eye open
UPPER = [(25, 213), (50, 195), (75, 176), (100, 162), (125, 153), (150, 145),
         (170, 136), (200, 129), (250, 128), (300, 129), (350, 136), (400, 148),
         (430, 154), (455, 157), (480, 146), (520, 125), (560, 105), (610, 80)]
# the same edge, eye closed
CLOSED = [(25, 213), (50, 205), (75, 204), (100, 205), (150, 213), (200, 218),
          (250, 220), (300, 219), (350, 212), (400, 196), (430, 185), (455, 176),
          (480, 163), (520, 140), (560, 117), (610, 86)]

BAND = 9           # half-thickness of the eyeliner: this part never flips
BAND_CENTER = -9   # eyeliner centre, relative to the UPPER edge
LASH_FLIP = -1.0   # upper lashes when closed: -1 = full mirror, 0 = flat


def curve(points, width):
    xs, ys = zip(*points)
    y = np.interp(np.arange(width), xs, ys)
    k = np.ones(21) / 21                      # round off the corners
    return np.convolve(np.pad(y, 10, mode="edge"), k, mode="valid")


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


class Eye:
    """Splits the drawing into a static face and a movable upper lid."""

    def __init__(self, path):
        self.img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        h, w = self.img.shape
        self.yy = np.arange(h, dtype=np.float32)[:, None]
        self.upper = curve(UPPER, w)
        self.closed = curve(CLOSED, w)

        # Contour mask from dark strokes + edges in the original drawing
        orig_pil = Image.fromarray(np.clip(self.img, 0, 255).astype(np.uint8), mode="L")
        dark_mask = self.img < NOISE_CONTOUR_THRESHOLD
        edge_arr = np.asarray(orig_pil.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
        edge_mask = edge_arr > 25
        contour_u8 = ((dark_mask | edge_mask) * 255).astype(np.uint8)
        contour_pil = Image.fromarray(contour_u8, mode="L")
        if NOISE_CONTOUR_DILATE > 1:
            size = NOISE_CONTOUR_DILATE if NOISE_CONTOUR_DILATE % 2 == 1 else NOISE_CONTOUR_DILATE + 1
            contour_pil = contour_pil.filter(ImageFilter.MaxFilter(size))
        contour_pil = contour_pil.filter(ImageFilter.GaussianBlur(1.5))
        self.contour_mask = np.asarray(contour_pil, dtype=np.float32) / 255.0

        # upper lashes + liner = dark pixels above the upper edge
        rel = self.yy - self.upper
        dark = smooth(215 - self.img, 0, 95)
        self.alpha = dark * (1 - smooth(rel, 0, 5))
        self.ink = np.minimum(self.img, 140)

        # paper grain, borrowed from the empty area under the eye
        patch = Image.fromarray(self.img[int(h * 0.8):].astype(np.uint8))
        blur = np.asarray(patch.filter(ImageFilter.GaussianBlur(6)), np.float32)
        grain = np.asarray(patch, np.float32) - blur
        self.grain = np.tile(grain, (h // grain.shape[0] + 1, 1))[:h]

        # the face with the lashes erased (filled from surrounding skin)
        hole = np.asarray(Image.fromarray(((self.alpha > 0.05) * 255).astype(np.uint8))
                          .filter(ImageFilter.MaxFilter(7))) > 0
        known = ~(hole | ((rel > -3) & (self.yy < self.closed + 8)))
        num = self._blur(self.img * known)
        den = self._blur(known * 255.0)
        skin = np.where(den > 2, num / np.maximum(den, 1e-6) * 255, 230)
        self.skin = np.clip(skin + self.grain, 0, 255)
        self.face = np.where(hole & (rel < 0), self.skin, self.img)

    @staticmethod
    def _blur(a, sigma=14):
        x = np.arange(-3 * sigma, 3 * sigma + 1)
        k = np.exp(-x * x / (2 * sigma ** 2))
        k /= k.sum()
        for axis in (0, 1):
            a = np.apply_along_axis(
                lambda v: np.convolve(np.pad(v, 3 * sigma, mode="edge"), k, "valid"), axis, a)
        return a

    def frame(self, t):
        """t = 0 (open) ... 1 (closed). Returns a grayscale PIL image."""
        if t <= 0:
            return Image.fromarray(self.img.astype(np.uint8))

        h, w = self.img.shape
        edge = self.upper + t * (self.closed - self.upper)

        # 1. lid skin slides down over the eyeball
        shade = 0.97 - 0.12 * smooth(self.yy - edge, -45, 0)   # darker near the rim
        lid = np.clip(np.minimum(self.skin, 232) * shade + 6, 0, 255)
        cover = smooth(self.yy - (self.upper - 8), 0, 6) * (1 - smooth(self.yy - edge, -1, 2))
        x = np.arange(w)
        cover = cover * smooth(x, 30, 70) * (1 - smooth(x, 440, 475))
        out = self.face * (1 - cover) + lid * cover

        # 2. move the liner and lashes; the lashes swing from up to down
        s = 1 + t * (LASH_FLIP - 1)
        src = np.arange(-170, 8, 0.5)                 # offsets from the edge
        d = src - BAND_CENTER
        moved = BAND_CENTER + np.where(np.abs(d) <= BAND, d,
                                       np.sign(d) * (BAND + (np.abs(d) - BAND) * s))
        alpha = np.zeros((h, w), np.float32)
        ink = np.full((h, w), 255, np.float32)
        for col in range(w):
            sy = self.upper[col] + src
            a = np.interp(sy, self.yy[:, 0], self.alpha[:, col], left=0, right=0)
            v = np.interp(sy, self.yy[:, 0], self.ink[:, col])
            ty = np.round(edge[col] + moved).astype(int)
            ok = (ty >= 0) & (ty < h - 1) & (a > 0.02)
            for off in (0, 1):                        # 2px splat, no gaps
                np.maximum.at(alpha[:, col], ty[ok] + off, a[ok])
                np.minimum.at(ink[:, col], ty[ok] + off, v[ok])
        out = out * (1 - alpha) + np.minimum(ink, out) * alpha
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class Ascii:
    """Same processing as main.py, but the levels are measured once on the
    open eye and reused, so the background does not flicker."""

    def __init__(self, first, width, height, noise_amount=NOISE_AMOUNT,
                 noise_scale=NOISE_SCALE, noise_seed=NOISE_SEED,
                 contour_mask=None, contour_only=NOISE_CONTOUR_ONLY):
        self.size = (width, height)
        self.noise_amount = max(0.0, float(noise_amount))
        self.noise_scale = max(1.0, float(noise_scale))
        self.rng = np.random.default_rng(noise_seed)
        self.contour_only = bool(contour_only)

        if contour_mask is not None and self.contour_only:
            mask_pil = Image.fromarray(
                np.clip(contour_mask * 255.0, 0, 255).astype(np.uint8), mode="L"
            ).resize(self.size, Image.Resampling.BILINEAR)
            self.grid_mask = np.asarray(mask_pil, dtype=np.float32) / 255.0
        else:
            self.grid_mask = None

        small = first.resize(self.size, Image.Resampling.LANCZOS)
        self.lo, self.hi = 0, 255
        if AUTOCONTRAST_CUTOFF is not None:
            self.lo, self.hi = np.percentile(
                np.asarray(small), [AUTOCONTRAST_CUTOFF, 100 - AUTOCONTRAST_CUTOFF])
        bright = ImageEnhance.Brightness(self._levels(small)).enhance(BRIGHTNESS)
        self.mean = int(ImageStat.Stat(bright).mean[0] + 0.5)

    def _levels(self, im):
        lo, scale = self.lo, 255 / max(self.hi - self.lo, 1)
        return im.point(lambda p: max(0, min(255, int((p - lo) * scale))))

    def _make_noise(self, rows, cols):
        if self.noise_amount <= 0.0:
            return np.zeros((rows, cols), dtype=np.float32)

        gh = max(1, int(np.ceil(rows / self.noise_scale)))
        gw = max(1, int(np.ceil(cols / self.noise_scale)))
        grid = self.rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)

        if self.noise_scale > 1.0:
            noise_im = Image.fromarray(
                np.clip(grid * 64.0 + 128.0, 0, 255).astype(np.uint8), mode="L"
            ).resize((cols, rows), Image.Resampling.BILINEAR)
            grid = (np.asarray(noise_im, dtype=np.float32) - 128.0) / 64.0

        noise = grid * (self.noise_amount * 255.0)
        if self.grid_mask is not None:
            noise = noise * self.grid_mask
        return noise

    def __call__(self, im):
        im = self._levels(im.resize(self.size, Image.Resampling.LANCZOS))
        im = ImageEnhance.Brightness(im).enhance(BRIGHTNESS)
        im = Image.blend(Image.new("L", im.size, self.mean), im, CONTRAST)
        im = ImageEnhance.Sharpness(im).enhance(SHARPNESS)
        a = np.asarray(im, dtype=np.float32)
        if self.noise_amount > 0.0:
            a = np.clip(a + self._make_noise(*a.shape), 0, 255)
        a_int = a.astype(int)
        if INVERT:
            a_int = 255 - a_int
        idx = a_int * (len(GRADIENT) - 1) // 255
        return "\n".join("".join(GRADIENT[i] for i in row) for row in idx)


def timeline():
    """Value of t for every frame of one blink cycle."""
    ease = lambda n: [(1 - np.cos(np.pi * (i + 1) / n)) / 2 for i in range(n)]
    n = lambda sec: max(1, round(sec * FPS))
    return ([0.0] * n(OPEN_HOLD) + ease(n(CLOSING)) + [1.0] * n(CLOSED_HOLD)
            + [1 - v for v in ease(n(OPENING))])


def save_gif(frames, path):
    font = ImageFont.load_default()
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc"):
        try:
            font = ImageFont.truetype(name, 13)
            break
        except OSError:
            pass
    cw, ch = font.getlength("M"), 16
    cols, rows = max(map(len, frames[0].split("\n"))), frames[0].count("\n") + 1
    pics = {}
    for f in set(frames):
        pic = Image.new("L", (int(cols * cw) + 16, rows * ch + 16), 255)
        d = ImageDraw.Draw(pic)
        for y, line in enumerate(f.split("\n")):
            d.text((8, 8 + y * ch), line, font=font, fill=0)
        pics[f] = pic
    seq = [pics[f] for f in frames]
    seq[0].save(path, save_all=True, append_images=seq[1:],
                duration=round(1000 / FPS), loop=0)


def save_dur(frames, path, fps, version=7, color_format="16", fg_idx=5, bg_idx=0):
    if not frames:
        raise ValueError("No frames to write to .dur")

    split_frames = [f.split("\n") for f in frames]
    lines = max(len(r) for r in split_frames)
    columns = max((len(line) for r in split_frames for line in r), default=1)
    dur_frames = []

    for idx, rows in enumerate(split_frames, start=1):
        contents = [
            (rows[r] if r < len(rows) else "").ljust(columns, " ")[:columns]
            for r in range(lines)
        ]

        # v7 indexes colorMap[col][row]; v8 indexes colorMap[row][col]
        if version == 7:
            color_map = [[[fg_idx, bg_idx] for _ in range(lines)] for _ in range(columns)]
        else:
            color_map = [[[fg_idx, bg_idx] for _ in range(columns)] for _ in range(lines)]

        dur_frames.append({
            "frameNumber": idx,
            "delay": 0,
            "contents": contents,
            "colorMap": color_map,
        })

    movie = {
        "formatVersion": version,
        "colorFormat": str(color_format),
        "preferredFont": "fixed",
        "encoding": "utf-8",
        "name": "blink",
        "artist": "",
        "framerate": float(fps),
    }

    if version == 7:
        movie["sizeX"] = columns
        movie["sizeY"] = lines
    else:
        movie["columns"] = columns
        movie["lines"] = lines

    movie["extra"] = None
    movie["frames"] = dur_frames

    raw = json.dumps({"DurMovie": movie}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(path, "wb") as gz:
        gz.write(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--noise", type=float, default=NOISE_AMOUNT)
    p.add_argument("--dur-version", type=int, choices=[7, 8], default=7)
    p.add_argument("--color-format", type=str, default="16")
    p.add_argument("--fg", type=int, default=5)
    p.add_argument("--save", action="store_true")
    p.add_argument("--gif", action="store_true")
    p.add_argument("--dur", action="store_true")
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    eye = Eye(os.path.join(here, INPUT_FILE))
    to_ascii = Ascii(
        eye.frame(0),
        args.width,
        args.height,
        noise_amount=args.noise,
        contour_mask=eye.contour_mask,
    )
    ts = timeline()
    rendered_eye = {t: eye.frame(t) for t in set(ts)}
    frames = [to_ascii(rendered_eye[t]) for t in ts]

    if args.save:
        os.makedirs("frames", exist_ok=True)
        for i, f in enumerate(frames):
            with open(f"frames/frame_{i:03d}.txt", "w", encoding="utf-8") as fh:
                fh.write(f)
        print(f"Saved {len(frames)} frames to frames/ ({FPS} fps)")
    if args.gif:
        save_gif(frames, "blink.gif")
        print("Saved blink.gif")
    if args.dur:
        save_dur(
            frames,
            "blink.dur",
            FPS,
            version=args.dur_version,
            color_format=args.color_format,
            fg_idx=args.fg,
        )
        print(
            f"Saved blink.dur (v{args.dur_version}, {args.color_format}-col, "
            f"fg={args.fg}, {len(frames)} frames @ {FPS} fps)"
        )
    if args.save or args.gif or args.dur:
        return

    os.system("")                                   # enables ANSI on Windows
    print("\033[2J\033[?25l", end="")
    try:
        while True:
            for f in frames:
                print("\033[H" + f, end="", flush=True)
                time.sleep(1 / FPS)
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?25h")


if __name__ == "__main__":
    main()