import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat


# =-=-=-=-= settings =-=-=-=-=

WIDTH = 192
HEIGHT = 54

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