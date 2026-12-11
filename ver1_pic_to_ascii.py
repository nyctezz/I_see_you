
from PIL import Image, ImageOps, ImageEnhance

# ==================================================
# CONFIGURATION
# ==================================================

# Output dimensions
WIDTH = 162
HEIGHT = 45

# Image adjustments
BRIGHTNESS = 1.15          # 1.0 = original
CONTRAST = 1.5             # 1.0 = original
SHARPNESS = 1.8            # 1.0 = original

# Automatic contrast
AUTOCONTRAST = True
AUTOCONTRAST_CUTOFF = 1

# Invert image (True = dark background becomes light)
INVERT = False

# Gradient presets (darkest -> lightest)
GRADIENTS = {
    "standard": "@@%#*+=-:. ",
    "dense":    "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. ",
    "smooth":   "█▓▒░@%#*+=-:. ",
    "blocks":   "█▓▒░ ",
    "classic":  "@#S%?*+;:,. ",
    "detailed": "@$B8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. ",
    "minimal":  "@#*:. ",
    "soft":     "█▓▒░╳╱╲+;:,. ",
}

# Select gradient
GRADIENT = "dense"

# Input / output files
INPUT_FILE = "eye3.jpg"
OUTPUT_FILE = "eye_ascii.txt"


# ==================================================
# ASCII CONVERSION
# ==================================================

def main():
    # Load image
    image = Image.open(INPUT_FILE).convert("L")

    # Resize
    image = image.resize(
        (WIDTH, HEIGHT),
        Image.Resampling.LANCZOS
    )

    # Automatic contrast
    if AUTOCONTRAST:
        image = ImageOps.autocontrast(
            image,
            cutoff=AUTOCONTRAST_CUTOFF
        )

    # Image adjustments
    image = ImageEnhance.Brightness(image).enhance(BRIGHTNESS)
    image = ImageEnhance.Contrast(image).enhance(CONTRAST)
    image = ImageEnhance.Sharpness(image).enhance(SHARPNESS)

    # Invert brightness
    if INVERT:
        image = ImageOps.invert(image)

    # Select gradient
    chars = GRADIENTS[GRADIENT]

    pixels = image.load()
    result = []

    # Convert pixels to ASCII
    for y in range(HEIGHT):
        line = ""

        for x in range(WIDTH):
            brightness = pixels[x, y]

            index = int(
                brightness / 255 * (len(chars) - 1)
            )

            line += chars[index]

        result.append(line)

    # Combine lines
    ascii_art = "\n".join(result)

    # Display
    print(ascii_art)

    # Save
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(ascii_art)

    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
