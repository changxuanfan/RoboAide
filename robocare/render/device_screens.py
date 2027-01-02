"""Device displays and broadcast stills shared by live observations and replay. The behaviours ask for the file that shows a given reading (thermometer_screen_file, oximeter_screen_file);
it is drawn once and kept. The static artwork of the room (labels, packaging, book covers) is made by separate print tools,
which use the same drawing helpers from here."""

import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from robocare.paths import ASSETS, CACHE, LIBRARY

PRINTS_DIR = os.path.join(ASSETS, "prints")
FONTS_DIR = os.path.join(LIBRARY, "fonts")
SEVEN_SEGMENT_FONT = os.path.join(
    FONTS_DIR, "dseg", "DSEG7Classic-Bold.ttf"
)  # seven-segment font (OFL 1.1, github.com/keshikan/DSEG v0.46)
THERMOMETER_DIR = os.path.join(PRINTS_DIR, "forehead_thermometer")
THERMOMETER_SCREEN_DIR = os.path.join(CACHE, "screens", "thermometer_en")  # drawn at run time, kept for reuse
OXIMETER_DIR = os.path.join(PRINTS_DIR, "blister_oximeter")
OXIMETER_SCREEN_DIR = os.path.join(CACHE, "screens", "oximeter_en")
FACES = dict(sans="NotoSansSC", serif="NotoSerifSC", brush="MaShanZheng")


def font(size, weight="Regular", face="NotoSansSC"):
    f = ImageFont.truetype(os.path.join(FONTS_DIR, face + ".ttf"), size)
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


def face_font(size, weight="Regular", face="sans"):
    return font(max(int(size), 6), weight, FACES[face])


def text_width(s, size, weight="Regular", face="sans", sp=0):
    f = face_font(size, weight, face)
    return sum(f.getlength(c) for c in s) + sp * max(len(s) - 1, 0)


def draw_text(
    im,
    xy,
    s,
    size,
    fill=(30, 30, 30),
    weight="Regular",
    face="sans",
    anchor="mm",
    sp=0,
    stroke=0,
    sfill=None,
    maxw=None,
):
    """Draw one line of text. sp is the letter spacing (pixels); with maxw the size shrinks until it fits. Returns (width, actual
    size)."""
    d = im if isinstance(im, ImageDraw.ImageDraw) else ImageDraw.Draw(im)
    if maxw:
        while text_width(s, size, weight, face, sp) > maxw and size > 6:
            size *= 0.96
    f = face_font(size, weight, face)
    W = text_width(s, size, weight, face, sp)
    if sp == 0:
        d.text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=sfill)
        return W, size
    x = xy[0] - {"l": 0, "m": W / 2, "r": W}[anchor[0]]
    for ch in s:
        d.text((x, xy[1]), ch, font=f, fill=fill, anchor="l" + anchor[1], stroke_width=stroke, stroke_fill=sfill)
        x += f.getlength(ch) + sp
    return W, size


def draw_text_with_subscript(im, xy, parts, size, fill, weight="Regular", face="sans", anchor="mm"):
    """One line of text with subscripts: parts is [(text, is_subscript)]. The font has no subscript glyphs such as "₂" (they render
    as boxes), so a subscript is a smaller "2" drawn lower. The first letter of anchor (l/m/r) is the horizontal alignment, the
    second (m/s) the vertical one (middle/baseline)."""
    d = ImageDraw.Draw(im)
    fn = face_font(size, weight, face)
    fs = face_font(size * 0.64, weight, face)
    widths = [(fs if sub else fn).getlength(t) for t, sub in parts]
    W = sum(widths)
    x = xy[0] - {"l": 0, "m": W / 2, "r": W}[anchor[0]]
    asc, desc = fn.getmetrics()
    base = xy[1] + ((asc - desc) / 2 if anchor[1] == "m" else 0)
    for (t, sub), w in zip(parts, widths):
        d.text((x, base + (size * 0.20 if sub else 0)), t, font=fs if sub else fn, fill=fill, anchor="ls")
        x += w
    return W


def add_noise(im, sigma=3.0, seed=0, mono=True):
    rng = np.random.default_rng(seed)
    a = np.asarray(im.convert("RGB")).astype(float)
    a += rng.normal(0, sigma, a.shape[:2] + ((1,) if mono else (3,)))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def rounded_rect(d, box, r, **kw):
    d.rounded_rectangle([int(v) for v in box], radius=int(r), **kw)


def _truetype(path, px):
    try:
        return ImageFont.truetype(path if os.path.exists(path) else SEVEN_SEGMENT_FONT, int(px))
    except Exception:
        return None


def _cached_file(name, fn):
    path = os.path.join(OXIMETER_SCREEN_DIR, name + ".png")
    if not os.path.exists(path):
        os.makedirs(OXIMETER_SCREEN_DIR, exist_ok=True)
        im = fn()
        tmp = path + f".{os.getpid()}.tmp.png"
        im.save(tmp)
        os.replace(tmp, path)
    return "out/runtime/screens/oximeter_en/" + os.path.basename(path)


def _drawn_digits(d, x, y, s, h, col, w=None):
    """Seven-segment digits: draw the string s (digits, decimal point, L, o, H, i, -) at (x, y) with character height h. Returns
    the x reached."""
    w = w or h * 0.52
    t = h * 0.13
    segs = {
        "0": "abcdef",
        "1": "bc",
        "2": "abged",
        "3": "abgcd",
        "4": "fgbc",
        "5": "afgcd",
        "6": "afgedc",
        "7": "abc",
        "8": "abcdefg",
        "9": "abfgcd",
        "-": "g",
        "L": "fed",
        "o": "gcde",
        "H": "fbgec",
        "i": "c",
        " ": "",
    }

    def seg(k, x0):
        g = t * 0.22
        if k in "agd":
            yy = y + {"a": 0, "g": h / 2 - t / 2, "d": h - t}[k]
            d.polygon(
                [
                    (x0 + g + t * 0.5, yy + t / 2),
                    (x0 + g + t, yy),
                    (x0 + w - g - t, yy),
                    (x0 + w - g - t * 0.5, yy + t / 2),
                    (x0 + w - g - t, yy + t),
                    (x0 + g + t, yy + t),
                ],
                fill=col,
            )
        else:
            xx = x0 + (0 if k in "fe" else w - t)
            y0, y1 = (y + g + t * 0.5, y + h / 2 - g) if k in "fb" else (y + h / 2 + g, y + h - g - t * 0.5)
            d.polygon(
                [
                    (xx + t / 2, y0),
                    (xx + t, y0 + t * 0.5),
                    (xx + t, y1 - t * 0.5),
                    (xx + t / 2, y1),
                    (xx, y1 - t * 0.5),
                    (xx, y0 + t * 0.5),
                ],
                fill=col,
            )

    for ch in s:
        if ch == ".":
            d.ellipse((x - t * 0.3, y + h - t * 1.15, x + t * 0.85, y + h), fill=col)
            x += t * 1.5
            continue
        for k in segs.get(ch, ""):
            seg(k, x)
        x += w + t * 1.25
    return x


def thermometer_screen(text, mode="body", on=True):
    """One image of the LCD (30 x 21 mm). on=False is the switched-off look: faint segments on a grey-green background. The mode
    labels ("body" / "object" temperature), the °C sign and the other markings are the device's own Chinese display and stay
    as they are."""
    ppm = 40
    W, H = 30.0, 21.0
    bg = (150, 172, 150) if on else (112, 122, 108)
    t = Image.new("RGB", (int(W * ppm), int(H * ppm)), bg)
    d = ImageDraw.Draw(t, "RGBA")
    ghost = (0, 0, 0, 16)
    ink = (24, 30, 26, 255)
    # digits in DSEG7: first 88.8 in a very faint colour (the ghost of unlit segments), then the reading, right-aligned at the same place
    if os.path.exists(SEVEN_SEGMENT_FONT):
        f = ImageFont.truetype(
            SEVEN_SEGMENT_FONT, int(8.4 * ppm)
        )  # 8.4 mm digits: three digits and the point are about 20 mm wide
        xr, yb = 23.0 * ppm, 15.4 * ppm
        gh = tuple(
            int(c * 0.93) for c in bg
        )  # the ghost is drawn in an opaque colour 7% darker than the background (PIL text does not blend alpha)
        d.text((xr, yb), "88.8", font=f, fill=gh, anchor="rs")
        if on and text:
            d.text((xr, yb), text, font=f, fill=ink[:3], anchor="rs")
    else:
        _drawn_digits(d, 3.2 * ppm, 5.6 * ppm, "88.8", 10.6 * ppm, ghost)
        if on and text:
            _drawn_digits(d, 3.2 * ppm, 5.6 * ppm, text, 10.6 * ppm, ink)
    draw_text(t, (26.2 * ppm, 7.6 * ppm), "℃", 3.6 * ppm, ink[:3] if on else (96, 106, 94), "Bold")
    for i, (lab, key) in enumerate((("BODY", "body"), ("OBJ", "object"))):
        act = on and mode == key
        x = (5.2 + i * 8.6) * ppm
        if act:
            rounded_rect(d, (x - 3.6 * ppm, 1.0 * ppm, x + 3.6 * ppm, 4.4 * ppm), 0.6 * ppm, fill=ink)
        draw_text(t, (x, 2.7 * ppm), lab, 2.1 * ppm, bg if act else ((60, 70, 62) if on else (98, 108, 96)), "Bold")
    # battery
    bx, by = 23.4 * ppm, 1.4 * ppm
    c2 = ink if on else (96, 106, 94, 255)
    d.rectangle((bx, by, bx + 4.4 * ppm, by + 2.4 * ppm), outline=c2, width=int(0.25 * ppm))
    d.rectangle((bx + 4.4 * ppm, by + 0.7 * ppm, bx + 4.9 * ppm, by + 1.7 * ppm), fill=c2)
    if on:
        for k in range(3):
            d.rectangle(
                (bx + (0.5 + k * 1.25) * ppm, by + 0.5 * ppm, bx + (1.4 + k * 1.25) * ppm, by + 1.9 * ppm), fill=ink
            )
        draw_text(t, (15 * ppm, 18.6 * ppm), "MEM 01", 2.1 * ppm, (50, 60, 52), "Medium")
    t = add_noise(t, 1.2, 5)
    return t, W, H


def thermometer_screen_file(text, mode="body"):
    """Keep a stable, machine-independent screen key in the recording. Resolve it at render time, including after resume."""
    on = bool(text)
    name = "off" if not on else f"{mode}_{text.replace('-', 'w')}"
    path = os.path.join(THERMOMETER_SCREEN_DIR, f"lcd_{name}.png")
    if not os.path.exists(path):
        os.makedirs(THERMOMETER_SCREEN_DIR, exist_ok=True)
        t, _, _ = thermometer_screen(text, mode, on)
        tmp = path + f".{os.getpid()}.tmp.png"
        t.save(tmp)
        os.replace(tmp, path)
    return "out/runtime/screens/thermometer_en/" + os.path.basename(path)


def oximeter_screen(spo2=0, pulse=0, on=True, alarm=False, bar=0.55):
    """0.96-inch OLED (22 x 11.5 mm): two-digit SpO₂ on the left (cyan), pulse rate on the right (yellow), a pulse strength bar in
    the middle, a line of small text below. Black when off. The low-oxygen alarm mark is a triangle and "LOW"."""
    ppm = 40
    W, H = 22.0, 11.5
    im = Image.new("RGB", (int(W * ppm), int(H * ppm)), (3, 4, 6))
    if not on:
        return im
    d = ImageDraw.Draw(im, "RGBA")
    cy_, yl = (40, 214, 232), (250, 206, 40)
    red = (255, 70, 60)
    f = _truetype(SEVEN_SEGMENT_FONT, 6.0 * ppm)
    draw_text_with_subscript(
        im,
        (2.6 * ppm, 1.3 * ppm),
        [("%SpO", False), ("2", True)],
        1.5 * ppm,
        red if alarm else cy_,
        "Bold",
        anchor="lm",
    )
    draw_text(im, (14.6 * ppm, 1.3 * ppm), "PR bpm", 1.5 * ppm, yl, "Bold", anchor="lm")
    a = "--" if not spo2 else f"{spo2:d}"
    b = "--" if not pulse else f"{pulse:d}"
    if f:
        d.text((9.8 * ppm, 9.0 * ppm), a, font=f, fill=red if alarm else cy_, anchor="rs")
        d.text((21.6 * ppm, 9.0 * ppm), b, font=f, fill=yl, anchor="rs")
    # pulse strength bar
    n = 8
    lit = int(round(n * (bar if spo2 else 0.0)))
    for k in range(n):
        y0 = (9.0 - (k + 1) * 0.9) * ppm
        d.rectangle((10.5 * ppm, y0, 11.3 * ppm, y0 + 0.6 * ppm), fill=(60, 220, 90) if k < lit else (18, 30, 22))
    # battery
    d.rectangle((0.6 * ppm, 9.9 * ppm, 2.6 * ppm, 10.9 * ppm), outline=(200, 200, 200), width=2)
    d.rectangle((0.8 * ppm, 10.1 * ppm, 2.0 * ppm, 10.7 * ppm), fill=(200, 200, 200))
    if alarm:
        draw_text(im, (7 * ppm, 10.4 * ppm), "▲ LOW", 1.3 * ppm, red, "Bold")
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    return im


def oximeter_screen_file(spo2=0, pulse=0, on=True, alarm=False):
    """Image file of one OLED screen (drawn on first use, cached under screens/oximeter_en/ in the cache directory). FingerOximeter
    outputs a stable screen key for replay."""
    name = "ox_off" if not on else f"ox_{spo2}_{pulse}{'_a' if alarm else ''}"
    return _cached_file(name, lambda: oximeter_screen(spo2, pulse, on, alarm))


def _opera_card():
    """The third still is a static programme card. The pack supplies only the other two channels."""
    path = os.path.join(CACHE, "screens", "tv_opera.png")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        im = Image.new("RGB", (1920, 1110), "#1e1223")
        d = ImageDraw.Draw(im)
        for x in (0, 1920):
            for offset in range(440, 0, -28):
                edge = x + (offset if x == 0 else -offset)
                d.polygon(
                    [(x, 0), (edge, 0), ((x + edge) / 2, 720), (edge, 1110), (x, 1110)],
                    fill=(110 + offset % 73, 20, 40),
                )
        d.line((615, 695, 1305, 695), fill="#d1a365", width=4)
        draw_text(d, (960, 495), "OPERA", 192, "#f6ddad", "Bold", sp=16)
        draw_text(d, (960, 791), "CHANNEL 2", 62, "#ffe7b3", sp=10)
        tmp = path + f".{os.getpid()}.tmp.png"
        im.save(tmp)
        os.replace(tmp, path)
    return path


def _resolve_bp(match):
    # The recorded key is stable across machines. The cache directory is private to each process.
    from robocare.behaviors.library.vital_signs import _screen_image

    path = os.path.join(OXIMETER_SCREEN_DIR, match[0].split("/")[-1])
    if not os.path.isfile(path):
        if match["pressure"] is not None:
            _screen_image("deflate", pressure=int(match["pressure"]), heart=bool(match["heartbeat"]))
        elif match["error"]:
            _screen_image("error", error=match["error"])
        elif match["phase"]:
            _screen_image(match["phase"], int(match["sys"]), int(match["dia"]), int(match["pulse"]))
        else:
            _screen_image("off")
    return path


_BP_FILE = re.compile(
    r"oximeter_en/bp_(?:off|(?P<error>E[123])|p(?P<pressure>\d{1,3})(?P<heartbeat>_h)?|"
    r"(?P<phase>result|memory|selftest)_(?P<sys>\d{1,3})_(?P<dia>\d{1,3})_(?P<pulse>\d{1,3}))\.png"
)


def resolve_screen(key):
    """Resolve recorded screen keys into this run's scratch space. A replay can regenerate any reading from its key."""
    if key in ("tv_news", "tv_weather"):
        return os.path.join(PRINTS_DIR, key + ".png")
    if key == "tv_opera":
        return _opera_card()
    if not key.startswith("out/runtime/screens/"):
        return key
    sub = key[len("out/runtime/screens/") :]
    if match := _BP_FILE.fullmatch(sub):
        return _resolve_bp(match)
    if match := re.fullmatch(r"thermometer_en/lcd_(?:off|(body|object)_([0-9.]+|www|Lo|Hi))\.png", sub):
        path = os.path.join(CACHE, "screens", sub)
        if not os.path.isfile(path):
            thermometer_screen_file((match[2] or "").replace("w", "-"), match[1] or "body")
        return path
    if match := re.fullmatch(r"oximeter_en/ox_(?:off|([0-9]+)_([0-9]+)(_a)?)\.png", sub):
        path = os.path.join(CACHE, "screens", sub)
        if not os.path.isfile(path):
            oximeter_screen_file(int(match[1] or 0), int(match[2] or 0), bool(match[1]), bool(match[3]))
        return path
    return key


def intercom_status_images():
    """No visitor pictures, including on the monitor key. Keep weather in standby."""
    directory = os.path.join(CACHE, "screens", "intercom")
    result = {}
    for weather in ("sun_18", "rain_8"):
        image = os.path.join(PRINTS_DIR, "intercom", f"intercom_idle_{weather}.png")
        if os.path.isfile(image):
            result[f"intercom:idle:{weather}"] = image
    for state, label in (
        ("monitor", "Audio ready"),
        ("ringing", "Incoming call"),
        ("talking", "Talk active"),
        ("unlocked", "Latch released"),
    ):
        target = os.path.join(directory, f"status_v2_{state}.png")
        if not os.path.exists(target):
            os.makedirs(directory, exist_ok=True)
            picture = Image.new("RGB", (1024, 576), "#112635")
            draw_text(picture, (512, 140), "ENTRY INTERCOM", 42, (161, 207, 222))
            draw_text(picture, (512, 300), label, 88, (244, 246, 247), "Bold")
            tmp = target + f".{os.getpid()}.tmp.png"
            picture.save(tmp)
            os.replace(tmp, target)
        result[f"intercom:{state}"] = target
    return result
