"""
Converts a video to ASCII art and plays it in a window (same engine as sukuna_fuga.py).

Each video frame is reduced to the character grid:
  - brightness picks the character (dense = bright),
  - the pixel's color tints the character,
  - outlines (the anime's line art) become oriented | / - \\ characters.

Run :  python ascii_video.py                          (fuga.mp4 next to the script, preset passages)
       python ascii_video.py other_video.mp4          (the whole video)
       python ascii_video.py video.mp4 9.0-10.3 12-19.6   (chosen passages, in seconds)
Keys : SPACE pause | F fullscreen | ESC quit
"""

import math
import os
import sys

import cv2
import numpy as np

import sukuna_fuga as engine

COLS, ROWS = engine.COLS, engine.ROWS
RAMP = engine.RAMP
EDGE_CHARS = [RAMP.index(c) for c in "-\\|/"]       # stroke orientation: 0°, 45°, 90°, 135°

DEFAULT_VIDEO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuga.mp4")
# the passages of the scene: the hands creating the fire, then the arrow
DEFAULT_PARTS = [(9.0, 10.3), (12.0, 19.6), (26.7, 29.7)]
# video player elements to erase (fraction of the frame: x0, y0, x1, y1) and until when
OVERLAYS = [((0.455, 0.0, 0.545, 0.10), 1e9),        # buttons at the top
            ((0.945, 0.90, 1.0, 1.0), 1e9),          # logo at the bottom right
            ((0.86, 0.52, 0.97, 0.63), 12.0),        # "+5 >" when skipping forward
            ((0.0, 0.52, 0.12, 0.63), 12.0)]         # "< -5" when skipping back


def clean(frame, t):
    """erases the player icons by filling them in from the surrounding image"""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1), until in OVERLAYS:
        if t < until:
            mask[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def to_ascii(frame, rows):
    """a BGR frame -> (character indices, colors) on `rows` rows x COLS columns"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    small = cv2.resize(rgb, (COLS, rows), interpolation=cv2.INTER_AREA)
    lum = cv2.resize(gray, (COLS, rows), interpolation=cv2.INTER_AREA)

    # outlines: gradient of the slightly blurred image, then shrunk to the grid
    g = cv2.GaussianBlur(gray, (0, 0), 1.6)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.resize(gx, (COLS, rows), interpolation=cv2.INTER_AREA)
    gy = cv2.resize(gy, (COLS, rows), interpolation=cv2.INTER_AREA)
    mag = np.hypot(gx, gy)

    # character from brightness (with a bit of extra contrast)
    b = np.clip((lum - 0.03) / 0.6, 0, 1) ** 0.8
    idx = (b * (len(RAMP) - 1)).astype(np.int32)

    # strokes: orientation perpendicular to the gradient
    edge_ang = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    bins = (((edge_ang + 22.5) // 45) % 4).astype(np.int32)
    edge = (mag > 0.17) & (lum > 0.06)
    idx = np.where(edge, np.take(EDGE_CHARS, bins), idx)

    # color: the pixel's hue, boosted to stay visible on black
    peak = np.maximum(small.max(axis=2, keepdims=True), 0.12)
    col = small / peak * (0.5 + 0.5 * np.sqrt(np.clip(lum / 0.6, 0, 1)))[..., None]
    col = np.clip(col * 255, 0, 255)
    idx = np.where(lum < 0.03, 0, idx)                 # pure black -> empty cell
    return idx, col


def load(path, parts):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Could not open the video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # the video keeps its aspect ratio: black bars at the top and bottom if needed
    rows = min(ROWS, round(COLS * engine.CELL_W * h / w / engine.CELL_H))
    top = (ROWS - rows) // 2
    parts = parts or [(0, n / fps)]
    frames = []
    for a, z in parts:
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
        while cap.get(cv2.CAP_PROP_POS_MSEC) < z * 1000:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            ok, img = cap.read()
            if not ok:
                break
            idx, col = to_ascii(clean(img, t), rows)
            full_i = np.zeros((ROWS, COLS), np.uint8)
            full_c = np.zeros((ROWS, COLS, 3), np.uint8)
            full_i[top:top + rows], full_c[top:top + rows] = idx, col
            frames.append((full_i, full_c))
        print(f"  passage {a:.1f}s -> {z:.1f}s loaded ({len(frames)} frames in total)")
    return frames, fps


def run(path, parts):
    import pygame
    print(f"[VIDEO]  {os.path.basename(path)}")
    frames, fps = load(path, parts)
    pygame.init()
    screen = pygame.display.set_mode((engine.WIN_W, engine.WIN_H), pygame.SCALED)
    pygame.display.set_caption("Fuga")
    tiles = engine.build_tiles(engine.build_atlas(pygame))
    clock, k, paused = pygame.time.Clock(), 0.0, False
    while True:
        dt = clock.tick(60) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
        if not paused:
            k = (k + dt * fps) % len(frames)
        idx, col = frames[int(k)]
        pygame.surfarray.blit_array(screen, engine.compose(idx.astype(np.int32), col.astype(np.float32), tiles))
        pygame.display.flip()


def parse_parts(args):
    parts = []
    for a in args:
        x, y = a.split("-")
        parts.append((float(x), float(y)))
    return parts


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1], parse_parts(sys.argv[2:]))
    else:
        run(DEFAULT_VIDEO, DEFAULT_PARTS)
