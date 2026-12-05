"""
ASCII animation engine (numpy + pygame).

A frame is two arrays on a COLS x ROWS character grid:
  b   : brightness 0..1  -> picks the character (dense = bright)
  col : RGB 0..255       -> tints the character

A procedural animation is just a function  frame(t) -> (b, col)  passed to main():

    import ascii_engine as E
    def frame(t):
        b = ...                       # (ROWS, COLS) floats, use E.U / E.Y as coordinates
        return b, E.FIRE(b)
    if __name__ == "__main__":
        E.main(frame, duration=6.0, title="My animation")

Command line (same for every animation built on this engine):
    python my_anim.py                       play in a window (SPACE pause | F fullscreen | ESC quit)
    python my_anim.py --snap 1 2.5 4        save a contact sheet of those instants (preview.png)
    python my_anim.py --export out.mp4      render the loop to an MP4 video
"""

import argparse
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Character grid
# ---------------------------------------------------------------------------
CELL_W, CELL_H = 6, 10
COLS, ROWS = 212, 72
WIN_W, WIN_H = COLS * CELL_W, ROWS * CELL_H          # 1272 x 720

RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

# coordinates of each cell: U horizontal (-1.77..1.77), Y vertical (-1..1, up = +1)
_cx = ((np.arange(COLS) + 0.5) * CELL_W - WIN_W / 2) / (WIN_H / 2)
_cy = (WIN_H / 2 - (np.arange(ROWS) + 0.5) * CELL_H) / (WIN_H / 2)
U, Y = np.meshgrid(_cx.astype(np.float32), _cy.astype(np.float32))
VIG = np.clip(1 - 0.30 * (U ** 2 / 3 + Y ** 2), 0.3, 1)

# ---------------------------------------------------------------------------
# Helpers: noise, shapes, colors
# ---------------------------------------------------------------------------
_G = np.random.default_rng(1337).random((256, 256)).astype(np.float32)


def vnoise(x, y):
    """smooth value noise, 0..1"""
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    xi, yi = x0.astype(np.int64) & 255, y0.astype(np.int64) & 255
    xj, yj = (xi + 1) & 255, (yi + 1) & 255
    a, b, c, d = _G[yi, xi], _G[yi, xj], _G[yj, xi], _G[yj, xj]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(x, y, octaves=3):
    """fractal noise (fire, smoke, clouds, water), 0..1"""
    s, amp, freq = 0.0, 0.5, 1.0
    for _ in range(octaves):
        s = s + amp * vnoise(x * freq, y * freq)
        freq *= 2.03
        amp *= 0.5
    return s / (1 - 0.5 ** octaves)


def smooth(e0, e1, x):
    """smoothstep; also works with e0 > e1 (falls instead of rises)"""
    d = np.asarray(e1 - e0, np.float32)
    t = np.clip((x - e0) / np.where(d == 0, 1e-9, d), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, k):
    return a + (b - a) * k


def seg(px, py, ax, ay, bx, by):
    """distance from each point to segment A-B, and position h (0..1) along it.
    Subtract a radius to get a capsule: inside where seg(...)[0] - r < 0."""
    pax, pay, bax, bay = px - ax, py - ay, bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-9), 0, 1)
    return np.hypot(pax - bax * h, pay - bay * h), h


def gradient(stops):
    """color ramp from [(position 0..1, r, g, b), ...] -> function x -> RGB array"""
    st = np.asarray(stops, np.float32)

    def color(x):
        x = np.clip(np.asarray(x, np.float32), 0, 1)
        out = np.stack([np.interp(x.ravel(), st[:, 0], st[:, k]) for k in (1, 2, 3)], -1)
        return out.reshape(x.shape + (3,))
    return color


FIRE = gradient([[0.00, 0, 0, 0], [0.18, 60, 0, 0], [0.38, 170, 12, 4], [0.58, 250, 60, 0],
                 [0.76, 255, 160, 25], [0.90, 255, 232, 140], [1.00, 255, 255, 255]])
BLUE_FIRE = gradient([[0.00, 0, 0, 0], [0.20, 0, 10, 50], [0.42, 10, 60, 190], [0.62, 40, 150, 255],
                      [0.80, 140, 220, 255], [1.00, 255, 255, 255]])
VOID = gradient([[0.00, 0, 0, 0], [0.22, 30, 0, 50], [0.45, 110, 20, 170], [0.68, 200, 70, 255],
                 [0.86, 240, 180, 255], [1.00, 255, 255, 255]])
LIGHTNING = gradient([[0.00, 0, 0, 0], [0.30, 20, 20, 70], [0.60, 120, 140, 255], [0.85, 210, 220, 255],
                      [1.00, 255, 255, 255]])


def to_cell(us, ys):
    """scene coordinates -> integer (row, col) cell indices"""
    c = ((us * (WIN_H / 2) + WIN_W / 2) / CELL_W).astype(int)
    r = ((WIN_H / 2 - ys * (WIN_H / 2)) / CELL_H).astype(int)
    return r, c


def dots(heat, us, ys, value):
    """stamp single-cell particles (sparks, embers, stars, rain) into a brightness array"""
    r, c = to_cell(np.asarray(us), np.asarray(ys))
    ok = (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS)
    np.maximum.at(heat, (r[ok], c[ok]), np.broadcast_to(value, ok.shape)[ok])


def window(cx, cy, rad):
    """(row slice, col slice) of the box around (cx, cy): compute costly shapes only there"""
    c0 = int(((cx - rad) * (WIN_H / 2) + WIN_W / 2) / CELL_W)
    c1 = int(((cx + rad) * (WIN_H / 2) + WIN_W / 2) / CELL_W) + 1
    r0 = int((WIN_H / 2 - (cy + rad) * (WIN_H / 2)) / CELL_H)
    r1 = int((WIN_H / 2 - (cy - rad) * (WIN_H / 2)) / CELL_H) + 1
    return slice(max(r0, 0), max(min(r1, ROWS), 0)), slice(max(c0, 0), max(min(c1, COLS), 0))


# ---------------------------------------------------------------------------
# Brightness + color -> characters
# ---------------------------------------------------------------------------
def to_chars(b, col, rng=None, vignette=True):
    """(b, col) -> (character indices, character colors)"""
    if vignette:
        b = b * VIG
    if rng is not None:
        b = b + (rng.random(b.shape) - 0.5) * 0.015
    b = np.clip(b, 0, 1)
    return (b * (len(RAMP) - 1)).astype(np.int32), col * (0.35 + 0.65 * np.sqrt(b))[..., None]


def procedural(frame_fn, seed=None):
    """wrap frame(t) -> (b, col) into get(t) -> (indices, colors)"""
    rng = np.random.default_rng(seed)
    return lambda t: to_chars(*frame_fn(t), rng)


# ---------------------------------------------------------------------------
# Fast drawing: every (character, color) pair is pre-drawn once as a small tile
# ---------------------------------------------------------------------------
QL = 8                                       # 8 levels per channel -> 512 colors


def build_atlas(pygame):
    font = None
    for size in range(8, 17):
        cand = pygame.font.SysFont("consolas,dejavusansmono,menlo,couriernew", size)
        if cand.size("@")[0] <= CELL_W + 0.5:
            font = cand
    font = font or pygame.font.SysFont("consolas,couriernew", 10)
    atlas = np.zeros((len(RAMP), CELL_W, CELL_H), np.uint8)
    asc = font.get_ascent()
    for i, ch in enumerate(RAMP):
        a = pygame.surfarray.array3d(font.render(ch, True, (255, 255, 255), (0, 0, 0)))[:, :, 0]
        w, h = a.shape
        ox, oy = max(0, (w - CELL_W) // 2), max(0, min(h - CELL_H, asc - CELL_H + 2))
        crop = a[ox:ox + CELL_W, oy:oy + CELL_H]
        atlas[i, :crop.shape[0], :crop.shape[1]] = crop
    return atlas


def build_tiles(atlas):
    levels = np.arange(QL, dtype=np.float32) * 255 / (QL - 1)
    pal = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1).reshape(-1, 3)
    glow = np.linspace(0, 1, len(RAMP), dtype=np.float32) * 0.18          # glow behind the letters
    mask = atlas.astype(np.float32) / 255
    tiles = (mask[:, None, :, :, None] + glow[:, None, None, None, None]) * pal[None, :, None, None, :]
    return np.minimum(tiles, 255).astype(np.uint8).reshape(-1, CELL_W, CELL_H, 3)


def compose(idx, col, tiles):
    """(ROWS, COLS) indices + colors -> (WIN_W, WIN_H, 3) image for pygame.surfarray"""
    idx = np.asarray(idx, np.int32)
    q = np.clip(np.rint(np.asarray(col, np.float32) * ((QL - 1) / 255)), 0, QL - 1).astype(np.int32)
    key = idx * QL ** 3 + (q[..., 0] * QL + q[..., 1]) * QL + q[..., 2]
    return tiles[key.T].transpose(0, 2, 1, 3, 4).reshape(WIN_W, WIN_H, 3)


# ---------------------------------------------------------------------------
# Output: window, preview sheet, MP4
# ---------------------------------------------------------------------------
def _pygame(headless):
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    try:
        import pygame
    except ImportError:
        sys.exit("pygame is not installed:  pip install pygame numpy")
    pygame.init()
    return pygame


def play(get, duration, title="ASCII", fps=60):
    """open a window and loop get(t) for t in [0, duration)"""
    pygame = _pygame(False)
    screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.SCALED)
    pygame.display.set_caption(title)
    tiles = build_tiles(build_atlas(pygame))
    clock, t, paused = pygame.time.Clock(), 0.0, False
    while True:
        dt = clock.tick(fps) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
        if not paused:
            t = (t + min(dt, 0.05)) % duration
        pygame.surfarray.blit_array(screen, compose(*get(t), tiles))
        pygame.display.flip()


def snapshot(get, times, path):
    """save the given instants as one PNG (full size for one instant, 2-column half-size sheet otherwise)"""
    pygame = _pygame(True)
    tiles = build_tiles(build_atlas(pygame))
    imgs = [compose(*get(t), tiles) for t in times]                     # (W, H, 3) each
    if len(imgs) > 1:
        imgs = [im.reshape(WIN_W // 2, 2, WIN_H // 2, 2, 3).mean((1, 3)).astype(np.uint8) for im in imgs]
        w, h = imgs[0].shape[:2]
        rows = (len(imgs) + 1) // 2
        sheet = np.zeros((w * 2, h * rows, 3), np.uint8)
        for i, im in enumerate(imgs):
            sheet[(i % 2) * w:(i % 2 + 1) * w, (i // 2) * h:(i // 2 + 1) * h] = im
        img = sheet
    else:
        img = imgs[0]
    pygame.image.save(pygame.surfarray.make_surface(img), path)
    print(f"preview saved: {os.path.abspath(path)}")


def export(get, duration, path, fps=30):
    """render one loop to an MP4 file (needs opencv-python)"""
    import cv2
    pygame = _pygame(True)
    tiles = build_tiles(build_atlas(pygame))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIN_W, WIN_H))
    n = max(1, int(round(duration * fps)))
    for i in range(n):
        rgb = compose(*get(i / fps), tiles).transpose(1, 0, 2)
        writer.write(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"video saved: {os.path.abspath(path)}  ({n} frames, {fps:g} fps)")


def add_output_args(parser):
    parser.add_argument("--snap", nargs="+", type=float, metavar="T",
                        help="save these instants (seconds) to a PNG instead of opening a window")
    parser.add_argument("--out", default="preview.png", help="PNG path for --snap (default preview.png)")
    parser.add_argument("--export", metavar="FILE.mp4", help="render one loop to an MP4 video")
    parser.add_argument("--fps", type=float, default=30, help="frame rate for --export (default 30)")


def run_output(args, get, duration, title):
    if args.snap:
        snapshot(get, args.snap, args.out)
    elif args.export:
        export(get, duration, args.export, args.fps)
    else:
        play(get, duration, title)


def main(frame_fn, duration, title="ASCII"):
    """entry point for procedural animations: frame_fn(t) -> (b, col)"""
    parser = argparse.ArgumentParser(description=title)
    add_output_args(parser)
    run_output(parser.parse_args(), procedural(frame_fn), duration, title)
