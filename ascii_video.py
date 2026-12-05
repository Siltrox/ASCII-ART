"""
Convertit une vidéo en ASCII art et la joue dans une fenêtre (même moteur que sukuna_fuga.py).

Chaque image de la vidéo est réduite à la grille de caractères :
  - la luminosité choisit le caractère (dense = clair),
  - la couleur du pixel colore le caractère,
  - les contours (le trait de l'animé) deviennent des caractères | / - \\ orientés.

Lancer :  python ascii_video.py                       (fuga.mp4 à côté du script, passages déjà choisis)
          python ascii_video.py autre_video.mp4        (toute la vidéo)
          python ascii_video.py video.mp4 9.0-10.3 12-19.6   (passages au choix, en secondes)
Touches : ESPACE pause | F plein écran | ESC quitter
"""

import math
import os
import sys

import cv2
import numpy as np

import sukuna_fuga as engine

COLS, ROWS = engine.COLS, engine.ROWS
RAMP = engine.RAMP
EDGE_CHARS = [RAMP.index(c) for c in "-\\|/"]       # orientation du trait : 0°, 45°, 90°, 135°

DEFAULT_VIDEO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuga.mp4")
# les passages de la scène : les mains qui créent le feu, puis la flèche
DEFAULT_PARTS = [(9.0, 10.3), (12.0, 19.6), (26.7, 29.7)]
# éléments du lecteur vidéo à effacer (fraction de l'image : x0, y0, x1, y1) et jusqu'à quand
OVERLAYS = [((0.455, 0.0, 0.545, 0.10), 1e9),        # boutons en haut
            ((0.945, 0.90, 1.0, 1.0), 1e9),          # logo en bas à droite
            ((0.86, 0.52, 0.97, 0.63), 12.0),        # « +5 > » quand on avance
            ((0.0, 0.52, 0.12, 0.63), 12.0)]         # « < -5 » quand on recule


def clean(frame, t):
    """efface les icônes du lecteur en les remplissant avec l'image autour"""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1), until in OVERLAYS:
        if t < until:
            mask[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def to_ascii(frame, rows):
    """une image BGR -> (indices de caractères, couleurs) sur `rows` lignes x COLS colonnes"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    small = cv2.resize(rgb, (COLS, rows), interpolation=cv2.INTER_AREA)
    lum = cv2.resize(gray, (COLS, rows), interpolation=cv2.INTER_AREA)

    # contours : gradient sur l'image légèrement floutée, puis réduit à la grille
    g = cv2.GaussianBlur(gray, (0, 0), 1.6)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.resize(gx, (COLS, rows), interpolation=cv2.INTER_AREA)
    gy = cv2.resize(gy, (COLS, rows), interpolation=cv2.INTER_AREA)
    mag = np.hypot(gx, gy)

    # caractère selon la luminosité (un peu de contraste en plus)
    b = np.clip((lum - 0.03) / 0.6, 0, 1) ** 0.8
    idx = (b * (len(RAMP) - 1)).astype(np.int32)

    # traits : orientation perpendiculaire au gradient
    edge_ang = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    bins = (((edge_ang + 22.5) // 45) % 4).astype(np.int32)
    edge = (mag > 0.17) & (lum > 0.06)
    idx = np.where(edge, np.take(EDGE_CHARS, bins), idx)

    # couleur : teinte du pixel, ravivée pour rester visible sur fond noir
    peak = np.maximum(small.max(axis=2, keepdims=True), 0.12)
    col = small / peak * (0.5 + 0.5 * np.sqrt(np.clip(lum / 0.6, 0, 1)))[..., None]
    col = np.clip(col * 255, 0, 255)
    idx = np.where(lum < 0.03, 0, idx)                 # noir pur -> case vide
    return idx, col


def load(path, parts):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la vidéo : {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # la vidéo garde ses proportions : bandes noires en haut et en bas si besoin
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
        print(f"  passage {a:.1f}s -> {z:.1f}s chargé ({len(frames)} images au total)")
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
