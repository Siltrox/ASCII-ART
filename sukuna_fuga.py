"""
FUGA  -  la flèche de feu de Sukuna, en ASCII art.

Les mains de Sukuna font naître une flamme entre ses paumes, puis l'étirent
comme un arc : la flamme devient une flèche de feu... et il la décoche.
Chaque image est calculée avec numpy puis dessinée avec ~15 000 caractères.

Installation :  pip install pygame numpy
Lancer      :  python sukuna_fuga.py
Touches     :  ESPACE pause | F plein écran | ESC quitter
"""

import math
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Grille de caractères
# ---------------------------------------------------------------------------
CELL_W, CELL_H = 6, 10
COLS, ROWS = 212, 72
WIN_W, WIN_H = COLS * CELL_W, ROWS * CELL_H          # 1272 x 720
FPS = 60

RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

# coordonnées de chaque case : U horizontal, Y vertical (haut = +1)
_cx = ((np.arange(COLS) + 0.5) * CELL_W - WIN_W / 2) / (WIN_H / 2)
_cy = (WIN_H / 2 - (np.arange(ROWS) + 0.5) * CELL_H) / (WIN_H / 2)
U, Y = np.meshgrid(_cx.astype(np.float32), _cy.astype(np.float32))
VIG = np.clip(1 - 0.30 * (U ** 2 / 3 + Y ** 2), 0.3, 1)

# ---------------------------------------------------------------------------
# Chronologie (secondes)
# ---------------------------------------------------------------------------
IGNITE = (0.3, 2.8)      # la flamme naît entre les paumes
STRETCH = (3.0, 4.7)     # les mains s'écartent : la flamme devient flèche
RELEASE = 6.2            # il décoche
LOOP = 9.5               # durée totale avant de recommencer

NOCK_X, TIP_X = -0.98, 1.45     # arrière et pointe de la flèche une fois formée
CENTER = (0.0, 0.02)             # là où naît la flamme

# ---------------------------------------------------------------------------
# Outils : bruit, formes, couleurs
# ---------------------------------------------------------------------------
_G = np.random.default_rng(1337).random((256, 256)).astype(np.float32)


def vnoise(x, y):
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    xi, yi = x0.astype(np.int64) & 255, y0.astype(np.int64) & 255
    xj, yj = (xi + 1) & 255, (yi + 1) & 255
    a, b, c, d = _G[yi, xi], _G[yi, xj], _G[yj, xi], _G[yj, xj]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(x, y, octaves=3):
    s, amp, freq = 0.0, 0.5, 1.0
    for _ in range(octaves):
        s = s + amp * vnoise(x * freq, y * freq)
        freq *= 2.03
        amp *= 0.5
    return s / (1 - 0.5 ** octaves)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, k):
    return a + (b - a) * k


def seg(px, py, ax, ay, bx, by):
    """distance de chaque point au segment A-B, et position h (0..1) le long du segment"""
    pax, pay, bax, bay = px - ax, py - ay, bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-9), 0, 1)
    return np.hypot(pax - bax * h, pay - bay * h), h


FIRE = np.array([[0.00, 0, 0, 0], [0.18, 60, 0, 0], [0.38, 170, 12, 4], [0.58, 250, 60, 0],
                 [0.76, 255, 160, 25], [0.90, 255, 232, 140], [1.00, 255, 255, 255]], np.float32)


def fire_color(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    flat = x.ravel()
    out = np.stack([np.interp(flat, FIRE[:, 0], FIRE[:, k]) for k in (1, 2, 3)], -1)
    return out.reshape(x.shape + (3,))


# braises qui flottent
_r = np.random.default_rng(42)
N = 260
P_ANG, P_PH, P_SP, P_X = _r.random(N) * 2 * np.pi, _r.random(N), 0.6 + _r.random(N) * 0.8, _r.random(N)


def dots(heat, us, ys, value):
    c = ((us * (WIN_H / 2) + WIN_W / 2) / CELL_W).astype(int)
    r = ((WIN_H / 2 - ys * (WIN_H / 2)) / CELL_H).astype(int)
    ok = (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS)
    np.maximum.at(heat, (r[ok], c[ok]), np.broadcast_to(value, ok.shape)[ok])


# ---------------------------------------------------------------------------
# Les mains de Sukuna (formes géométriques : paume, doigts, avant-bras)
# ---------------------------------------------------------------------------
SKIN = np.array([205, 172, 152], np.float32)
TEX = fbm(U * 14, Y * 14)                    # grain de la peau (fixe)
HS = 2.0                                     # taille des mains
# (décalage, longueur, épaisseur, écartement) : index (côté pouce), majeur, annulaire, auriculaire
FINGERS = [(-0.062, 0.165, 0.023, -0.20), (-0.018, 0.180, 0.024, -0.06),
           (0.027, 0.168, 0.023, 0.08), (0.070, 0.130, 0.020, 0.24)]


def hand(b, col, light, cx, cy, ang, side, curl):
    """Dessine une main dans (b, col). ang = direction des doigts, side = ±1 (miroir),
    curl = 0 main ouverte ... 1 doigts repliés. Les doigts se plient vers la flamme."""
    ca, sa = math.cos(ang), math.sin(ang)

    def local(win):
        dx, dy = U[win] - cx, Y[win] - cy
        return (dx * ca + dy * sa) / HS, (-dx * sa + dy * ca) * side / HS

    # l'avant-bras traverse l'écran : calculé partout
    full = (slice(None), slice(None))
    lx, ly = local(full)
    d, h = seg(lx, ly, -0.03, 0.0, -1.0, 0.0)
    paint(b, col, light, TEX, d - (0.066 + 0.035 * h), "arm", h)

    # la main elle-même : calculée seulement dans un cadre autour d'elle (plus rapide)
    win = window(cx, cy, 0.7)
    lx, ly = local(win)
    parts = []                                                     # (distance, rôle, h)
    qx, qy = np.abs(lx - 0.02) - 0.058, np.abs(ly) - 0.072        # paume (rectangle arrondi)
    parts.append((np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - 0.03,
                  "palm", None))
    # pouce (côté flamme)
    p0, p1 = (-0.03, -0.065), (0.045, -0.118)
    a2 = 0.35 + curl * 0.9
    p2 = (p1[0] + 0.075 * math.cos(a2), p1[1] + 0.075 * math.sin(a2))
    d1, _ = seg(lx, ly, *p0, *p1)
    d2, h2 = seg(lx, ly, *p1, *p2)
    parts.append((d1 - 0.028, "finger", None))
    parts.append((d2 - 0.025, "tip", h2))
    # quatre doigts, chacun en trois phalanges
    for yo, L, r, spread in reversed(FINGERS):
        x, y, a = 0.085, yo, spread * (1 - 0.8 * curl) - curl * 0.35
        for k, frac in enumerate((0.45, 0.33, 0.25)):
            nx, ny = x + L * frac * math.cos(a), y + L * frac * math.sin(a)
            dd, hh = seg(lx, ly, x, y, nx, ny)
            parts.append((dd - r * (1 - 0.08 * k), "tip" if k == 2 else "finger", hh))
            x, y, a = nx, ny, a - curl * 1.05

    bw, cw, lw = b[win], col[win], light[win]                     # vues : on écrit directement dedans
    for d, role, h in parts:
        paint(bw, cw, lw, TEX[win], d, role, h)


def window(cx, cy, rad):
    c0 = int(((cx - rad) * (WIN_H / 2) + WIN_W / 2) / CELL_W)
    c1 = int(((cx + rad) * (WIN_H / 2) + WIN_W / 2) / CELL_W) + 1
    r0 = int((WIN_H / 2 - (cy + rad) * (WIN_H / 2)) / CELL_H)
    r1 = int((WIN_H / 2 - (cy - rad) * (WIN_H / 2)) / CELL_H) + 1
    return slice(max(r0, 0), max(min(r1, ROWS), 0)), slice(max(c0, 0), max(min(c1, COLS), 0))


def paint(b, col, light, tex, d, role, h):
    """peint une partie de la main : peau éclairée par le feu, contour sombre"""
    inside = d < 0
    if not inside.any():
        return
    depth = np.sqrt(np.clip(-d / 0.035, 0, 1))
    lum = (0.24 + 0.34 * depth + 0.10 * tex) * (0.55 + 1.3 * light)
    c = SKIN * (0.45 + 0.4 * light[..., None]) + np.array([255, 110, 35]) * (0.8 * light[..., None])
    if role == "arm":                       # marques noires autour du poignet
        band = ((h > 0.085) & (h < 0.105)) | ((h > 0.13) & (h < 0.15))
        lum = np.where(band, 0.55, lum)
        c = np.where(band[..., None], np.array([35, 25, 25]), c)
    if role == "tip":                       # ongles noirs
        nail = h > 0.55
        lum = np.where(nail, 0.5, lum)
        c = np.where(nail[..., None], np.array([45, 35, 38]), c)
    rim = inside & (d > -0.009)              # contour sombre qui sépare les doigts
    b[inside] = lum[inside]
    col[inside] = c[inside]
    b[rim] = 0.04
    col[rim] = (40, 20, 15)


def hand_poses(t):
    """positions des deux mains selon le temps : (x, y, angle, repli)"""
    s = float(smooth(*STRETCH, t))
    r = float(smooth(RELEASE, RELEASE + 0.25, t))
    breathe = 0.01 * math.sin(t * 2.0)
    back = (mix(-0.58, -1.28, s) - 0.08 * r, mix(-0.34, -0.07, s) + 0.03 * r + breathe,
            math.radians(mix(70, 2, s) + 20 * r), mix(0.30, 0.9, s) - 0.75 * r)
    front = (mix(0.58, 0.58, s), mix(-0.34, -0.16, s) - breathe,
             math.radians(mix(110, 90, s)), mix(0.30, 0.85, s))
    return back, front


# ---------------------------------------------------------------------------
# Le feu
# ---------------------------------------------------------------------------
def flame_ball(t, cx, cy, R, power):
    du, dy = U - cx, Y - cy
    r = np.hypot(du, dy)
    a = np.arctan2(dy, du) + 1.6 / (r + 0.2) + t * 2.8
    n = fbm(np.cos(a) * r * 6 + 10, np.sin(a) * r * 6 - t * 1.4)
    ball = np.clip(1 - r / R, 0, 1) ** 0.7 * (0.35 + 0.9 * n)
    tongue = fbm(U * 6, (Y - t * 2.4) * 4) * smooth(R * 1.1, 0, np.abs(du)) * smooth(R * 2.8, 0, dy) * (dy > 0)
    return np.maximum(ball, tongue * 0.9) * power + np.exp(-r * 14) * power


def fire_arrow(t, x0, x1, power):
    """flèche de feu : âme blanche, pointe en forme de flamme, flammes qui coulent vers l'arrière"""
    L = max(x1 - x0, 1e-3)
    hl = min(0.48, L * 0.35)                                     # longueur de la pointe
    d_shaft, _ = seg(U, Y, x0, 0.0, x1 - hl * 0.8, 0.0)
    core = np.exp(-d_shaft * 30)
    # pointe : fer de lance effilé (pointu devant, le plus large à 40 %, se resserre vers le corps)
    s = (x1 - U) / hl
    sc = np.clip(s, 0, 1)
    w = 0.18 * np.where(sc < 0.55, sc / 0.55, 1 - (sc - 0.55) / 0.45 * 0.85)
    d_head = np.where((s > 0) & (s < 1), np.abs(Y) - w, 9.0)
    inner = 1 - np.clip(-d_head / np.maximum(w, 1e-3), 0, 1)        # 0 au centre, 1 au bord
    head = np.where(d_head < 0, 1.0 - 0.45 * inner ** 1.5 * fbm(U * 18 - t * 9, Y * 18),
                    np.exp(-np.maximum(d_head, 0) * 45) * 0.55)
    # flammes le long du corps, qui s'épaississent et coulent vers l'arrière
    along = np.clip((x1 - U) / L, 0, 1)
    thick = 0.03 + 0.14 * along ** 1.3
    fl = fbm((U + t * 5) * 4.5, Y * 11 + t * 0.8)
    env = smooth(thick, thick * 0.2, np.abs(Y)) * smooth(x0 - 0.25, x0 + 0.05, U) * (U < x1 - hl * 0.5)
    flames = env * smooth(0.28, 0.72, fl)
    # langues de feu qui montent au-dessus
    lick = (fbm(U * 5 + 3, (Y - t * 3.2) * 4.5) * smooth(0.3, 0.02, Y) * (Y > 0) *
            np.exp(-d_shaft * 7) * smooth(x0 - 0.1, x0 + 0.2, U) * (U < x1 - 0.1))
    glow = np.exp(-np.minimum(d_shaft, np.maximum(d_head, 0)) * 10) * 0.28
    # les flammes sont plus chaudes près de l'âme de la flèche
    flames = smooth(0.15, 0.9, flames) * (0.45 + 0.6 * np.exp(-d_shaft * 14))
    return np.clip(np.maximum.reduce([core, head, flames, lick * 0.85, glow]) * power, 0, 1)


# ---------------------------------------------------------------------------
# Une image
# ---------------------------------------------------------------------------
def frame(t):
    heat = smooth(0.55, 0.95, fbm(U * 1.6, Y * 1.6 - t * 0.12)) * 0.07        # fond presque noir
    light = np.zeros_like(U)
    grow = float(smooth(*IGNITE, t))
    s = float(smooth(*STRETCH, t))

    # la flamme entre les paumes, puis la flèche qui s'étire
    if t < RELEASE:
        if grow * (1 - s) > 0.01:
            R = 0.05 + 0.26 * grow * (1 - s * 0.8)
            heat = np.maximum(heat, flame_ball(t, *CENTER, R, grow * (1 - s * 0.9)))
            rr = 0.9 * (1 - ((t * P_SP[:60] * 0.5 + P_PH[:60]) % 1))                 # quelques étincelles
            aa = P_ANG[:60] + (0.9 - rr) * 1.5
            dots(heat, CENTER[0] + rr * np.cos(aa) * 1.2, CENTER[1] + rr * np.sin(aa), 0.3 * grow * (1 - s))
        if s > 0:
            x0, x1 = mix(CENTER[0], NOCK_X, s), mix(CENTER[0], TIP_X, s)
            power = 0.6 + 0.4 * float(smooth(STRETCH[1], RELEASE, t))
            heat = np.maximum(heat, fire_arrow(t, x0, x1, power * s ** 0.5))
            dl, _ = seg(U, Y, x0, 0, x1, 0)
            light = np.maximum(light, np.exp(-dl * 3.2) * power * s)
        r = np.hypot(U - CENTER[0], Y - CENTER[1])
        light = np.maximum(light, np.exp(-r * 3.0) * grow * (1 - s))
    else:
        # décoché : la flèche file vers la droite en laissant une traînée
        k = t - RELEASE
        off = 6.0 * k + 6.0 * k * k
        x0, x1 = NOCK_X + off, TIP_X + off
        if x0 < 2.2:
            heat = np.maximum(heat, fire_arrow(t, x0, x1, 1.0))
        behind = np.clip(x0 - U, 0, None)
        trail = (np.exp(-np.abs(Y) * (22 + behind * 6)) * np.exp(-behind * 1.2) *
                 (0.4 + 0.8 * fbm((U - t * 8) * 3, Y * 14)) * (U < x0) * math.exp(-k * 2.2))
        heat = np.maximum(heat, trail)
        dl, _ = seg(U, Y, max(x0, -1.8), 0, min(x1, 1.9), 0)
        light = np.maximum(light, np.exp(-dl * 3.2) * math.exp(-k * 3))
        # lueur lointaine de l'impact, au bord droit
        far = float(smooth(0.35, 0.6, k)) * math.exp(-max(k - 0.6, 0) * 1.1)
        heat = np.maximum(heat, np.exp(-np.maximum(1.85 - U, 0) * 2.4) *
                          (0.4 + 0.5 * fbm(U * 3, Y * 3 - t)) * far * smooth(1.2, 0.0, np.abs(Y)))
        # cendres qui montent
        ey = ((P_PH + k * 0.1 * P_SP) % 1) * 2.2 - 1.1
        ex = P_X * 3.6 - 1.8 + 0.04 * np.sin(k * 2 + P_PH * 9)
        dots(heat, ex[:90], ey[:90], 0.25 * float(smooth(0.2, 1.0, k)))

    light = light + 0.10
    b = heat.copy()
    col = fire_color(heat * 0.95 + 0.05)
    back, front = hand_poses(t)
    hand(b, col, light, *back[:3], 1, back[3])
    hand(b, col, light, *front[:3], -1, front[3])
    over = heat > 0.55                          # le cœur du feu passe devant les doigts
    b[over] = np.maximum(b[over], heat[over])
    col[over] = fire_color(heat[over] * 0.95 + 0.05)

    fade = float(smooth(0, 0.5, t)) * (1 - float(smooth(LOOP - 0.8, LOOP, t)))
    return b * fade, col


def render(t, rng):
    b, col = frame(t)
    b = np.clip(b * VIG + (rng.random(b.shape) - 0.5) * 0.015, 0, 1)
    return (b * (len(RAMP) - 1)).astype(np.int32), col * (0.35 + 0.65 * np.sqrt(b))[..., None]


# ---------------------------------------------------------------------------
# Dessin rapide : chaque (caractère, couleur) est pré-calculé en petite tuile
# ---------------------------------------------------------------------------
QL = 8                                       # 8 niveaux par canal -> 512 couleurs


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
    glow = np.linspace(0, 1, len(RAMP), dtype=np.float32) * 0.18          # halo derrière les lettres
    mask = atlas.astype(np.float32) / 255
    tiles = (mask[:, None, :, :, None] + glow[:, None, None, None, None]) * pal[None, :, None, None, :]
    return np.minimum(tiles, 255).astype(np.uint8).reshape(-1, CELL_W, CELL_H, 3)


def compose(idx, col, tiles):
    q = np.clip(np.rint(col * ((QL - 1) / 255)), 0, QL - 1).astype(np.int32)
    key = idx * QL ** 3 + (q[..., 0] * QL + q[..., 1]) * QL + q[..., 2]
    return tiles[key.T].transpose(0, 2, 1, 3, 4).reshape(WIN_W, WIN_H, 3)


# ---------------------------------------------------------------------------
def run():
    try:
        import pygame
    except ImportError:
        print("pygame n'est pas installé :  pip install pygame numpy")
        sys.exit(1)
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.SCALED)
    pygame.display.set_caption("Fuga")
    tiles = build_tiles(build_atlas(pygame))
    clock, rng = pygame.time.Clock(), np.random.default_rng()
    t, paused = 0.0, False
    while True:
        dt = clock.tick(FPS) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
        if not paused:
            t = (t + min(dt, 0.05)) % LOOP
        pygame.surfarray.blit_array(screen, compose(*render(t, rng), tiles))
        pygame.display.flip()


if __name__ == "__main__":
    run()
