# Fuga en ASCII art

La flèche de feu de Sukuna (*Fuga*), rendue entièrement en caractères ASCII dans une fenêtre Python.
Chaque image contient environ 15 000 caractères colorés, calculés avec numpy et affichés avec pygame.

Le projet contient deux programmes :

| Fichier | Ce qu'il fait |
|---|---|
| `ascii_video.py` | Convertit une vidéo en ASCII art et la joue en boucle. Le mouvement est exactement celui de la vidéo. |
| `sukuna_fuga.py` | Une animation 100 % générée par le code : des mains font naître une flamme puis l'étirent en flèche de feu. C'est aussi le moteur de rendu utilisé par `ascii_video.py`. |

## Installation

Il faut Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
```

## Lancer

### La vidéo en ASCII

Place ta vidéo à côté du script sous le nom `fuga.mp4`, puis :

```bash
python ascii_video.py
```

Par défaut, il joue trois passages (en secondes) : 9,0–10,3, 12,0–19,6 et 26,7–29,7.
Pour une autre vidéo ou d'autres passages :

```bash
python ascii_video.py ma_video.mp4                 # toute la vidéo
python ascii_video.py ma_video.mp4 9-10.3 26.7-29.7  # seulement ces passages
```

La vidéo n'est pas incluse dans le dépôt : ce sont des images de l'animé, elles appartiennent au studio.

### L'animation générée par le code

```bash
python sukuna_fuga.py
```

### Touches

| Touche | Action |
|---|---|
| `ESPACE` | pause |
| `F` | plein écran |
| `ESC` | quitter |

## Comment ça marche

L'écran est une grille de 212 × 72 cases de 6 × 10 pixels. Pour chaque image :

1. **Luminosité → caractère.** Plus une case est claire, plus le caractère est dense, en suivant la rampe ``" .'`^",:;Il!i><~+_-?][}{1)(|\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"``.
2. **Couleur.** Chaque caractère prend la couleur du pixel, ravivée pour rester visible sur fond noir.
3. **Contours** (`ascii_video.py`). Le trait de l'animé est détecté avec un filtre de Sobel et dessiné avec des caractères orientés `-  \  |  /`, ce qui garde les doigts et les flammes bien nets.
4. **Affichage rapide.** Chaque couple (caractère, couleur) est pré-dessiné une fois pour toutes en petite tuile. Une image complète n'est alors qu'un assemblage de tuiles, ce qui permet de tenir 40 à 60 images par seconde en Python.

Dans `sukuna_fuga.py`, tout est procédural : le feu vient d'un bruit fractal (fbm), et les mains comme la flèche sont des formes géométriques (paume, phalanges, fer de lance) éclairées par la flamme.
