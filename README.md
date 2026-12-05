# Fuga in ASCII art

Sukuna's fire arrow (*Fuga*), rendered entirely in ASCII characters in a Python window.
Each frame of the anime scene is converted into about 15,000 colored characters, computed with numpy and drawn with pygame.

| File | What it does |
|---|---|
| `ascii_video.py` | Converts a video to ASCII art and plays it in a loop. The motion is exactly the one from the video. |
| `ascii_engine.py` | The rendering engine: character grid, colors, fast drawing in a window. |

## Installation

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Running

Put your video next to the script, named `fuga.mp4`, then:

```bash
python ascii_video.py
```

By default it plays three passages (in seconds): 9.0–10.3, 12.0–19.6 and 26.7–29.7.
For another video or other passages:

```bash
python ascii_video.py my_video.mp4                   # the whole video
python ascii_video.py my_video.mp4 9-10.3 26.7-29.7  # only these passages
```

The video is not included in the repository: it is footage from the anime and belongs to the studio.

### Controls

| Key | Action |
|---|---|
| `SPACE` | pause |
| `F` | fullscreen |
| `ESC` | quit |

## How it works

The screen is a grid of 212 × 72 cells of 6 × 10 pixels. For each frame:

1. **Brightness → character.** The brighter a cell, the denser its character, following the ramp ``" .'`^",:;Il!i><~+_-?][}{1)(|\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"``.
2. **Color.** Each character takes the color of its pixel, boosted so it stays visible on the black background.
3. **Outlines.** The anime's line art is detected with a Sobel filter and drawn with oriented characters `-  \  |  /`, which keeps the fingers and flames sharp.
4. **Clean-up.** The video player's buttons and logo are painted out (`cv2.inpaint`) before conversion.
5. **Fast drawing.** Every (character, color) pair is pre-drawn once as a small tile. A full frame is then just an assembly of tiles, which keeps 40 to 60 frames per second in Python.
