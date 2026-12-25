# CAFT Project Page

Static project page for:

https://linkerbot-org.github.io/CAFT/

## Preview

Serve the directory locally:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/`.

## Deploy to GitHub Pages

1. Publish this directory as `/CAFT/` in `linkerbot-org/linkerbot-org.github.io`.
2. In GitHub repository settings, open **Pages**.
3. Set **Source** to **Deploy from a branch**.
4. Select branch `main` and folder `/docs`.

The site has no build step and no external runtime dependencies.

## Project video

The homepage video is stored in:

```text
static/media/caft-intro-web.mp4
static/media/caft-intro-poster.webp
```

The MP4 is loaded with `preload="metadata"`, while the poster is preloaded for
the hero section.

Additional media:

- `task-sim-*.mp4`: six UniVTAC simulation task loops
- `task-real-pour-water.mp4`: physical O6 task loop
- `task-real-blind-grasp.mp4`: physical O6 blind-grasp task loop
- `hand-corner-mac-alpha.webp`: animated transparent hand loop compatible with
  Safari, Chrome, and Firefox for the top-left
  of the hero section, derived from the official
  [Linker Hand O30](https://www.linkerbot.cn/details/LinkerHandO30) product video

## Assets to replace after release

- Add the arXiv link to the Hero, navigation, and BibTeX entry.
- Add the model or weight link when the release URL is available.
- Update the BibTeX entry with the arXiv identifier.
