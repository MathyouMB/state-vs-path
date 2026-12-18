"""Turn the README's SVG images into a GIF and PNGs, which every GitHub client shows.

    uv run python scripts/readme_hero.py        # first: assets/state-vs-path.svg and -still.svg
    uv run python scripts/readme_hero_gif.py    # then: state-vs-path.gif, -still.png and logo.png

The README shows these, because the GitHub mobile app does not show SVG images. Each frame is the
SVG paused at one moment of its loop and screenshotted by headless Chrome; ffmpeg joins them.
Needs Google Chrome and ffmpeg.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
FRAMES_PER_SECOND = 12
BACKGROUND = "#0b1a12"  # the figure's own, so its rounded corners vanish on any page
STILL_SCALE = 1.6  # the still is sharper than the GIF, whose size grows with every pixel
LOGO_SIZE, LOGO_SCALE = 128, 2
PALETTE = (
    "split[frames][copy];[copy]palettegen=max_colors=128:stats_mode=diff[palette];"
    "[frames][palette]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
)


def found(pattern: str, text: str) -> str:
    """The first group of ``pattern`` in ``text``."""

    match = re.search(pattern, text)
    if match is None:
        raise SystemExit(f"not in the SVG: {pattern}")

    return match.group(1)


def screenshot(
    page: Path, png: Path, size: tuple[int, int], scale: float = 1.0, transparent: bool = False
) -> None:
    """A screenshot of ``page`` at ``size`` CSS pixels, with no background if ``transparent``."""

    width, height = size
    command = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--allow-file-access-from-files",
        f"--user-data-dir={page.with_suffix('')}-profile",
        f"--window-size={width},{height}",
        f"--force-device-scale-factor={scale}",
        f"--screenshot={png}",
        str(page),
    ]
    if transparent:
        command.insert(1, "--default-background-color=00000000")

    subprocess.run(command, check=True, capture_output=True)


def page(body: str, background: str = BACKGROUND) -> str:
    return f'<html><body style="margin:0;background:{background}">{body}</body></html>'


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the README's images as a GIF and PNGs.")
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()

    svg = (args.assets / "state-vs-path.svg").read_text(encoding="utf-8")
    size = int(found(r'viewBox="0 0 (\d+) \d+"', svg)), int(found(r'viewBox="0 0 \d+ (\d+)"', svg))
    loop = float(found(r"animation:\S+ ([\d.]+)s linear infinite", svg))

    with tempfile.TemporaryDirectory() as folder:
        frames = Path(folder)

        jobs = []
        for index in range(round(loop * FRAMES_PER_SECOND)):
            seconds = index / FRAMES_PER_SECOND
            paused = "*{animation-play-state:paused!important;"
            paused += f"animation-delay:-{seconds:.4f}s!important}}"
            html = frames / f"frame{index:04d}.html"
            html.write_text(page(svg.replace("<style>", f"<style>{paused}", 1)), encoding="utf-8")
            jobs.append(html)

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(lambda html: screenshot(html, html.with_suffix(".png"), size), jobs))

        gif = args.assets / "state-vs-path.gif"
        frame_pattern = str(frames / "frame%04d.png")
        encode = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FRAMES_PER_SECOND)]
        encode += ["-i", frame_pattern, "-vf", PALETTE, "-loop", "0", str(gif)]
        subprocess.run(encode, check=True)

        width, height = size
        still_svg = (args.assets / "state-vs-path-still.svg").resolve()
        still = frames / "still.html"
        still.write_text(page(f'<img src="{still_svg}" width="{width}" height="{height}">'))
        screenshot(still, args.assets / "state-vs-path-still.png", size, STILL_SCALE)

        logo = frames / "logo.html"
        logo_svg = (args.assets / "logo.svg").resolve()
        logo_img = f'<img src="{logo_svg}" width="{LOGO_SIZE}" height="{LOGO_SIZE}">'
        logo.write_text(page(logo_img, background="transparent"))
        logo_size = LOGO_SIZE, LOGO_SIZE
        screenshot(logo, args.assets / "logo.png", logo_size, LOGO_SCALE, transparent=True)

    print(f"{len(jobs)} frames drawn into {gif}")


if __name__ == "__main__":
    main()
