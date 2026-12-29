"""Presentation elements shared by the interactive maps."""

from base64 import b64encode
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from .data.catalog import TILE_SIZE

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCENE = ASSETS / "floodplain.jpg"


@lru_cache(maxsize=1)
def _banner_image() -> str:
    return b64encode(SCENE.read_bytes()).decode("ascii")


def show_header() -> None:
    st.html(ASSETS / "workspace.css")
    st.html(f"""
        <header class="rr-banner" style="background-image:
            linear-gradient(90deg, #102b27 0%, #102b27ed 26%, #102b27a1 49%, #102b2710 82%),
            url(data:image/jpeg;base64,{_banner_image()})">
            <div class="rr-brand"><i aria-hidden="true"></i>ReliefRoute</div>
            <h1>Road network <em>explorer</em></h1>
            <p>Extract roads from aerial imagery, inspect flood exposure and trace a route.</p>
            <div class="rr-reticle" aria-hidden="true"></div>
            <small>Illustrative aerial view</small>
        </header>
    """)


@lru_cache(maxsize=1)
def sample_scene() -> np.ndarray:
    with Image.open(SCENE) as scene:
        return np.array(scene.crop((scene.width - TILE_SIZE, 0, scene.width, TILE_SIZE)))


def map_legend(*entries: tuple[str, str]) -> None:
    """Render labeled swatches. Entries come from the fixed map palettes."""
    swatches = "".join(
        f'<span><i aria-hidden="true" style="background:{color}"></i>{label}</span>'
        for label, color in entries
    )
    st.html(f'<div class="rr-legend" role="group" aria-label="Map legend">{swatches}</div>')


def road_legend(flooded: bool) -> list[tuple[str, str]]:
    if flooded:
        return [("Road outside flood mask", "#00e646"), ("Road in flood mask", "#ff232d")]
    return [("Road", "#22e6dd")]
