"""Full-resolution image inspection with optional route-point selection."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "inspector"
_viewer = st.components.v2.component(
    "reliefroute_image_inspector",
    html=(_ASSETS / "viewer.html").read_text(encoding="utf-8"),
    css=(_ASSETS / "viewer.css").read_text(encoding="utf-8"),
    js=(_ASSETS / "viewer.js").read_text(encoding="utf-8"),
)


def zoom_image(
    image: np.ndarray | Image.Image | bytes, title: str, *, key: str, point_label: str | None = None,
) -> dict | None:
    """Send one image to the browser. Only an explicit route selection triggers a rerun."""
    if isinstance(image, bytes):
        # The app passes already encoded, lossless binary masks here.
        payload, mime = image, "image/png"
    else:
        picture = image if isinstance(image, Image.Image) else Image.fromarray(image)
        buffer = BytesIO()
        if min(picture.size) < 160:
            picture.save(buffer, format="PNG")
            mime = "image/png"
        else:
            picture.save(buffer, format="JPEG", quality=93, subsampling=0)
            mime = "image/jpeg"
        payload = buffer.getvalue()
    result = _viewer(
        key=key, data={
            "src": f"data:{mime};base64,{b64encode(payload).decode('ascii')}",
            "title": title, "pixelated": isinstance(image, bytes), "pointLabel": point_label,
        },
        **({"on_point_change": lambda: None} if point_label else {}),
    )
    return result.point if point_label else None
