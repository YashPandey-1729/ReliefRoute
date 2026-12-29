"""Click to plan a route on the Streamlit road overlay."""

from math import isfinite

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

from .demo import highlight_proposed_connections, road_overlay
from .flood import flood_overlay
from .image_viewer import zoom_image
from .workspace import map_legend, road_legend


@st.cache_data(show_spinner=False, max_entries=32)
def _route_graph(roads: np.ndarray, water: np.ndarray | None):
    from .routing import build_road_graph

    return build_road_graph(roads, water)


def _draw_route(overlay, selected, route):
    canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    stroke = max(1, round(max(canvas.size) / 960))
    if route is not None and len(route.points) > 1:
        draw.line(route.points, fill="#f8fafc", width=6 * stroke, joint="curve")
        draw.line(route.points, fill="#2356db", width=3 * stroke, joint="curve")
    points = (route.start, route.end) if route is not None else selected
    radius = min(9 * stroke, (min(canvas.size) - 1) // 2)
    for (x, y), label in zip(points, ("S", "E")):
        cx = min(canvas.width - radius - 1, max(radius, x))
        cy = min(canvas.height - radius - 1, max(radius, y))
        if (cx, cy) != (x, y):
            draw.line(((x, y), (cx, cy)), fill="white", width=2)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill="#17335f", outline="white", width=2)
        if radius >= 6:
            draw.text((cx, cy), label, fill="white", anchor="mm", font_size=10 * stroke)
    return canvas


def _native_point(click: dict, shape: tuple[int, int]) -> tuple[int, int]:
    """Map a browser click to the full-size road graph, including scaled previews."""
    height, width = shape
    x = min(width - 1, max(0, int(click["x"] * width / click["width"])))
    y = min(height - 1, max(0, int(click["y"] * height / click["height"])))
    return x, y


def _coordinate_entry(key, state, shape) -> None:
    height, width = shape
    with st.expander("Enter pixel coordinates"):
        st.caption(f"Measure from the top-left corner. X runs from 0 to {width - 1}, Y from 0 to {height - 1}.")
        with st.form(f"endpoints:{key}:{state['version']}"):
            entries = []
            for index, label in enumerate(("Start (x, y)", "Destination (x, y)")):
                current = state["points"][index] if index < len(state["points"]) else None
                value = f"{current[0]}, {current[1]}" if current is not None else ""
                entries.append(st.text_input(label, value=value, placeholder="x, y", max_chars=32))
            if st.form_submit_button("Use these points"):
                points = []
                for entry in entries:
                    try:
                        x, y = (int(part.strip()) for part in entry.split(","))
                    except ValueError:
                        st.warning("Enter two whole numbers separated by a comma for each point.")
                        return
                    if not (0 <= x < width and 0 <= y < height):
                        st.warning("Both points must be inside the image. Check the coordinate ranges above.")
                        return
                    points.append((x, y))
                state.update(points=points, click=None, version=state["version"] + 1)
                st.rerun()


def show_route_planner(
    image: np.ndarray, roads: np.ndarray, water: np.ndarray | None,
    *, key: str, repair_added: np.ndarray | None = None,
) -> None:
    if not st.checkbox("Plan a route", key=f"route-toggle:{key}"):
        st.caption("Select two points on the map to measure a connected road route.")
        return
    try:
        from .routing import find_route
    except ImportError:
        st.error("Install the routing dependencies from requirements-demo.txt to use the route planner.")
        return

    route_roads = roads if repair_added is None else roads | repair_added
    graph = _route_graph(route_roads, water)
    if not graph.centerline.any():
        st.info("No usable roads were found in this image.")
        return
    map_column, controls = st.columns([1.65, 1], gap="medium")
    controls.markdown("**Route settings**")
    meters_per_pixel = controls.number_input(
        "Meters per pixel", min_value=0.0, value=None, step=0.01, format="%.6g",
        placeholder="Optional", key=f"route-scale:{key}",
        help="Enter the ground resolution of the uploaded image. Leave this blank to measure in pixels.",
    )
    if meters_per_pixel is not None and (meters_per_pixel <= 0 or not isfinite(meters_per_pixel)):
        controls.warning("Meters per pixel must be a positive number.")
        meters_per_pixel = None

    state_key = f"route-state:{key}"
    state = st.session_state.setdefault(state_key, {"points": [], "click": None, "version": 0})
    controls.caption("Leave the scale blank for pixels. Use the image’s ground resolution for meters and kilometers.")
    with controls.container(horizontal=True):
        if st.button("Undo last point", key=f"route-undo:{key}", disabled=not state["points"]):
            state.update(points=state["points"][:-1], click=None, version=state["version"] + 1)
        if st.button("Clear route points", key=f"route-clear:{key}", disabled=not state["points"]):
            state.update(points=[], click=None, version=state["version"] + 1)
    points = state["points"]
    prompt = ("Click near a road to set the start point." if not points else
              "Click near a road to set the destination." if len(points) == 1 else
              "Click again to choose a new start point.")
    controls.caption("Flooded pixels are excluded using the supplied mask." if water is not None else
                     "Flood exposure is unknown for this image.")
    map_column.markdown(f"**{prompt}**")

    route = None
    if len(points) == 2:
        try:
            route = find_route(graph, *points)
        except ValueError as exc:
            controls.warning(str(exc))
        else:
            meters = None if meters_per_pixel is None else route.length * meters_per_pixel
            if meters is not None and not isfinite(meters):
                controls.warning("The converted distance is too large. Check the image scale.")
                meters = None
            if meters is None:
                controls.metric("Route length", f"{route.length:.1f} px")
            else:
                controls.metric("Route length", f"{meters:,.5g} m")
                controls.metric("Route length in kilometers", f"{meters / 1000:,.5g} km")
            if repair_added is not None and any(repair_added[y, x] for x, y in route.points):
                controls.caption("This route uses a proposed connection.")
    endpoints = (route.start, route.end) if route is not None else points
    for name, point in zip(("S · Start", "E · Destination"), endpoints):
        controls.caption(f"{name} ({point[0]}, {point[1]})")
    with controls:
        _coordinate_entry(key, state, roads.shape)
    overlay = road_overlay(image, roads) if water is None else flood_overlay(image, roads, water)[0]
    legend = road_legend(water is not None)
    if repair_added is not None:
        overlay = highlight_proposed_connections(overlay, repair_added, water=water)
        legend.append(("Proposed connection", "#b13c00"))
    if route is not None:
        legend.append(("Selected route", "#2356db"))
    with map_column:
        click = zoom_image(_draw_route(overlay, points, route), "Route map",
                           key=f"route-image:{key}:{state['version']}",
                           point_label="Set destination" if len(points) == 1 else "Set start point")
        map_legend(*legend)
    if click is None or click == state["click"] or click["width"] <= 0 or click["height"] <= 0:
        return
    point = _native_point(click, roads.shape)
    state.update(points=[*points, point] if len(points) < 2 else [point], click=click)
    st.rerun()
