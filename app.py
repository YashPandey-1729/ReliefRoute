"""Predict and export road masks for uploaded aerial images."""

import os
from collections import Counter
from functools import partial
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from zlib import compress, decompress

import numpy as np
import streamlit as st
from PIL import Image

from reliefroute.batch import export_folder_results, folder_output_names, folder_paths, match_folder_masks
from reliefroute.change import change_overlay, compare_road_masks
from reliefroute.data.catalog import TILE_SIZE
from reliefroute.demo import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_MB,
    decode_aerial_image,
    decode_reference_mask,
    decode_tile,
    encode_mask_png,
    highlight_proposed_connections,
    mask_filename,
    road_overlay,
    sample_pair,
)
from reliefroute.flood import decode_flood_mask, flood_overlay, match_flood_masks
from reliefroute.image_viewer import zoom_image
from reliefroute.route_view import show_route_planner
from reliefroute.tiling import ImageScale, resolve_image_scale
from reliefroute.workspace import map_legend, road_legend, sample_scene, show_header

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SELECTION = PROJECT_ROOT / "models" / "road" / "selection.json"
LOCAL_SELECTION = PROJECT_ROOT / "artifacts" / "road-model-selection.json"
IMAGE_TYPES = ["jpg", "jpeg", "png"]
SCALE_LABELS = {"auto": "Auto", "single": "One enlarged tile", "native": "Wider area"}


def app_setting(name: str, default: str = "") -> str:
    """Prefer ReliefRoute settings while honoring existing deployment overrides."""
    return os.environ.get(f"RELIEFROUTE_{name}", os.environ.get(f"AGAMOTTO_{name}", default))


@st.cache_resource(show_spinner=False)
def get_cached_predictor(report_path: Path, device: str):
    """Share the checkpoint across image scales. Each prediction chooses its own scale."""
    from reliefroute.inference import load_predictor

    return load_predictor(report_path, device=device)


def load_upload_predictor():
    default_report = LOCAL_SELECTION if LOCAL_SELECTION.is_file() else DEFAULT_SELECTION
    report_path = Path(app_setting("SELECTION", str(default_report))).resolve()
    try:
        with st.spinner("Loading road extraction model…"):
            return get_cached_predictor(report_path, app_setting("DEVICE", "auto"))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        st.error(f"Could not load the road extraction model. {exc}")
        return None


def show_preview(
    tile_name: str, image: np.ndarray, mask: np.ndarray, *, reference: bool = False,
    water: np.ndarray | None = None,
) -> None:
    with st.container(border=True, key="map-review"):
        st.subheader("Map review")
        road_mask = "Reference mask" if reference else "Road mask"
        layers = ["Road overlay", "Aerial image", road_mask]
        if water is not None:
            layers.append("Flood mask")
        layer = st.radio("Map layer", layers, horizontal=True, key="map-layers")
        canvas, details = st.columns([1.65, 1], gap="medium")
        png = encode_mask_png(mask)
        with canvas:
            if layer == "Road overlay":
                overlay = road_overlay(image, mask) if water is None else flood_overlay(image, mask, water)[0]
                zoom_image(overlay, layer, key="review-overlay")
                map_legend(*road_legend(water is not None))
            elif layer == "Aerial image":
                zoom_image(image, layer, key="review-aerial")
            else:
                binary = png if layer == road_mask else encode_mask_png(water)
                zoom_image(binary, layer, key="review-mask")
                map_legend(("Road" if layer == road_mask else "Flooded area", "#ffffff"), ("Background", "#000000"))
        with details:
            height, width = mask.shape
            st.markdown("**Image summary**")
            st.caption(f"{width:,} × {height:,} pixels")
            st.metric("Road coverage", f"{mask.mean():.2%}", help="Share of all image pixels marked as road.")
            if water is not None:
                total = np.count_nonzero(mask)
                usable = np.count_nonzero(mask & ~water) / total if total else None
                st.metric("Usable roads", "N/A" if usable is None else f"{usable:.2%}",
                          help="Share of predicted road pixels outside the supplied flood mask.")
            filename = mask_filename(tile_name)
            details.download_button(
                "Download road mask", png, file_name=filename, mime="image/png",
                icon=":material/download:", on_click="ignore", width="stretch",
            )
            st.caption("Binary PNG of the reference roads." if reference else
                       "Binary PNG of the original prediction, before gap repair.")


def clear_folder_exports() -> None:
    st.session_state.pop("folder_exports", None)


def clear_results() -> None:
    clear_folder_exports()
    st.session_state.pop("predictions", None)
    st.session_state.pop("image_scales", None)
    st.session_state.pop("gap_repair_inputs", None)
    st.session_state.pop("gap_repair_evidence", None)
    st.session_state.pop("gap_repair_preview", None)
    st.session_state["route-upload-version"] = st.session_state.get("route-upload-version", 0) + 1
    for key in list(st.session_state):
        if key.startswith("route-state:upload:"):
            del st.session_state[key]


def is_large_upload(tile) -> bool:
    """Read only the header. Extraction reports any invalid image alongside the other results."""
    try:
        with Image.open(BytesIO(tile.getvalue()), formats=("PNG", "JPEG")) as image:
            return max(image.size) > TILE_SIZE
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def predict_uploads(tiles, output_names: list[str], scale: ImageScale) -> None:
    clear_results()
    predictor = load_upload_predictor()
    if predictor is None:
        return

    names = [name.casefold() for name in output_names]
    occurrences = Counter(names)
    predictions, probability_maps, errors = {}, {}, []
    image_scales = {}
    progress = st.progress(0, text="Extracting roads…")
    for index, tile in enumerate(tiles):
        try:
            if occurrences[names[index]] > 1:
                raise ValueError("Use distinct filename stems so each mask has a unique filename.")
            image = decode_aerial_image(tile.getvalue())
            image_scales[index] = resolve_image_scale(image, scale)
            probabilities = predictor.predict_image_probabilities(image, scale=image_scales[index])
            predictions[index] = encode_mask_png(probabilities >= predictor.threshold)
            probability_maps[index] = compress(probabilities.tobytes(), level=1)
        except (ValueError, RuntimeError) as exc:
            errors.append((tile.name, str(exc)))
        progress.progress((index + 1) / len(tiles), text="Extracting roads…")
    progress.empty()
    st.session_state.image_scales = image_scales
    st.session_state.gap_repair_inputs = (probability_maps, predictor.threshold)
    st.session_state.predictions = (predictions, errors)


def show_gap_repairs(
    image: np.ndarray, mask: np.ndarray, compressed_probabilities: bytes, threshold: float,
    *, tile_index: int, scale: ImageScale, water: np.ndarray | None, has_uploaded_flood_masks: bool,
) -> np.ndarray | None:
    """Preview the accepted additions and return their mask for routing."""
    if has_uploaded_flood_masks and water is None:
        st.info("Gap repair requires a valid matching flood mask for this tile.")
        return
    if water is None:
        st.caption("Upload a flood mask to check proposed connections for water.")

    probabilities = np.frombuffer(decompress(compressed_probabilities), dtype=np.float32).reshape(mask.shape)
    from reliefroute.repair_extended import repair_evidence, repair_extended

    with st.spinner("Looking for missing road connections…"):
        cached = st.session_state.get("gap_repair_evidence")
        if cached is None or cached[0] != tile_index:
            predictor = load_upload_predictor()
            if predictor is None:
                return
            try:
                predict_view = partial(predictor.predict_image_probabilities, scale=scale)
                evidence = repair_evidence(image, probabilities, predict_view)
            except (ValueError, RuntimeError) as exc:
                st.error(f"Could not check the alternate views. {exc}")
                return
            st.session_state.gap_repair_evidence = (tile_index, evidence)
        else:
            _, evidence = cached
        preview = st.session_state.get("gap_repair_preview")
        if preview is not None and preview[0] == tile_index and np.array_equal(preview[1], water):
            _, _, result, blocked = preview
        else:
            result = repair_extended(mask, probabilities, image, evidence=evidence, water=water, threshold=threshold)
            blocked = 0
            if water is not None:
                from scipy.ndimage import maximum_filter

                unmasked = repair_extended(mask, probabilities, image, evidence=evidence, threshold=threshold)
                flood_buffer = maximum_filter(water, size=3)
                blocked = sum(flood_buffer[tuple(np.asarray(bridge.pixels).T)].any() for bridge in unmasked.bridges)
            st.session_state.gap_repair_preview = (tile_index, water, result, blocked)
        if blocked:
            noun = "proposal" if blocked == 1 else "proposals"
            st.caption(f"Flood screening excluded {blocked} {noun} through water or its one-pixel buffer.")
    with st.expander("Advanced divider comparison"):
        if st.toggle("Compare divider checks", help="Compare earlier and refined checks at divided roads."):
            show_divider_comparison(image, mask, probabilities, threshold, water=water)
    if not result.bridges:
        st.caption("No supported gaps found.")
        return

    if water is None:
        original_overlay = road_overlay(image, mask)
    else:
        original_overlay, usable = flood_overlay(image, mask, water)
        flooded_background = water & ~mask
        original_overlay[flooded_background] = 0.65 * image[flooded_background] + 0.35 * np.array([62, 139, 224])
        if usable is not None:
            st.caption(f"{1 - usable:.1%} of predicted road pixels overlap the flood mask.")
        st.caption("Blue shows the flood area. Green and red mark predicted roads outside and inside it.")

    count = len(result.bridges)
    st.caption(f"{count} proposed {'connection' if count == 1 else 'connections'}")
    bridges = sorted(result.bridges, key=lambda bridge: (-len(bridge.pixels), bridge.start, bridge.end))
    selected = st.selectbox(
        "Inspect a proposed connection", range(count),
        format_func=lambda index: f"Connection {index + 1} · {len(bridges[index].pixels)} added "
        f"{'pixel' if len(bridges[index].pixels) == 1 else 'pixels'}",
        key=f"gap-connection:{tile_index}",
    )
    bridge = bridges[selected]
    crop = tuple(
        slice(max(0, min(axis) - 22), min(size, max(axis) + 23))
        for axis, size in zip(zip(bridge.start, bridge.end, *bridge.pixels), mask.shape)
    )
    before, after = st.columns(2)
    before.caption("Before gap repair")
    with before:
        zoom_image(original_overlay[crop], "Before gap repair", key="repair-before")
    after.caption("After gap repair · Orange marks proposed connections")
    with after:
        zoom_image(highlight_proposed_connections(
            original_overlay[crop], result.added[crop], radius=1, water=None if water is None else water[crop],
        ), "After gap repair", key="repair-after")

    with st.expander("Full tile before and after"):
        before, after = st.columns(2)
        with before:
            zoom_image(original_overlay, "Full tile before repair", key="repair-tile-before")
        with after:
            zoom_image(highlight_proposed_connections(original_overlay, result.added, water=water),
                       "Full tile after repair", key="repair-tile-after")
    return result.added


def show_divider_comparison(image, mask, probabilities, threshold, *, water=None) -> None:
    try:
        from reliefroute.repair_experimental import repair_variant
    except ImportError:
        st.error("Install the app dependencies to compare the divider checks.")
        return

    earlier = repair_variant(mask, probabilities, water=water, threshold=threshold, image=image, variant="guarded-opening")
    refined = repair_variant(
        mask, probabilities, water=water, threshold=threshold, image=image, variant="guarded-opening-refined",
    )
    kept = set(refined.bridges)
    blocked = [bridge for bridge in earlier.bridges if bridge not in kept]
    crop = np.s_[:, :]
    if blocked:
        rows, columns = zip(blocked[0].start, blocked[0].end, *blocked[0].pixels)
        crop = np.s_[max(0, min(rows) - 30):max(rows) + 31, max(0, min(columns) - 30):max(columns) + 31]
    count = len(blocked)
    if count:
        st.success(f"The refined check blocked {count} proposed {'join' if count == 1 else 'joins'}.")
        st.caption("Orange highlights proposed connections. The previews zoom in on the first blocked join.")
    else:
        st.caption("Both checks proposed the same joins. Orange highlights proposed connections.")
    for column, (title, result) in zip(st.columns(2), (("Earlier opening check", earlier), ("Refined divider check", refined))):
        overlay = road_overlay(image[crop], mask[crop])
        column.metric(title, len(result.bridges))
        with column:
            zoom_image(highlight_proposed_connections(
                overlay, result.added[crop], radius=1 if blocked else 2, water=None if water is None else water[crop],
            ), title, key=f"divider-{title}")


def show_local_divider_demo() -> None:
    from reliefroute.data.catalog import resolve_data_root

    st.title("ReliefRoute divider check")
    st.caption("Live inference on divider regression example tile_0460.")
    try:
        path = resolve_data_root(PROJECT_ROOT / "ML-M1_road_tiles") / "images" / "tile_0460.jpg"
        image = decode_tile(path.read_bytes())
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the local demonstration tile. {exc}")
        return
    predictor = load_upload_predictor()
    if predictor is not None:
        with st.spinner("Running the trained model and comparing repairs…"):
            probabilities = predictor.predict_image_probabilities(image)
            show_divider_comparison(image, probabilities >= predictor.threshold, probabilities, predictor.threshold)
    st.button("Back to image uploads", on_click=st.query_params.clear)


def upload_controls(directory: bool, *, stacked: bool = False):
    st.subheader("Process an image folder" if directory else "Add aerial imagery")
    st.caption("Choose the aerial folder and, if available, its matching flood-mask folder." if directory else
               "Choose one or more RGB images. Add a flood mask to exclude water when planning a route.")
    aerial_upload, flood_upload = (st.container(), st.container()) if stacked else st.columns(2)
    multiple = "directory" if directory else True
    aerial_help = "RGB JPG or PNG. " if directory else "RGB JPG or PNG with distinct filename stems. "
    tiles = aerial_upload.file_uploader(
        "Aerial image folder" if directory else "Aerial images",
        type=IMAGE_TYPES, accept_multiple_files=multiple, max_upload_size=MAX_UPLOAD_MB,
        key="aerial_folder" if directory else "aerial_tiles", on_change=clear_results,
        help=(f"{aerial_help}Up to {MAX_IMAGE_SIDE:,} pixels per side "
              f"and {MAX_IMAGE_PIXELS:,} pixels total per image."),
    )
    floods = flood_upload.file_uploader(
        "Flood mask folder (optional)" if directory else "Flood masks (optional)",
        type=IMAGE_TYPES if directory else ["png"], accept_multiple_files=multiple, max_upload_size=MAX_UPLOAD_MB,
        key="flood_folder" if directory else "flood_masks", on_change=clear_folder_exports if directory else None,
        help=("White pixels mark water. For test_001.jpg, use test_001_flood.png in the same relative "
              "subfolder and with the same dimensions."
              if directory else "White pixels mark water. Match the image dimensions and filename stem, "
              "for example tile_001_flood.png."),
    )
    flood_upload.caption("Match the image dimensions. Name each mask `<image>_flood.png` and mark water in white.")
    aerial_upload.caption(f"RGB JPG or PNG · Up to {MAX_IMAGE_SIDE:,} px per side")
    return tiles, floods


def open_sample() -> None:
    clear_results()
    st.session_state.workflow = "Built-in sample"


def show_uploads(*, directory: bool = False) -> None:
    show_example = not directory and not st.session_state.get("aerial_tiles")
    if show_example:
        inputs, example = st.columns([1.45, 1], gap="medium")
        panel = inputs.container(border=True, key="panel")
    else:
        panel = st.container(border=True, key="panel")
    with panel:
        tiles, floods = upload_controls(directory, stacked=show_example)
    tile_names = [tile.name for tile in tiles]
    flood_names = [flood.name for flood in floods]
    if directory:
        try:
            tile_names = folder_paths(tile_names)
            flood_names = folder_paths(flood_names)
            matches, unmatched = match_folder_masks(tile_names, flood_names)
        except ValueError as exc:
            st.error(str(exc))
            return
        output_names = folder_output_names(tile_names)
        warnings = [f"Flood mask '{name}' is unpaired." for name in unmatched]
    else:
        output_names = [mask_filename(name) for name in tile_names]
        matches, warnings = match_flood_masks(tile_names, flood_names)

    scale = "auto"
    if any(is_large_upload(tile) for tile in tiles):
        scale = panel.radio(
            "Large image scale", list(SCALE_LABELS), format_func=SCALE_LABELS.get, horizontal=True,
            on_change=clear_results,
            help=("Auto checks each image for enlargement. Choose One enlarged tile if the image shows "
                  "the same area as a 512 × 512 tile at higher resolution. Choose Wider area to stitch "
                  "overlapping tiles at the original pixel scale. Images up to 512 × 512 use their original scale."),
        )
    for warning in warnings:
        panel.warning(warning)
    if tiles:
        tile_count = len(tiles)
        status = f"{tile_count} {'image' if tile_count == 1 else 'images'} selected"
        if floods:
            status += f" · {len(matches)} of {tile_count} paired with a flood mask"
        panel.caption(status)
    with panel.container(horizontal=True):
        label = "Process all images" if directory else "Extract roads"
        run = st.button(label, type="primary", disabled=not tiles, icon=":material/play_arrow:")
        if directory and not tiles:
            st.button("Try built-in sample", on_click=open_sample, icon=":material/landscape:")
    if show_example:
        with example.container(border=True, key="sample-intro"):
            st.subheader("Explore a sample")
            zoom_image(sample_scene(), "Floodplain sample", key="intro-sample")
            st.caption("Inspect this illustrative floodplain, then run the trained model to map its roads.")
            st.button("Try built-in sample", on_click=open_sample, icon=":material/arrow_forward:", width="stretch")
    if run:
        predict_uploads(tiles, output_names, scale)
    if not tiles or "predictions" not in st.session_state:
        return

    predictions, errors = st.session_state.predictions
    for name, error in errors:
        st.error(f"{name}: {error}")
    if not predictions:
        return

    flood_errors = {}
    if directory:
        if "folder_exports" not in st.session_state:
            with st.spinner("Preparing output images…"):
                st.session_state.folder_exports = export_folder_results(tiles, floods, output_names, predictions, matches)
        archive, flood_errors = st.session_state.folder_exports
        for index, error in flood_errors.items():
            st.error(f"{tile_names[index]}: {error} Only the binary road mask was exported for this image.")
        st.download_button(
            "Download all output images", archive, file_name="reliefroute_results.zip",
            mime="application/zip", on_click="ignore",
        )

    index = st.selectbox("Image to inspect", list(predictions), format_func=lambda i: tile_names[i])
    tile = tiles[index]
    image = decode_aerial_image(tile.getvalue())
    height, width = image.shape[:2]
    expected_size = (width, height)
    selected_scale = st.session_state.get("image_scales", {}).get(index, "native")
    if max(width, height) > TILE_SIZE:
        st.caption(f"{width} × {height} pixels · {SCALE_LABELS[selected_scale]}")
    roads = decode_reference_mask(predictions[index], expected_size=expected_size)
    water = None
    invalid_flood = index in flood_errors
    if index in matches and not invalid_flood:
        flood = floods[matches[index]]
        try:
            water = decode_flood_mask(flood.getvalue(), expected_size=expected_size, allow_jpeg=directory)
        except ValueError as exc:
            invalid_flood = True
            st.error(f"{flood.name}: {exc}")
    if directory and index not in matches:
        st.caption("No matching flood mask. Treating this image as dry.")
    elif not directory and floods and index not in matches:
        st.caption("No flood mask matched this tile.")
    show_prediction(
        image, roads, output_names[index], index, selected_scale, water=water, invalid_flood=invalid_flood,
        has_uploaded_flood_masks=invalid_flood if directory else bool(floods),
    )

    if not directory and len(predictions) > 1:
        archive = BytesIO()
        with ZipFile(archive, "w") as masks:
            for index, png in predictions.items():
                masks.writestr(output_names[index], png)
        st.download_button(
            "Download all masks", archive.getvalue(), file_name="road_masks.zip",
            mime="application/zip", on_click="ignore",
        )


def show_prediction(image, roads, name, index, scale, *, water=None, invalid_flood=False,
                    has_uploaded_flood_masks=False) -> None:
    show_preview(name, image, roads, water=water)
    repair_added = None
    with st.container(border=True, key="repair-panel"):
        if st.checkbox("Preview gap repair", help="Include proposed road connections when planning a route."):
            probability_maps, threshold = st.session_state.gap_repair_inputs
            repair_added = show_gap_repairs(
                image, roads, probability_maps[index], threshold, tile_index=index, scale=scale,
                water=water, has_uploaded_flood_masks=has_uploaded_flood_masks,
            )
        else:
            st.caption("Inspect breaks in the road network and include proposed connections in routing.")
    with st.container(border=True, key="route-panel"):
        if invalid_flood:
            st.info("Replace the mismatched flood mask to enable route planning for this image.")
        else:
            version = st.session_state.get("route-upload-version", 0)
            show_route_planner(image, roads, water, key=f"upload:{version}:{index}", repair_added=repair_added)


def show_sample() -> None:
    st.subheader("Explore a sample")
    example = st.radio("Example", ["Trained model", "Reference network"], horizontal=True, on_change=clear_results)
    if example == "Reference network":
        st.caption("Practice selecting route endpoints on a synthetic image with a known road mask.")
        image, roads = sample_pair()
        show_preview("sample.jpg", image, roads, reference=True)
        with st.container(border=True, key="route-panel"):
            show_route_planner(image, roads, None, key="sample")
        return

    st.caption("The trained model analyzes a 512 × 512 crop of the illustrated floodplain above.")
    image = sample_scene()
    if "predictions" not in st.session_state:
        sample = BytesIO()
        Image.fromarray(image).save(sample, format="PNG")
        sample.name = "floodplain.png"
        predict_uploads([sample], [sample.name], "native")
    if "predictions" in st.session_state:
        predictions, errors = st.session_state.predictions
        if errors:
            st.error(errors[0][1])
        else:
            roads = decode_reference_mask(predictions[0])
            show_prediction(image, roads, "floodplain.png", 0, "native")


def clear_road_comparison() -> None:
    st.session_state.pop("road_comparison", None)


def predict_photo_pair(before_photo, after_photo) -> None:
    clear_road_comparison()
    images = []
    for photo, label in ((before_photo, "Before photo"), (after_photo, "After photo")):
        try:
            images.append(decode_tile(photo.getvalue()))
        except ValueError as exc:
            st.error(f"{label}: {exc}")
            return
    predictor = load_upload_predictor()
    if predictor is None:
        return
    before, after = images
    try:
        with st.spinner("Predicting roads in both photos…"):
            before_mask = predictor.predict(before)
            after_mask = predictor.predict(after)
    except (ValueError, RuntimeError) as exc:
        st.error(f"Could not compare the photos. {exc}")
        return
    st.session_state.road_comparison = (before, after, before_mask, after_mask)


def show_before_after() -> None:
    panel = st.container(border=True, key="panel")
    panel.subheader("Compare two captures")
    panel.caption(f"Use two aligned {TILE_SIZE} × {TILE_SIZE} RGB photos of the same area and crop.")
    uploads = panel.columns(2)
    before_photo = uploads[0].file_uploader(
        "Before photo", type=["jpg", "jpeg", "png"], max_upload_size=4,
        key="before_photo", on_change=clear_road_comparison,
    )
    after_photo = uploads[1].file_uploader(
        "After photo", type=["jpg", "jpeg", "png"], max_upload_size=4,
        key="after_photo", on_change=clear_road_comparison,
    )
    pair_ready = before_photo is not None and after_photo is not None
    if panel.button("Compare road masks", type="primary", disabled=not pair_ready, icon=":material/compare:"):
        predict_photo_pair(before_photo, after_photo)
    if not pair_ready or "road_comparison" not in st.session_state:
        return

    before, after, before_mask, after_mask = st.session_state.road_comparison
    change = compare_road_masks(before_mask, after_mask)
    review = st.container(border=True, key="map-review")
    review.subheader("Road changes")
    map_view, change_view = review.columns([1.65, 1])
    with map_view:
        zoom_image(change_overlay(after, change), "Changes over the later image", key="change-overlay")
        map_legend(("Missing in later image", "#ff3030"), ("Newly detected", "#22e6dd"))
    change_view.metric(
        "Potentially affected roads", "N/A" if change.lost_fraction is None else f"{change.lost_fraction:.2%}",
        help="Share of road pixels detected before that are missing after. N/A means no roads were detected before.",
    )
    stem = Path(mask_filename(after_photo.name)).stem
    change_view.download_button(
        "Download road-loss mask", encode_mask_png(change.lost), file_name=f"{stem}_road_loss.png",
        mime="image/png", on_click="ignore",
    )
    with review.expander("Compare original images and road masks"):
        before_view, after_view = st.columns(2)
        for column, title, photo, mask in ((before_view, "Before", before, before_mask),
                                            (after_view, "After", after, after_mask)):
            with column:
                st.caption(title)
                zoom_image(photo, f"{title} aerial image", key=f"change-photo-{title}")
                st.caption(f"{title} road mask")
                zoom_image(encode_mask_png(mask), f"{title} road mask", key=f"change-mask-{title}")


def main() -> None:
    st.set_page_config(page_title="ReliefRoute | Road mapping", page_icon=":material/route:", layout="wide")
    if app_setting("LOCAL_DEMO") == "1" and st.query_params.get("demo") == "divider":
        show_local_divider_demo()
        return
    show_header()
    icons = {"Upload images": "add_photo_alternate", "Upload folders": "folder_open",
             "Built-in sample": "landscape", "Before / after": "compare"}
    source = st.radio(
        "Image source", ["Upload images", "Upload folders", "Built-in sample", "Before / after"],
        horizontal=True, key="workflow", on_change=clear_results, label_visibility="collapsed", width="stretch",
        format_func=lambda mode: f":material/{icons[mode]}: {mode}",
    )
    if source == "Built-in sample":
        show_sample()
    elif source == "Before / after":
        show_before_after()
    else:
        show_uploads(directory=source == "Upload folders")


if __name__ == "__main__":
    main()
