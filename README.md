# ReliefRoute

ReliefRoute turns aerial and satellite images into interactive road maps for disaster relief planning. Compare images taken before and after a disaster, highlight roads that overlap a flood mask, and check whether two points remain connected when you exclude flooded areas.

**[Try the live demo on Streamlit](https://reliefroute-app.streamlit.app/)** and select **Try built-in sample** to run the trained model in your browser.

![Illustrated aerial view of a village, farmland and a bridge across a winding river](assets/floodplain.jpg)

*The built-in sample uses a 512 × 512 crop from the right side of this AI-generated illustration.*

## Try it without an upload

- Choose **Built-in sample → Trained model** to run the model on the floodplain above. Switch between the aerial image, road overlay and binary mask, then download the prediction.
- Choose **Built-in sample → Reference network** to try routing on a synthetic map. Enable **Plan a route** and open **Enter pixel coordinates**. Set the start to `85, 219` and the destination to `420, 235`. Select **Use these points** to see a route about **358 pixels** long.

## What the model does

ReliefRoute uses a **U-Net with an ImageNet-pretrained MobileNetV3-Large encoder** to estimate the probability that each pixel belongs to a road. The encoder recognizes patterns at different scales. The decoder combines those patterns with fine image details to trace narrow roads and intersections.

The [bundled model](models/road/mobilenet-v3-large.pt) runs offline on a CPU or CUDA GPU. ReliefRoute applies a **0.25 probability threshold** to produce a binary mask at the original image dimensions. White (`255`) marks roads and black (`0`) marks background. **Road coverage** is the percentage of the image marked as road.

ReliefRoute uses that mask in three ways. It checks for overlap with a flood mask you supply, compares predictions across dates, and builds a road network for routing.

## Explore the map

### Extract and inspect roads

Choose **Upload images**, add one or more RGB JPG or PNG files with distinct names, and select **Extract roads**. In **Map review**, switch between the original image, the cyan road overlay, the binary road mask and any supplied flood mask.

Hover for a **3×** lens or select **Enlarge** for **1× to 8×** zoom. Drag to pan, use the overview to jump to another area, or move the crosshair one pixel at a time with the arrow keys.

### Choose a scale for large images

When either side exceeds 512 pixels, **Auto** estimates the scale for each image and shows its choice. If you know how the image was made, you can select the mode yourself.

| Image | Scale setting | How ReliefRoute processes it |
| --- | --- | --- |
| A 512 × 512 scene enlarged to 1024 × 1024 | **One enlarged tile** | Fits the scene into one tile without stretching it, then restores the prediction to the original size. |
| A mosaic covering more ground | **Wider area** | Processes overlapping 512 × 512 tiles and averages predictions where they overlap. Routes can cross tile boundaries. |

Image and folder uploads support up to **32 MB per file**, **4,096 pixels per side** and **8,388,608 pixels per image**.

### Check flood exposure

Add a same-size PNG mask aligned with the image. White marks water and black marks everything else. The overlay shows roads **inside the flood mask in red** and **outside it in green**. **Usable roads** measures the share of predicted road pixels outside the mask. Changing the flood mask recalculates the route without rerunning road extraction.

### Preview gap repair

When trees or shadows interrupt a road prediction, **Preview gap repair** shows possible connections in orange. ReliefRoute checks road direction and predictions from flipped images to find gaps and missing links at intersections. It excludes links that cross the supplied flood mask or its one-pixel buffer.

Inspect individual proposals or compare the full map before and after repair. **Advanced divider comparison** shows which links a stricter check blocks between parallel lanes.

### Plan a route

1. Click two points on the map, use the enlarged crosshair, or enter pixel coordinates measured from the top-left corner. Undo the last point or clear both to try another route.
2. ReliefRoute removes flooded pixels and snaps each point to a nearby road centerline. A* search finds the shortest connected path. The app draws it in blue or reports that no route exists. If you enable gap repair, the app flags any route that relies on a proposed link.
3. Read the distance in pixels, or enter the image’s **Meters per pixel** value to see meters and kilometers.

### Compare before and after a disaster

Choose **Before / after** and upload two aligned **512 × 512** RGB images of the same area, up to **4 MB each**. Keep the crop, scale and orientation consistent. Select **Compare road masks** to inspect both photos and their predictions side by side.

On the later image, **red** marks roads detected only before the event and **cyan** marks newly detected roads. **Potentially affected roads** is the percentage of earlier road pixels missing from the later prediction. Download those missing pixels as a binary PNG named `<after-image>_road_loss.png`.

## Batch processing and downloads

| Workflow | What you can download |
| --- | --- |
| **Single image** | A binary PNG with the input filename stem and original dimensions. For example, `bridge.jpg` produces `bridge.png`. |
| **Multiple images** | Individual road masks or a ZIP of all successful predictions. Use distinct filename stems to avoid duplicate PNG names. |
| **Upload folders** | A ZIP containing `road_masks/` and `overlays/`, with the original subfolders preserved. |

Road mask downloads always contain the original prediction, including roads that overlap water. Gap repair changes the preview and routing only.

ReliefRoute pairs a single image and flood mask automatically. For batches, use matching names such as `bridge.jpg` and `bridge_flood.png`. For folders, mirror the subfolders in both uploads. Exact filename matches work too.

```text
images/                 masks/
  east/                   east/
    test_001.png
    test_002.png            test_002.png
```

Choose **Process all images**, then **Download all output images**. In this example, ReliefRoute treats `test_001.png` as dry and applies the flood mask to `test_002.png`. If a matched mask is unreadable or the wrong size, the app reports the error and still exports that image’s road mask.

> **A predicted route does not establish that a road is passable.** Flood exposure is unknown where a mask is missing. Shadows, obstructions and misalignment can look like road damage. Verify conditions locally before relying on a route.

## Evaluation

The dataset contains **850 labeled 512 × 512 tiles**. Of these, 680 were used for training, 85 for validation and 85 for the holdout evaluation. Each tile contributes equally to the mean road intersection over union (IoU) and F1 score.

| Evaluation set | Mean road IoU | Mean road F1 |
| --- | ---: | ---: |
| [Validation](models/road/selection.json) | 48.97% | 64.23% |
| Holdout | **50.64%** | **66.03%** |

On an Intel Core i7-13620H laptop using four CPU threads, median inference time was **239 ms per tile**. All 85 validation tiles took under one second each after warm-up. This measures road prediction alone, excluding uploads, overlays and downloads.

## Tech stack

| Area | Technologies |
| --- | --- |
| Road segmentation | Python, PyTorch, torchvision, U-Net, MobileNetV3-Large |
| Image processing and mask comparison | NumPy, Pillow |
| Gap repair and routing | SciPy, scikit-image, road centerline graphs, A* search |
| Interactive app and image viewer | Streamlit, HTML, CSS, JavaScript |

## Project and team

Built during **Avishkar 2026 · AeroVerse · Project Agamotto**

🥉 **3rd Place | Team Init to win it**

| Team Member | GitHub |
| --- | --- |
| Yash Pandey | [@YashPandey-1729](https://github.com/YashPandey-1729) |
| Shourya Shukla | [@shourya-shukla](https://github.com/shourya-shukla) |
