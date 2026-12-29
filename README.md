# ReliefRoute

ReliefRoute is a Streamlit app that extracts roads from aerial imagery for disaster relief planning. Upload an image to get a downloadable road mask, add a flood mask to highlight predicted roads that overlap water, and pick two points to check whether the remaining network connects them. The app also supports batch folder uploads and comparisons of aligned before-and-after images.

Built for Aeroverse’s **Project Agamotto (ML-M1)** challenge.

## Quick start

Use Python 3.12. From the project root, create an environment, install dependencies, and start the app. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Open [the local app](http://127.0.0.1:8501).

- **Run the trained model** by choosing **Upload images**, adding a 512 × 512 RGB JPG or PNG tile, and clicking **Extract roads**. A fresh clone includes the selected MobileNetV3-Large checkpoint and its [selection report](models/road/selection.json). Inference works offline once the dependencies are installed and also runs on CPU.
- **Try the interface** by choosing **Built-in sample**. The trained model runs on an illustrative aerial scene. You can inspect its prediction, preview repairs, download the mask, and plan a route without uploading a file. Choose **Reference network** to practice on a synthetic tile with a known road mask.
- **Use your own checkpoint** by generating `artifacts/road-model-selection.json` with the training commands below. The app uses that report when it exists. You can also set `AGAMOTTO_SELECTION` to choose a specific report and `AGAMOTTO_DEVICE` to select `auto`, `cpu`, or `cuda`. Relative `winner.checkpoint` paths resolve from the report’s directory. Restart Streamlit after replacing a report or checkpoint at the same path.

The supplied dataset and generated training and evaluation files are excluded from Git.

<details>
<summary>Built-in sample imagery</summary>

The [floodplain illustration](assets/floodplain.jpg) was generated for the interface using built-in ImageGen. The sample runs inference on its rightmost 512 × 512 pixels. The hidden test imagery stays local.

Generation prompt:

> Wide overhead aerial photograph of an imagined rural floodplain, with a winding deep teal river, one road bridge and a fine network of pale roads among small irregular olive farm fields and a clustered village. Crisp documentary satellite detail, straight-down view, muted natural colors. Compose for a wide, shallow website banner with the bridge on the right half. No text, labels, symbols or overlays.

</details>

## Workflows

### Extract roads and plan a route

1. Choose **Upload images**, add one or more RGB JPG or PNG aerial images, and click **Extract roads**.
2. Optionally upload a same-size PNG flood mask. White pixels mark water. With multiple images, use distinct image stems and names such as `test_001.jpg` and `test_001_flood.png`. The app pairs a single image and a single mask automatically.
3. Select an image to inspect. Under **Map review**, switch between the overlay, aerial image, binary road mask, and any supplied flood mask. The summary shows road coverage and provides a PNG download at the original dimensions. The standard overlay marks predicted roads in cyan. With a flood mask, green marks predicted roads outside water and red marks predicted submerged roads. **Usable roads** is the share of predicted road pixels outside water.
4. Enable **Plan a route** and click near a road to set each endpoint, or open **Enter pixel coordinates** to type the start and destination. Coordinates use the top-left corner as the origin. Use **Undo last point** to keep the start and choose another destination. The app snaps endpoints to the nearest eligible centerline within range. Enter the image's ground resolution in **Meters per pixel** to show the route length in meters and kilometers. Leave the field blank to see pixels. Replacing a flood mask recalculates the route using the existing road prediction.

Each binary PNG uses `255` for predicted roads and `0` for background. Download a single mask or download the masks for an image batch as a ZIP.

Hover over an image for a 3× lens. Click or tap a spot to open it in **Image detail**. Change magnification from 1× to 8×, drag the detail, or move over the overview to inspect another area. Arrow keys move one source pixel at a time and Escape closes the viewer. In **Plan a route**, clicking the map places a point. Choose **Enlarge** to position the crosshair precisely and then select **Set start point** or **Set destination**.

### Choose the scale of a large image

For uploads larger than 512 pixels on either side, **Auto** checks each image for signs of enlargement. The result shows which mode it used. If you know how the image was made, choose the matching mode before extracting roads.

- **One enlarged tile** fits the entire scene into a 512 × 512 model input while preserving its aspect ratio. Use it for a higher-resolution export covering the same area as one training tile.
- **Wider area** processes overlapping 512 × 512 windows at the original pixel scale. Use it for mosaics or imagery covering more ground at the training resolution.

Auto estimates scale from pixel detail. A soft mosaic or a sharp high-resolution export can fool it. Both modes return results at the uploaded dimensions, so flood masks and route coordinates use the original image grid.

### Process two folders in one batch

Choose **Upload folders**. Select your aerial folder under **Aerial image folder** and, if available, the mask folder under **Flood mask folder (optional)**. Put each mask in the same relative subfolder as its image and use the image stem followed by `_flood.png`. This example includes two images and one mask.

```text
flood/
  east/
    test_001.jpg
    test_002.jpg
mask/
  east/
    test_001_flood.png
```

In this example, the mask is applied to `test_001.jpg`, and `test_002.jpg` is treated as dry. The same convention works for `.jpeg` and `.png` aerial images. Exact filename matches are also accepted as a fallback.

Click **Process all images**, then **Download all output images**. The `agamotto_results.zip` archive preserves subfolders under `overlays/` and `road_masks/`. If a matched mask is unreadable or the dimensions differ, the app reports the issue and still exports that image’s binary road mask.

### Compare before and after photos

Choose **Before / after**, upload two aligned 512 × 512 RGB photos with the same crop, scale, and orientation, and click **Compare road masks**. Red marks roads detected before and missing after. Cyan marks newly detected roads. **Potentially affected roads** measures the missing detections as a share of the before mask. **Download road-loss mask** saves the missing pixels as a binary PNG.

### Preview possible connections

Enable **Preview gap repair** after extracting roads to compare the road network before and after repair. Orange marks proposed connections. With gap repair enabled, **Plan a route** includes those connections and shows whether the selected route uses one. The repair checks the model's predictions from flipped views to find longer breaks and missing links into intersections. A supplied flood mask blocks proposed links through or immediately beside water. Standard exports contain the original prediction.

## Approach and tech stack

| Stage | Implementation |
| --- | --- |
| Data preparation | [Dataset pipeline](agamotto/data/) validates image–mask pairs, groups identical and likely neighboring tiles before splitting, and applies matching rotations and flips during training. |
| Road segmentation | [PyTorch and torchvision](agamotto/model.py) implement U-Net variants with ImageNet-pretrained ResNet-18 and MobileNetV3-Large encoders. Training uses binary cross-entropy plus soft Dice loss. |
| Full-image inference | [Image inference](agamotto/tiling.py) restores a single scene's probability map to the input grid or averages overlapping windows for wider areas. It crops away padding and applies the checkpoint threshold once at the original dimensions. |
| Flood analysis and routing | [Flood processing](agamotto/flood.py) combines the road and water masks with NumPy. [Routing](agamotto/routing.py) removes flooded pixels, thins the remaining mask with scikit-image, and uses A* to find the shortest connected path. SciPy supports the optional gap repair. |
| Interface and exports | [Streamlit](app.py) handles uploads, previews, and downloads. Pillow reads source images and writes PNGs. The standard upload workflow supports up to 4,096 pixels per side, 8,388,608 pixels per image, and 32 MB per file. |

## Evaluation

The supplied dataset contains 850 labeled 512 × 512 RGB tiles. The seeded group split uses **680 training, 85 validation, and 85 holdout tiles**. Groups are inferred from duplicate images and matching edges because the tiles lack geographic metadata.

Both U-Net variants were ranked by mean road intersection-over-union (IoU) over the validation tiles. The table shows each architecture’s best checkpoint and threshold after sweeping probabilities from 0.05 to 0.95.

| U-Net encoder | Training run duration | Selected threshold | Validation road IoU | Validation road F1 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 19m 25s | 0.60 | 46.53% | 61.98% |
| **MobileNetV3-Large** | **16m 44s** | **0.25** | **48.97%** | **64.23%** |

Run durations include validation and checkpoint writes on an RTX 3050 Laptop GPU.

The selected MobileNetV3-Large checkpoint at epoch 8 scored **50.64% mean road IoU** and **66.03% mean road F1** on the 85 held-out tiles using CPU inference at the frozen threshold of 0.25. Each tile has equal weight. A new training run may select a different checkpoint and threshold.

On the same 23 reviewed gaps in the 85 holdout tiles, the original repair recovered 1 and the expanded repair recovered 11. Across those tiles, the label check confirmed 284 proposed joins from the expanded repair, flagged 12 as false connections, and left 251 unverified. The original repair recorded 52 confirmed, 0 flagged, and 37 unverified joins. These tiles have been used in previous gap-repair checks.

The selected model took **239.0 ms median**, **397.7 ms at the 95th percentile**, and **429.5 ms for the slowest prediction** across all 85 validation tiles on an Intel Core i7-13620H with four PyTorch CPU threads. The benchmark uses single 512 × 512 tiles after five warm-up calls. All measured predictions finished under one second.

### Interpreting the results

Routing depends on continuity in the predicted road mask. A missed segment can disconnect a route, and an extra prediction can introduce a connection. An absent mask is treated as dry for the folder workflow, so the flood result depends on the mask coverage you supply. Before-and-after differences can also reflect alignment, lighting, or image quality. Review the source imagery and overlays alongside the results.

## Reproduce training and evaluation

Keep the supplied `ML-M1_road_tiles` folder in the repository root. The preparation command accepts the original nested archive layout or a directory containing `images/` and `masks/`. The first training run downloads the ImageNet encoder weights.

```powershell
.\.venv\Scripts\python.exe -m agamotto.data
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_resnet18 --device auto --epochs 10 --batch-size 4 --output artifacts/resnet18-baseline
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_mobilenet_v3_large --device auto --epochs 8 --batch-size 4 --output artifacts/mobilenet-baseline
.\.venv\Scripts\python.exe -m agamotto.select_model artifacts/resnet18-baseline artifacts/mobilenet-baseline --device auto --top-k 0 --output artifacts/road-model-selection.json
```

The data command writes `artifacts/data/split.json`. Training writes epoch checkpoints, metrics, and run settings. The selector checks every saved epoch with `--top-k 0` and writes the selected architecture, checkpoint, and threshold to the app’s default report path. Use fresh output paths on repeat runs. Set `--workers 0` for single-process data loading. For GPU training, install compatible CUDA builds of the pinned PyTorch packages.

With the same dataset manifest and checkpoint available, use the following commands to run evaluation and tests.

```powershell
.\.venv\Scripts\python.exe -m agamotto.evaluate_holdout --source-revision (git rev-parse HEAD) --output artifacts/holdout-run
.\.venv\Scripts\python.exe -m agamotto.evaluate_repair --output artifacts/repair-run
.\.venv\Scripts\python.exe -m agamotto.benchmark --device cpu --threads 4 --output artifacts/road-benchmark-cpu.json
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The holdout evaluator writes aggregate and per-tile scores and an example error-map sheet. The repair evaluator reports proposed-link outcomes against the validation labels. The benchmark reports model load, image decoding, and warmed single-tile inference separately, including whether every measured prediction was under one second. Uploads, overlays, and ZIP creation are outside that timing.
