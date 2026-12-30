# ReliefRoute résumé roadmap

**Goal** · Ship a public demo that runs the trained model, then show whether gap repair reconnects more roads and how often it creates a wrong connection. The finished project should give a reviewer a live demo, reproducible results, and a clear account of each contributor’s work.

| Owner | Primary responsibility |
| --- | --- |
| **Yash** | Gap repair, segmentation error analysis, routing evaluation, and performance benchmarks |
| **Shourya** | Streamlit user experience, real-model sample, deployment, automated checks, and demo materials |

## Starting point

- The bundled MobileNetV3-Large U-Net scored **50.64% road IoU** and **66.03% road F1** on **85 held-out tiles**. [Evaluation results](README.md#evaluation)
- Gap repair currently proposes short, straight links with geometric and probability checks. The previous validation run confirmed **36 of 71 proposed links** and left **35 unverified**. It did not count missed valid connections, so recall still needs a baseline. [Repair code](reliefroute/repair.py) · [Evaluator](reliefroute/evaluate_repair.py)
- The built-in sample displays a reference mask. The deployed sample should run the trained model so a visitor can see an actual prediction without supplying a file. [Streamlit app](app.py)

## Yash · model quality, gap repair, and routing

### First · establish the baseline

- [ ] **Build a labeled gap evaluation set.** Start with missed gaps from your own trials. Include straight and curved gaps, long occlusions, tile seams, nearby parallel roads, and cases where a flood mask should block a connection. Mark each case as a valid repair, a connection that must stay blocked, or ambiguous. Record the tile, endpoints, and expected result.
- [ ] **Measure the current repair algorithm.** Count valid gaps recovered, valid gaps missed, false joins, and ambiguous cases separately. Report repair recall as recovered valid gaps divided by all labeled valid gaps. Report false joins as a count and as a share of verified proposed joins.
- [ ] **Find where valid candidates are lost.** Check whether the endpoint detector, distance limit, alignment, straight-line assumption, or probability threshold rejects each missed gap. Use those results to choose what to change first.

### Next · improve and validate the algorithm

- [ ] **Compare two repair approaches.** Start by tuning the existing geometry and probability checks on validation examples. Compare that version with a bounded search that can follow a curved path through higher-probability pixels. Preserve the flood exclusion and check for accidental joins between nearby roads.
- [ ] **Test whether repairs improve routes.** Label endpoint pairs that should connect and pairs that should stay disconnected. Compare routing on the original and repaired masks, including flooded paths and routes across tile seams. Add regression tests for failure cases found during the evaluation.
- [ ] **Evaluate the selected repair on reserved examples.** Keep the final examples separate from tuning. Report valid gaps recovered, wrong joins, routing outcomes, and extra CPU time on the same images for both approaches. Recommend a repair mode based on those results.
- [ ] **Inspect segmentation failures that bridge repair cannot fix.** Group failures such as entirely missing roads, shadowed segments, and false roads on roofs. If the evidence points to a model issue, compare one targeted change to augmentation, training samples, or loss against the existing checkpoint using the same split.
- [ ] **Publish the technical results.** Give Shourya a results table, the commands needed to reproduce it, and images showing a successful repair, a rejected false join, and a remaining failure. Document the model, split, threshold, benchmark hardware, and limits of interpreting aerial imagery.

## Shourya · app, deployment, and demo

### First · make the current model easy to try

- [ ] **Add a one-click sample that runs real inference.** Use a sample tile the project can redistribute. Send it through the same predictor as an upload and show the image, predicted mask, overlay, road coverage, and PNG download.
- [ ] **Update the UI to ReliefRoute.** Use the new name in the browser title and app header. Make the main flow easy to follow from sample or upload to results, then to routing and download. Keep folder processing and before-and-after comparison easy to find.
- [ ] **Improve the map controls and feedback.** Make the image and overlays easy to compare, add a clear legend, and make route endpoints easy to pick and reset. Test loading, invalid files, mismatched flood masks, and no-route results on desktop and a narrow screen.

### Next · deploy and verify the demo

- [ ] **Deploy the baseline on CPU.** Configure Python 3.12 and the complete inference dependencies, including CPU PyTorch. Use the bundled checkpoint. Test the public URL in a signed-out session from sample selection through PNG download. Record cold-start and warm response times and check memory use on a representative upload.
- [ ] **Run project tests in GitHub Actions.** Run the existing test suite on a clean checkout and add a smoke test that loads the bundled checkpoint, runs an image through inference, and checks that the PNG has the input dimensions and only `0` and `255` values.
- [ ] **Integrate the evaluated repair option.** Use Yash’s results to decide which mode to expose. Let users compare the original network with proposed repairs and clearly identify which network is used for routing or export. Check this workflow with and without a supplied flood mask.
- [ ] **Make the repository easy to review.** Put the live demo, screenshot or short recording, and a sample walkthrough near the top of the README. Add clean-clone and deployment instructions and link to Yash’s evaluation results. Explain that routing is based on predicted roads and supplied flood masks.
- [ ] **Recheck the release from a visitor’s perspective.** Test the public demo, clean-clone setup, upload, route selection, and downloads after the final changes are deployed. Capture the final screenshots from that version.

## Milestones and handoffs

| Milestone | Yash | Shourya | Ready when |
| --- | --- | --- | --- |
| **1. Baseline** | Label missed gaps and measure current behavior | Build the real-model sample and improve the main flow | The baseline has a recall denominator and the sample runs the shipped checkpoint. |
| **2. Public demo** | Test repair changes and build the route benchmark | Deploy the current model and set up automated checks | A signed-out visitor can produce and download a mask from the sample. |
| **3. Evaluated release** | Hand over the selected repair, metrics, and examples | Integrate the repair preview and publish the demo materials | Results compare both approaches on the same reserved examples, and the public app matches the documented behavior. |

## Final review

- [ ] **Yash** checks that the README and demo claims match the measured results. Include data split, hardware, and what was timed alongside the numbers.
- [ ] **Shourya** checks the live link, the one-click sample, and the instructions from a fresh clone. Make sure public examples are cleared for reuse.
- [ ] **Both** review each other’s work, credit both contributors in the repository, and write résumé bullets that describe their own contributions. Use measured numbers and link to the demo and results.

## Stretch work after the release

- [ ] **Yash** evaluates performance on aerial imagery from a different area or sensor if suitable labeled examples are available.
- [ ] **Shourya** investigates GeoTIFF and GeoJSON support if the source imagery has geographic metadata. The current tiles use pixel coordinates.
