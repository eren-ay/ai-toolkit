# Character consistency with Ideogram 4.6 Heretic NF4

[Ostris training monitor](http://localhost:8675/jobs/fusion)

## Try an edit

Start with one full photo of the character and a second, clear portrait of the same person. The second image supplies face detail. Use the first photo for the rest of the edit. The sampler does not need a target image. In these tests, including a portrait improved face consistency and made the body pose less accurate on average. For closer pose matching, try the same command with `--single` for the demo or omit `--portrait` in a new edit.

Run this command from the AI Toolkit directory to replay the balcony edit with two references, once with the frozen base and once with moderate face guidance.

```bash
cd /ssd1/projects/ai-toolkit
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/demo.py
```

Look for the new PNG, the matching `.base.png` and the JSON settings in `datasets/character-consistency/pilots/fusion-04/replays/`. Use `--inspect` to see the planned inputs without loading a model. Use `--case balcony --single` for a single reference, `--second-seed` for a second validation seed or `--mode fusion` for the transfer checkpoint.

For a new edit, substitute your paths and instruction. Use an unused output name.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/generate.py \
  --reference /path/to/full-photo.png \
  --portrait /path/to/portrait.png \
  --prompt "Place the subject on a garden path. Keep the same hairstyle and show the full outfit." \
  --width 896 --height 1152 --seed 2809 \
  --preset balanced --compare --output /path/to/new-result.png
```

* `--portrait` is optional. Choose one clear face with a similar age and limited occlusion. Sapiens2 estimates a square crop, encoded at 384 × 384. The full reference keeps its aspect ratio.
* `--json file.json` accepts a native Ideogram edit caption or a saved pilot render manifest in place of `--prompt`. Use the correct number of images for the caption. Only the instruction is imported. Supply dimensions, input paths, seed and settings explicitly.
* `--repeatable` is optional for both commands. It uses CPU alignment for the small face crop and deterministic operations for face gradients. Use the same flag, settings, hardware and software across comparisons. This mode can produce slightly different pixels from the original GPU-only gallery.
* `--compare` reuses the same loaded pipeline and renders an unmodified control with identical references, text, dimensions and seed. Omit it to render just the requested image.
* `--preset balanced` uses 0.12. Try `light` (0.08) if the eyes look unnatural or the expression changes too much. `off` disables face guidance while retaining the input images and any specified checkpoint. `strong` (0.18), `early` and `soft` are experimental settings.
* Optional `--checkpoint datasets/character-consistency/pilots/fusion-04/models/one/0072.json` loads the face-weighted LoRA. The Char 1 transfer experiment uses `models/transfer/0024.json` inside the same pilot. A numbered JSON manifest selects all the weights needed for that recipe.
* The sidecar records the input names, settings, crop coordinates and actual guided steps. A fixed seed controls initial noise. GPU face gradients can cause small pixel differences between otherwise identical runs. Weak or ambiguous face detections can cause individual steps to be skipped. The output can still differ in expression, skin tone, lighting, pose, clothing or framing.

### Optional second pass on the face

Add `--refine-face gentle` to `generate.py` or `demo.py`. The sampler saves the first render as `*.stage1.png`, the final image at the requested path and the settings and skip reason, if any, under `refinement` in the JSON sidecar. The default leaves refinement off.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/demo.py \
  --case balcony --refine-face gentle --repeatable
```

Sapiens2 pose and segmentation locate the eyes, chin and visible facial area on the first render. The second pass runs the same frozen Heretic pipeline on a partially noised 640 × 640 crop, with the same seed number, a fixed detail instruction, an identity portrait and light face guidance. If you omit the portrait the sampler tries to crop the primary photo. Any optional training checkpoint applies to the first pass only. The second pass has its own 0.08 identity strength, independent of the first-stage preset.

* `gentle` runs eight denoising steps. `detail` runs twelve. `portrait` uses fifteen steps, a smaller context reference and a larger identity portrait. Inspect the eyes, makeup and lips when trying stronger settings.
* The detector checks motion between the original and refined crops before blending. Unreliable detections or landmark movements above 12% of the estimated eye separation keep the first render. The blend preserves most low-frequency lighting and fades inside the segmented facial area. A mistaken segmentation or unnatural pupil can still pass the checks.

The CLI loads its own temporary pipeline on GPU 0, with the text encoder released before denoising. It exits after the requested images and leaves the two generation UIs' normal shared service and defaults unchanged. If another GPU-heavy job has the model resident, check free memory first. No target lookup, training, model download or persistent image server is required for a new edit. The input copies and temporary features are removed at exit. The explicit outputs and replay data stay local.

The local environment provides `models/Ideogram-4.6-dev-nf4-Heretic`, Pair Studio's Sapiens2 0.4B pose and segmentation weights and the existing face analysis assets. See `face.py` for the default analysis directory or set `PAIR_FACE_ASSETS` to the directory containing `analysis` and `research`. This experiment was run on the local RTX 5090.

## Training and Ostris

[Jobs](http://localhost:8675/jobs) shows the custom runs in **Character training**. **Open monitor** shows steps, losses, example renders, and weight downloads. This panel reads pilot files and process status. The native queue continues to manage regular AI Toolkit jobs. This experiment uses Ostris's local Ideogram model components with a custom training loop for the Sapiens2 input maps and face losses. Its UI is read-only. Starting or stopping an unrelated queue job has no effect on a pilot.

The local snapshot contains 24 marked Char 1 training targets. Each has two original pairings. Test photos, face anchors and gallery photos stay out of training. Only the `one` and `transfer` checkpoints remain. The former mixed-run reports and validation sets are unavailable.

| Recipe | Training images | Components |
| --- | --- | --- |
| one | Char 1 | Region-weighted LoRA |
| transfer | Char 1 | Identity recipe with auxiliary losses |

The frozen NF4 transformer receives rank 8 attention LoRA updates in layers 8–31 where enabled, with learning rate 0.00004. The reference adapter learns a bounded residual from the reference image tokens, an aligned identity vector and 13 spatial channels. These channels combine segmentation, facial and body landmarks, coordinates and a crop flag. The auxiliary geometry term compares local image gradients in a face region. It does not enforce an exact facial mesh. The adapter uses learning rate 0.0015. The 72-step runs saved weights at steps 24 and 72.

The general-purpose LoRA files are named `lora-*.safetensors`. The extra `fusion-*.safetensors` files need this sampler and their corresponding numbered JSON. Loading just the LoRA from a joint run in another UI omits its fusion branch. The inference guidance is a separate operation. It nudges the predicted clean face using a frozen AdaFace encoder and a soft local mask at indices 5–10 of 12 denoising steps when the current face is reliable.

## Run the offline tests

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s scripts/ideogram_fusion
```
