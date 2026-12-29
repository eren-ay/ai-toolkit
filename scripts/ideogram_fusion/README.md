# Character consistency with Ideogram 4.6 Heretic NF4

[Ostris training monitor](http://localhost:8675/jobs/fusion) · [Image comparisons](../../datasets/character-consistency/pilots/fusion-04/index.html) · [Results](../../datasets/character-consistency/pilots/fusion-04/RESULTS.md) · [Paired measurements](../../datasets/character-consistency/pilots/fusion-04/validation.csv)

## Try an edit

Start with one full photo of the character and a second, clear portrait of the same person. The second image supplies face detail. Use the first photo for the rest of the edit. The sampler does not need a target image. In these tests, including a portrait improved face consistency and made the body pose less accurate on average. For closer pose matching, try the same command with `--single` for the demo or omit `--portrait` in a new edit.

Run the following from the AI Toolkit directory. This command replays the Char 5 fireside case with two references, once with the frozen base and once with moderate face guidance.

```bash
cd /ssd1/projects/ai-toolkit
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/demo.py
```

Look for the new PNG, the matching `.base.png` and the JSON settings in `datasets/character-consistency/pilots/fusion-04/replays/`. Use `--inspect` to see the planned inputs without loading a model. Other examples include `--case add` for the cutout in a new setting, `--case balcony --single` for a single reference, `--mode large` for the higher-resolution fireside test, and `--second-seed` for a second validation seed. Use `--mode lora` or `--mode fusion` for the trained versions. Each creates its own matching base control.

For a new edit, substitute your paths and instruction. Use an unused output name.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/generate.py \
  --reference /path/to/full-photo.png \
  --portrait /path/to/portrait.png \
  --prompt "Seat her beside an outdoor fire pit. Keep her dark curls. Show the entire outfit, including both boots." \
  --width 896 --height 1152 --seed 2809 \
  --preset balanced --compare --output /path/to/new-result.png
```

* `--portrait` is optional. Choose one clear face with a similar age and limited occlusion. Sapiens2 estimates a square crop, encoded at 384 × 384. The full reference keeps its aspect ratio.
* `--json file.json` accepts a native Ideogram edit caption or a saved pilot render manifest in place of `--prompt`. Use the correct number of images for the caption. Only the instruction is imported. Supply dimensions, input paths, seed and settings explicitly.
* `--repeatable` is optional for both commands. It uses CPU alignment for the small face crop and deterministic operations for face gradients. Use the same flag, settings, hardware and software across comparisons. This mode can produce slightly different pixels from the original GPU-only gallery.
* `--compare` reuses the same loaded pipeline and renders an unmodified control with identical references, text, dimensions and seed. Omit it to render just the requested image.
* `--preset balanced` uses 0.12. Try `light` (0.08) if the eyes look unnatural or the expression changes too much. `off` disables face guidance while retaining the input images and any specified checkpoint. `strong` (0.18), `early` and `soft` are experimental settings.
* Optional `--checkpoint datasets/character-consistency/pilots/fusion-04/models/uniform/0072.json` loads the standard LoRA. The Char 1 transfer experiment uses `models/transfer/0024.json` inside the same pilot. A numbered JSON manifest selects all the weights needed for that recipe.
* The sidecar records the input names, settings, crop coordinates and actual guided steps. A fixed seed controls initial noise. GPU face gradients can cause small pixel differences between otherwise identical runs. Weak or ambiguous face detections can cause individual steps to be skipped. The output can still differ in expression, skin tone, lighting, pose, clothing or framing.

### Optional second pass on the face

Add `--refine-face gentle` to `generate.py` or `demo.py`. The sampler saves the first render as `*.stage1.png`, the final image at the requested path and the settings and skip reason, if any, under `refinement` in the JSON sidecar. The default leaves refinement off.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/demo.py \
  --case fire --mode large --refine-face gentle --repeatable
```

Sapiens2 pose and segmentation locate the eyes, chin and visible facial area on the first render. The second pass runs the same frozen Heretic pipeline on a partially noised 640 × 640 crop, with the same seed number, a fixed detail instruction, an identity portrait and light face guidance. If you omit the portrait the sampler tries to crop the primary photo. Any optional training checkpoint applies to the first pass only. The second pass has its own 0.08 identity strength, independent of the first-stage preset.

* `gentle` runs eight denoising steps. `detail` runs twelve. `portrait` uses fifteen steps, a smaller context reference and a larger identity portrait. Inspect the eyes, makeup and lips when trying stronger settings.
* The detector checks motion between the original and refined crops before blending. Unreliable detections or landmark movements above 12% of the estimated eye separation keep the first render. The blend preserves most low-frequency lighting and fades inside the segmented facial area. A mistaken segmentation or unnatural pupil can still pass the checks.
* [Nine-seed comparison](../../datasets/character-consistency/pilots/fusion-04/diagnostics/refine/index.html) uses the existing `diagnostics/resolution/large12` renders as immutable inputs. It isolates the second pass. For a fresh pilot directory containing the original assets and controls, run `CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/refine_pilot.py --root PILOT_DIRECTORY` and then `.venv/bin/python scripts/ideogram_fusion/refine_report.py --root PILOT_DIRECTORY`. The pilot will refuse to overwrite existing images. The reporting step alone can refresh the local viewer. It verifies input hashes, seeds, pixel preservation and archived baseline scores. Target photos and the held-out gallery are used for reporting only.

The CLI loads its own temporary pipeline on GPU 0, with the text encoder released before denoising. It exits after the requested images and leaves the two generation UIs' normal shared service and defaults unchanged. If another GPU-heavy job has the model resident, check free memory first. No target lookup, training, model download or persistent image server is required for a new edit. The input copies and temporary features are removed at exit. The explicit outputs and replay data stay local.

The local environment provides `models/Ideogram-4.6-dev-nf4-Heretic`, Pair Studio's Sapiens2 0.4B pose and segmentation weights and the existing face analysis assets. See `face.py` for the default analysis directory or set `PAIR_FACE_ASSETS` to the directory containing `analysis` and `research`. This experiment was run on the local RTX 5090.

## Read the comparisons

Open the comparison page, select an edit, and switch between **Full image** and **Faces**. Use **Add portrait** to compare one and two references, **Add LoRA** or **Add fusion** to isolate the incremental effect of those trained weights over identical guided inputs, and **Resolution** for the initial large-image examples. **Instructions, inputs and replay commands** exposes the actual conditioning images and JSON. New seeds are marked in the seed selector. The initial seeds also include exploratory settings, including overly strong guidance that may distort faces.

The locked validation uses eight edits, two additional seeds, and two input modes. Each of the 32 requests is shared by the four evaluation methods. Scores come from other marked gallery photographs. SFace stayed outside training and the guidance gradient. AdaFace contributed to both, so its metric is secondary. Scores are cosine similarities. No probability of a correct identity is implied. Always inspect expressions, eye detail, and full-body placement alongside the scores.

Pose error compares normalized body joints to the requested example with a 0.25 penalty for missing joints. Lower is closer. Shape overlap measures intersection over union of the largest foreground masks. Higher is closer. The target photos informed the edit descriptions and these measurements. The render path uses only reference inputs. Four fireside variants repeat one underlying pair. Two identities and reused scenes cannot establish performance across arbitrary people or styles.

## Training and Ostris

[Jobs](http://localhost:8675/jobs) shows the custom runs in **Character training**. **Open monitor** shows steps, losses, example renders, and weight downloads. This panel reads pilot files and process status. The native queue continues to manage regular AI Toolkit jobs. This experiment uses Ostris's local Ideogram model components with a custom training loop for the Sapiens2 input maps and face losses. Its UI is read-only. Starting or stopping an unrelated queue job has no effect on a pilot.

Only marked Char 1 and Char 5 role views were used. Training sampled 24 Char 1 and 12 Char 5 target photos in the combined trials. Each target had two pairings, with single-image, same-photo zoom or separate portrait conditioning. Test photos, face anchors and gallery photos were excluded from training. Muse described each training target once. Corrections are recorded in `pairs.py`. User reviews and dataset splits stay separate.

| Recipe | Training images | Components |
| --- | --- | --- |
| one | Char 1 | Region-weighted LoRA |
| two | Both | Region-weighted LoRA |
| uniform | Both | Standard LoRA |
| reference | Both | Reference fusion adapter alone |
| joint | Both | Region-weighted LoRA and fusion |
| identity | Both | Joint recipe with auxiliary identity and face-detail losses |
| transfer | Char 1 | Identity recipe tested also on unseen Char 5 |

The frozen NF4 transformer receives rank 8 attention LoRA updates in layers 8–31 where enabled, with learning rate 0.00004. The reference adapter learns a bounded residual from the reference image tokens, an aligned identity vector and 13 spatial channels. These channels combine segmentation, facial and body landmarks, coordinates and a crop flag. The auxiliary geometry term compares local image gradients in a face region. It does not enforce an exact facial mesh. The adapter uses learning rate 0.0015. The 72-step runs saved weights at steps 24 and 72.

The general-purpose LoRA files are named `lora-*.safetensors`. The extra `fusion-*.safetensors` files need this sampler and their corresponding numbered JSON. Loading just the LoRA from a joint run in another UI omits its fusion branch. The inference guidance is a separate operation. It nudges the predicted clean face using a frozen AdaFace encoder and a soft local mask at indices 5–10 of 12 denoising steps when the current face is reliable.

## Recheck results locally

```bash
cd /ssd1/projects/ai-toolkit
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
b=scripts/ideogram_fusion
.venv/bin/python -m unittest discover -s "$b" -p 'test_*.py'
.venv/bin/python "$b/audit.py"
.venv/bin/python "$b/score.py"
.venv/bin/python "$b/pose_score.py" --models base confirm confirm_lora confirm_fusion
.venv/bin/python "$b/validation.py" --strict
.venv/bin/python "$b/report.py"
```

The audit reads the current role choices and verifies pixel hashes, all training plans, logged gradients and checkpoint tensors. A later change to a marked view can cause a deliberate validation failure. The strict comparison checks seed, dimensions, caption, references, crops, adapter choice, guidance settings, score freshness and completeness. The gallery can be opened locally with no server.

To reproduce training on the same frozen data, choose a unique suffix. This launches a new GPU job and registers it in the monitor. Existing run directories are protected.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/ideogram_fusion/train.py uniform --steps 24 72 --suffix _rerun
```

Designs in the pilot's `designs/` folder are replayed through `probe.py`. It skips matching saved renders, rejects conflicting requests under the same name, and can run several designs with the same model load. Use the existing `validate_base.json` and `confirm.json` to inspect the reserved-seed design. The original plan is in `designs/plan.txt`.
