# Ideogram edits in Generate

Select **Ideogram 4.6 Heretic (NF4, local)** on the Generate page. Attach up to four PNG, JPEG or WebP files (16 MiB per image). Drag a row or use the arrow buttons to set the order. Click a number to append it to the prompt. For example, try “Keep the composition of @1 and use the colors from @2.”

The numbers refer to the current order. Review them after rearranging or removing references. Reloading clears attachments. An edit already submitted to Image Studio can still finish after a reload. The browser sends files at generation time and Image Studio uses its normal Gradio upload cache.

- **Match @1** uses the first reference's original dimensions, including sizes between grid steps. Turn this off to enter a custom width and height.
- **Snapback** restores unchanged regions from the first reference. It defaults on for matching RGB edits. Turn it off for full restyles. Different output dimensions or transparent output disable it.
- Use images with sides of 256–8192 pixels, up to 4096 × 4096 pixels in area, and a maximum 6:1 aspect ratio on the 32-pixel grid. The combined limit is 20,480 reference tokens.

## Image Studio integration

The shared preset uses the local Gradio Image Studio service at `127.0.0.1:7860`. It needs the custom Image Studio checkout with `local_ui.py`, Heretic, the existing `generate_loras` endpoint and a pipeline that accepts `snapback`. The upstream Ideogram library alone does not provide this application.

If `/gradio_api/info` already lists `/generate_edit`, skip the patch. Otherwise, from the root of AI Toolkit with `STUDIO` set to the Image Studio checkout, run the following commands while the queue is idle.

```sh
patch_file="$PWD/scripts/ideogram_studio/generate-edit.patch"
git -C "$STUDIO" apply --check "$patch_file"
git -C "$STUDIO" apply "$patch_file"
systemctl --user restart image-studio
```

On hosts without the systemd user service, restart Image Studio with its normal launcher. Install UI dependencies and rebuild the AI Toolkit UI after updating this checkout. The new Gradio endpoint takes the nine `generate_loras` inputs followed by `match_size` and `snapback` booleans. It shares the original queue. Text-only requests keep their existing endpoints.

## On-demand GPU handoff

The custom Image Studio checkout also needs the chat handoff for Pair Studio.
If `local_ui.py` already has `check_render_slot`, this update is installed.
Otherwise, after the Generate edit patch, run the following while both queues
are idle. This patch targets the custom application with `/prepare_pairs`.

```sh
handoff="$PWD/scripts/ideogram_studio/gpu-handoff.patch"
git -C "$STUDIO" apply --check "$handoff"
git -C "$STUDIO" apply "$handoff"
(cd "$STUDIO" && PYTHONPATH=src .venv/bin/python -m unittest test_pair_residency)
systemctl --user restart image-studio ideogram-pair-editor char5-test-studio
```

Chat and Magic Prompt release idle Muse before allocating their weights.
They reuse the loaded encoder until another model needs the GPU. Pair Studio
reserves the device during rendering and Muse startup using a lock in the
user runtime directory. Run the services under the same Linux user.

## Large references on the 32 GB GPU

After the GPU handoff patch, install the reference sizing fix if `local_ui.py`
does not yet define `studio_config`. Restart Image Studio when its queue is idle.

```sh
sizes="$PWD/scripts/ideogram_studio/reference-memory.patch"
git -C "$STUDIO" apply --check "$sizes"
git -C "$STUDIO" apply "$sizes"
(cd "$STUDIO" && PYTHONPATH=src .venv/bin/python -m unittest test_local_ui_sizes)
systemctl --user restart image-studio
```

Ideogram processes each reference at up to 2 megapixels. Auto and Match @1
use that working grid and resize the result to the first upload's dimensions
before RGB snapback. For example, a 2160 × 3840 first reference produces a
1056 × 1920 render upscaled to 2160 × 3840. Manual output dimensions remain
explicit and can exceed available VRAM. MiniMax H3 keeps its own sizing rules.

## Qwen Image 2.1 in Image Studio

The Qwen patch adds **Qwen Image 2.1 · Uncensored FP8** to the model selector
on port 7860. It targets the custom Image Studio checkout after the reference
memory patch. It uses the existing H3 ComfyUI worker on port 8190. The
worker needs `TextEncodeQwenImage21` with image inputs, `UNETLoader`,
`CLIPLoader`, `VAELoader` and the standard sampling nodes.

With the queues idle, set `STUDIO` to the Image Studio checkout and run
the following from the toolkit root. These commands use the existing
sibling model directories. They leave existing files in place.

```bash
(
  set -e
  patch_file="$PWD/scripts/ideogram_studio/qwen-fp8.patch"
  git -C "$STUDIO" apply --check "$patch_file"
  source_dir="$STUDIO/../qwen-image-2.1/ComfyUI/models"
  worker="$STUDIO/../h3-image/ComfyUI/models"
  for model in diffusion_models/qwen-image-2.1-UC-fp8.safetensors \
               text_encoders/qwen3vl_8b_int8_convrot.safetensors \
               vae/qwen_image_2.1_vae_bf16.safetensors
  do
    test -f "$source_dir/$model"
    test "$source_dir/$model" -ef "$worker/$model" ||
      ln -s "$(realpath "$source_dir/$model")" "$worker/$model"
  done
  git -C "$STUDIO" apply "$patch_file"
  cd "$STUDIO"
  PYTHONPATH=src .venv/bin/python -m unittest test_qwen_backend test_h3 \
    test_pair_residency test_local_ui_sizes test_refine test_chat_transfer \
    test_extract test_image_loras test_rgba
  systemctl --user restart image-studio
)
```

Choose Qwen in **Image** or **Refine**. The next generation releases idle
Muse and Ideogram weights. ComfyUI manages Qwen and H3 memory on demand.
Pair Studio and Ideogram release the worker's weights through the shared
queue when they need the GPU. Generation leaves Muse off.

Qwen uses the direct instruction with ordered image tags. **Auto resolution**
matches the first upload after a render of up to 2 MP. Manual sizes use a
32-pixel grid up to 4 MP. Use the same manual size, seed and reference order
for comparisons. The worker saves images and prompt metadata under
`h3-image/outputs/Qwen21`. Keep local references, results and weights out of Git.

## Muse with the PE-I2I system prompt

After the Qwen patch, install `muse-pe-i2i.patch` in Image Studio. Keep this
toolkit checkout next to the `vllm` directory. Studio loads the Muse helper
from this checkout and uses Pair Studio's Muse service, GPU lock and idle
handoff. Pair Studio on port 8676 must be running to release Muse before
image generation.

Only the [official Qwen edit system prompt](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/prompt_rewrite/prompts/system_prompt_edit.txt)
is needed from the Qwen repository. The default location is
`$STUDIO/../qwen-image-2.1/upstream/prompt_rewrite/prompts/system_prompt_edit.txt`.
Set `QWEN_PE_I2I_PROMPT` in the Image Studio environment to override the file.
No PE-I2I model weights are required.

From the toolkit root, with Image Studio idle, run the following once.

```bash
(
  set -e
  patch_file="$PWD/scripts/ideogram_studio/muse-pe-i2i.patch"
  .venv/bin/python -m unittest scripts.ideogram_studio.test_muse_pe_i2i
  git -C "$STUDIO" apply --check "$patch_file"
  git -C "$STUDIO" apply "$patch_file"
  cd "$STUDIO"
  PYTHONPATH=src .venv/bin/python -m unittest test_qwen_backend test_refine test_pair_residency
  systemctl --user restart image-studio
)
```

Refresh port 7860 and select **Qwen Image 2.1**.

- **Muse · PE-I2I** rewrites before generation with 1–16 ordered references.
  Refine has its own switch under **Edit settings**. The pinned image counts
  as `@1`, leaving room for 15 more. Direct prompts remain the default.
- **Preview Muse rewrite** returns JSON without an image. **Use as direct
  prompt** copies the instruction for editing and disables the second rewrite.
  Auto and manual size controls override the suggested ratio.
- **Training caption · Muse** takes 1–16 identity references from the gallery
  and a separate target. Only the captioner receives that target. Review the
  caption for invented details or mentions of the hidden target before using
  it. This leaves existing datasets unchanged.

Muse receives separate previews of up to 1 MP each, sharing 12 MP per request
to leave room for text in the 32K context. Qwen uses its own image sizing.
On an existing installation, restart Image Studio after updating the helper.
If Muse was already running, stop it once when idle so the next request
uses the new image limit in Pair Studio's `start-muse.sh`.

The Gradio endpoints `/muse_pe_i2i` (prompt, gallery, seed) and
`/muse_training_caption` (gallery, target, seed) return PE-I2I JSON as text.
Existing `/generate_selected` clients retain direct Qwen behavior.

## Live progress in Image Studio

After the Muse patch, install the activity panel if `local_ui.py` does not
contain `studio-activity`. Run these commands from the toolkit root with the
shared queue idle.

```sh
activity="$PWD/scripts/ideogram_studio/activity.patch"
git -C "$STUDIO" apply --check "$activity"
git -C "$STUDIO" apply "$activity"
.venv/bin/python -m unittest scripts.ideogram_studio.test_muse_pe_i2i
(cd "$STUDIO" && PYTHONPATH=src .venv/bin/python -m unittest test_qwen_backend test_pair_residency test_h3 test_refine)
systemctl --user restart image-studio
```

Refresh port 7860. Preview Muse rewrite, Draft training caption, Generate
and chat requests each have their own progress card in the lower right.
Refine keeps its existing inline progress display. A card shows queue
position or elapsed time and the current stage, including GPU handoffs.
Percentages indicate workflow stages. Qwen and H3 sampling counts come
from the image worker. Cached operations may skip stages.

## Qwen default and Refine history

After the activity panel patch, apply this change once to the custom checkout
if `refine_ui.py` does not yet define `recover_board`. Wait until the queue is idle.

```sh
defaults="$PWD/scripts/ideogram_studio/qwen-default-refine.patch"
git -C "$STUDIO" apply --check "$defaults"
git -C "$STUDIO" apply "$defaults"
(cd "$STUDIO" && PYTHONPATH=src .venv/bin/python -m unittest test_qwen_backend test_refine)
systemctl --user restart image-studio
```

Reload port 7860. Qwen Image 2.1 Uncensored FP8 opens with direct prompting.
Use **Muse · PE-I2I** for optional rewriting. The model selector still offers
Ideogram and MiniMax H3. Refine sends the browser’s workspace key each time
you start from a result or upload a baseline. If local storage is unavailable,
the key lasts for the tab session or, with all browser storage disabled, until
the page closes or reloads. Save important results before leaving in those cases.

## Live tests

With both services running locally and the GPU available, run the following from the AI Toolkit root. Tests use synthetic images, run real inference and remove their generated results. Set `AITK_TEST_LORA` to a local Ideogram LoRA path to include the adapter test. Supply `AI_TOOLKIT_AUTH` if the UI requires it.

```sh
AITK_TEST_STUDIO=1 .venv/bin/python scripts/ideogram_studio/test_generate.py -v
```
