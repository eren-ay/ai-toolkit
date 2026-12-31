# Pair Studio

[Improvement plan](IMPROVEMENT_PLAN.md) · Ranked cleanup, caption and training proposals.

Open **Pair Studio** in the desktop application launcher or run `./open.sh` from this directory.
The editor listens on [127.0.0.1:8676](http://127.0.0.1:8676/). It reads the five folders
under `/hdd/dataset-syntetic-persons`. The source directory is read-only to the editor.
Data stays in the local `datasets/character-consistency` working directory.
Keep the source files in place while reviewing them.

## Qwen Image 2.1 Uncensored FP8

The home page opens the Char 5 workspace. It uses the local [Image Studio](../ideogram_studio/README.md)
on port 7860 with the Qwen and Muse PE-I2I integrations. Both services must be running for inference.
The library, captions, history, exports and optional reference crops live in
`qwen-studio/char-5` under the working directory. They stay separate from the Ideogram database.

1. Select **New pair** or **Change photos**. Pick one original target and two or three
   ordered references. Selecting a photo already in use swaps the slots. The optional
   head-and-shoulders crop applies only to the first reference. A different order, crop
   choice or target opens a separate pair.
2. Click **Muse PE-I2I** to draft an English training instruction. Muse sees the target
   after the references. Edit the plain instruction in the caption field. Use
   `<image1>`, `<image2>` and, when applicable, `<image3>` to refer to the inputs.
   **Draft missing** skips existing captions and evaluation pairs. Pause finishes the
   current request. If there are three failures the batch stops for inspection.
3. **Run comparison** sends Qwen the references and saved instruction directly with
   the chosen seed. Output dimensions follow the target aspect ratio on a 32-pixel
   grid. Target pixels are excluded. The history keeps each run’s exact caption.
   **Slide** reveals the original on the left. **2 vs 3 refs** compares saved runs
   sharing a target, first two inputs, seed and resolution. Check **Run details**
   for caption differences before drawing conclusions about reference count.
4. **Face** uses OpenCV YuNet boxes. The SFace cosine measures facial similarity
   only. Check pose, framing, expression and artifacts visually. Small or ambiguous
   faces may score poorly or be unavailable. For crops and measurements, set
   `PAIR_FACE_ASSETS` to the directory containing `analysis/face_detection_yunet_2023mar.onnx`
   and `analysis/face_recognition_sface_2021dec.onnx` if the local Fusion assets are elsewhere.
5. Save and approve reviewed instructions individually. Edits clear approval.
   An optional `evaluation.json` list of source basenames in the Char 5 workspace
   excludes those photos in every role from approval, batch drafting and exports.
   **Export approved** creates a timestamped snapshot with separate two- and
   three-reference datasets. Each target PNG has a matching text caption. The
   ordered reference folders use the same filenames. `datasets.json` holds
   the dataset settings and `manifest.json` records source hashes and provenance.
   Training is a separate step.

## Qwen Turbo blind review

Open [Blind review](http://127.0.0.1:8676/qwen/review) from the Qwen workspace.
**Run / resume** processes all eligible Char 5 pairs, skipping evaluation photos.
The worker keeps the same ordered references, optional first-reference portrait,
target-shaped 1 MP canvas and seed 0 for every candidate in a set.

1. Muse drafts three PE-I2I instructions per pair with different emphasis on the
   scene, identity and composition. Only Muse sees the target. All missing drafts
   finish before the worker releases Muse. Each request allows 8,192 output tokens
   with temperature 1.0, top-p 0.95 and top-k 20.
2. Qwen Image 2.1 Turbo renders the instructions directly with the eight-step
   Euler schedule and CFG 1. The shared ComfyUI worker on port 8190 must be
   running with `qwen-image-2.1-turbo-fp8.safetensors`,
   `qwen3vl_8b_int8_convrot.safetensors` and `qwen_image_2.1_vae_bf16.safetensors`.
   The local FP8 checkpoint is a community quantization of Qwen's Turbo release.
   A render-only resume reuses saved drafts without starting Muse.
3. Each finished set appears alongside the ground truth. Click an image to zoom,
   drag to pan all four views together, or click a reference to inspect the input.
   Mark **Accept** or **Reject** for each candidate. Multiple accepts and zero
   accepts are both valid. Stars and notes are optional. Choices save as a draft
   until **Finish rating** or **Finish & next**. Finish the set to unlock
   **Reveal prompts**. No automatic scores or training approvals are applied.

The private directory `qwen-studio/char-5/turbo-review-v1` records the queue
and batch progress. Each pair's `set.json` stores the persistent randomized order
for A, B and C. Its `review.json` stores the votes in that order. The three
caption files and their matching image and workflow files are separate from
the original pair history. Resume preserves completed candidates and votes.

## Ideogram 4.6

The [Ideogram workspace](http://127.0.0.1:8676/ideogram) and [Descriptions](http://127.0.0.1:8676/descriptions)
remain available. Click the Pair Studio logo to return to Qwen.

1. In **Select images**, choose a character and mark each photo **Reference** (identity),
   **Target** (desired result), both, or **Skip**. Shortcuts are R, T, B and X.
   Press **E** to erase or **W** to crop. The shortcut row shows which role opens.
   A reference-only image defaults to Reference. Other images default to Target.
   Click the role beside the keys to switch, or hold Shift for the other role once.
   Press **Space** to accept an unmarked image for both roles and advance. If you
   already marked or skipped it, Space keeps that choice. Use N to move to the
   next unmarked image without accepting, or the arrow keys to browse.
   Choices save immediately. Skipped and unmarked images stay out of batches.
   Use **Pin for all targets** on a selected Reference to keep image 1 fixed
   for the other targets in that folder. Choose targets that vary in pose,
   clothing, camera angle or location. **Unpin reference** restores rotation.
   Pinning affects new batch plans. Existing approvals stay unchanged.
   Press **S** for SAM 3.1. Drag a rectangle around the subject or click inside it.
   Click to include, right-click or Shift-click to exclude. Drag another box to
   start over, or use Undo to return to the earlier box or points. The box guides
   segmentation without cropping the image. Check the masks and preview the cutout.
   **Mask confidence** shows the original studio-378 quality ranking score per candidate.
   Higher scores are preferred within the same prompt. Scores can exceed 1. Box and
   point constraints also affect ordering. **Pixel probability** adjusts the mask live
   from 1% to 99%. Lower values include more pixels and higher values tighten it.
   The 50% default reproduces the original mask. Scores stay fixed as you adjust.
   Both cutout and erase previews update locally. Erase adds the selected edge padding.
   Saved cutouts remember the threshold per role. Changing it changes the training
   image variant. To tune an older binary mask, click or draw a box again.
   **Reference**, **Target** and **Also keep scene for drafts** start checked every time
   character selection opens. Clear any options you don't want before pressing **Space**.
   After applying, each role has its own
   **Scene**, **Cutout** and **Both** controls. Scene keeps the background, while
   Cutout isolates the subject on neutral gray. Both schedules each version separately.
   Changing this setting keeps the mask and any saved drafts for later use.
   SAM works on the full image with the active role's cleanup. When applying
   to both, the outline is shared and each role retains its own pixels and crop.
   **Crop** works independently on each role. Drag a rectangle, resize or move it,
   then apply. **Apply to both roles** starts checked and saves the same rectangle
   on both versions, selecting both roles. Uncheck it for a single role. The crops remain
   independently editable. Choose Full image and Apply to clear a crop.
   Tap **Space** in Crop to apply the rectangle. In Erase, paint a mask, tap **Space**
   to preview, then tap **Space** again when the preview is ready to apply it.
   **Remove mask** detaches a saved SAM cutout from that role only. **Scene** disables it temporarily.
   Applying returns to the same image. Tap Space again in selection to accept and advance.
   In Crop and Erase, roll the wheel over a detail to zoom there or use the + and
   − buttons. Hold Space and drag, use the middle mouse button, or toggle **Pan**
   to move the image. Toggle Pan off to resume editing. **Fit** (0) resets only
   the view. Zoom ranges from 100% of fit to 1600%. The brush keeps a constant
   on-screen size, so zooming in makes finer strokes. The size readout uses
   original image pixels.
   Click **Erase** on the Reference or Target card. **Apply to both roles** starts
   checked each time. Applying selects both roles and shares the same LaMa preview
   while keeping each crop. Uncheck it to change only the opened role's cleanup.
   You’ll be asked before replacing a different cleanup on the other role.
   If a saved cleanup exists, choose **Saved cleanup** to keep removing
   distractions or **Original image** to start fresh. Paint, preview, and apply.
   Inside Erase, press **S** to select an object by rectangle or points with SAM. Adjust edge padding
   and tap **Space** to add it to the mask. Repeat for other areas or shadows,
   or paint with the brush. **Undo stroke** undoes one mask addition or stroke.
   Space previews the LaMa result, then Space applies it. Zoom and pan also
   work while selecting with SAM.
   Restoring the original affects only the role being edited. Both crops stay in place.
   The viewer shows Target after applying a crop. Switch between Original (the full,
   untouched source), Reference and Target (each with its saved crop and cleanup).
   The editing tools always open the full canvas so you can readjust the crop.
   When there is a single cleanup, **Use cleaned image for** lets you share it or
   move it between roles. Once each has its own cleanup, edit the two independently. PNG versions
   and up to four recent previews per image live under the work folder's cleanup/
   directory. Keep that directory with the database. Changing the image or crop
   hides older prompts and approvals for other versions, retaining them on disk.
2. [**Descriptions**](http://127.0.0.1:8676/descriptions) covers every original,
   including skipped, unmarked and holdout images, plus saved crops, cleanups and
   cutouts for each role. Use **All versions** to filter, then **Version** above
   the image to compare the original, reference and target. Inactive versions
   remain reviewable. A scene without edits uses the original. The cutout input
   contains only the retained pixels on the same gray matte used for drafting.

   **Generate missing** runs local
   Sapiens2 pose and segmentation, then Muse with the full frame and a verified
   face crop where available. A pause lets in-flight calls finish. Each completed
   record survives a restart. Review the 12 sections in **Fields** or edit the
   same description in **JSON**. Face, expression and makeup open a detail view.
   **Full** shows the whole selected version. **Check face** flags widths under
   96 original pixels, missing face boxes or lower identity ratings. This threshold
   only helps prioritize review. Camera estimates, text, makeup and quality ratings
   can be wrong.

   Use **Ask Muse** beside one field or open **Chat** to work across a section
   or the whole draft. Try “Check which hand is near the face” and follow up
   with “Shorten that to one phrase.” Local Muse receives the selected version,
   its face crop when available, the current draft and up to four recent turns.
   **Apply** and **Apply all** change the draft only. Teal borders and section
   dots mark unsaved edits in **Fields**. Each version keeps its own conversation
   in this tab until you clear it or reload. Chats are excluded from JSON exports.

   **Save draft** (Ctrl/Cmd+S) saves edits for later. **Review & next**
   (Ctrl/Cmd+Enter) confirms the record and moves to another draft. **Reopen**
   removes confirmation. Arrow keys outside the fields browse the current filter.
   **All JSON** downloads the saved records including source and measurement data.
   Individual files live in `descriptions/<folder>/<filename>.json` under the work
   directory. Edits have their own records in `description-views/<folder>/<filename>/`.
   Edit settings and source, cleanup and mask hashes identify each revision.
   Changing them creates a pending entry. Restoring the same saved version
   restores its review. Superseded text is backed up in `description-history/`.

   Identical rendered RGB pixels at the same dimensions share machine analysis
   in `description-cache/`. Each role keeps separate text and review status.
   Editing one record leaves the cache and other reviews untouched. Matching,
   manual suggestions and batch drafts use only the exact version's reviewed
   attributes. A separate comparison checks watermarks.
   Review never changes role choices, splits or existing pair approvals.

3. **Generate drafts** can run on all marked characters or one folder. Visual pairing
   defaults to up to five different same-character references per target. Choose four,
   five or six, or use **Rotate** for the earlier single-reference behavior. Pinning
   overrides visual pairing. Pairing chooses sources once. Each match expands into
   the selected combinations of backgrounds, up to four per match. When an image
   has both roles and at least one role uses Both, eligible same-image background
   edits are added separately. A pinned reference limits these edits to that image.
   Same-image edits always have a scene on one side and a cutout on the other.
   When prompted, use **Analyze views** to cache visual descriptions for each distinct
   crop, cleanup and cutout. The analysis step creates no drafts. Pair Studio compares
   body pose, framing, scene and outfit tags, small image thumbnails, visible gestures
   and expression cues. The local smile detector is a weak matching cue only. Focus
   labels suggest details to inspect and can be wrong. Exact thumbnail duplicates
   are skipped. The sixth slot seeks combined changes. The local cache lives in
   `review.visual.sqlite3` and can be rebuilt from source images.
   **Try 5 drafts** samples up to five new pairs across focus types. **Generate**
   runs all new pairs in the preview. Saved drafts and approvals stay in Review even
   when a later plan chooses other references. Only the selected versions are used.
   A target with no eligible pairing waits until you choose a reference.
   Both **Generate drafts** and **Review** read each edited image independently,
   then compare the full pictures and available close-ups. **Magic Prompt** is on
   by default. It expands the edit request using the reference alone on port 7860.
   Turn it off to have Muse write the JSON directly. Both paths check the result
   against both pictures and your feedback. Each edit category is constrained
   to the Ideogram image editing vocabulary when generating new drafts.
   Automatic watermark removal requires readable website or creator text in
   the reference, comparable framing and evidence that it disappeared. Check
   ambiguous signatures, logos and cropped marks manually. You can explicitly
   request an edit in feedback. Neither path generates images. A missing service
   or unresolved contradiction leaves the pair unsaved.
   Each valid Ideogram JSON draft in a batch saves
   individually. Pause after a pair, or reopen the preview later and generate
   the remaining drafts. Optional instructions apply to the current run only.
   Pair Studio also caches single-image observations in `review.analysis.sqlite3`.
   It reuses Muse facts, corner text and outfit descriptions for matching model
   inputs and settings. The separate `sapiens2/` cache stores compressed class maps
   and pose coordinates per edited image and model revision. Changes to crop,
   cleanup or background yield fresh measurements when they change the pixels.
   Comparisons, feedback, Magic Prompt and final JSON run afresh for each pair.
   The cache contains descriptions and measurements, with no images or full masks.
   To rebuild it, remove just that file while Pair Studio is stopped.
4. In **Review**, use **Next draft** for selected pairs or **Saved pairs** for a folder.
   Use **+ Mask** to open SAM for either side. Switch **Scene** and **Cutout**
   above each image to review a combination. A dot marks a draft and a check
   marks an approval. Each combination has its own prompt and approval.
   Click any thumbnail to zoom, or drag it directly onto Reference or Target.
   The thumbnail zoom also offers same-image scene removal and restoration when available.
   Dropping one of the active thumbnails on the opposite side swaps them if both roles allow it.
   The arrows browse the role selected in the card header. Dots indicate saved pairs for that role.
   Switching retrieves the latest draft for that exact direction and image edits.
   Manual pairing also allows unmarked images. Edit fields or raw JSON, or tell
   **Ask Muse** what is missing and apply or discard its suggestion. The comparison
   focus carries over from the batch. Change it for the current pair or choose Auto.
   Feedback applies only to this request. Muse receives the edited reference, target,
   current prompt (if present) and feedback under the same JSON rules as batch drafts.
   All comparisons inspect visible makeup, including changes to a natural look.
   Pick **Makeup & natural look** to focus on it. Check subtle details before approving.
   **Save draft** keeps work in progress. **Approve pair** includes the current
   version in exports. **Move to draft** withdraws approval.
   A **Protected** entry preserves a manually prepared caption for that exact
   reference, target and image version. Muse suggestions are disabled, and
   batch generation skips the saved version. Other crops and cutouts remain
   separate. You can approve or withdraw the draft without unlocking it.
   Confirm any manual text changes when saving. The original caption is retained
   in the local database. If a batch started before this update, existing
   protected text stays read-only until the editor next restarts.
5. In **Export**, choose training or holdout for each character. Keep all
   views of a character on the same side. Exports use only approved records.
   Training accepts scene and cutout references. It skips pairs with a cutout
   target, even if approved. To include the scene, approve its own version
   with the matching caption. Holdouts retain all approved versions.
   Each folder gets matched filenames under `references/` and `targets/`. The
   target's UTF-8 `.txt` contains compact Ideogram image-edit JSON. The export's
   `datasets.json` is a fragment for the training job's datasets list. It excludes
   holdouts. The manifest includes both splits. Exporting never launches training.
   Cutouts use neutral gray for Muse and RGB training references. Transparent PNGs
   are also exported in `cutouts/references/` and, for holdouts, `cutouts/targets/`.
   Keep the `subjects/` folder with the database for saved SAM masks.

The editor uses the local [Ideogram instruction caption format](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#prompting-with-reference-images)
and the installed verifier. Check semantic details by eye, including the person,
pose, gaze, clothing, lighting and background. Skip mismatched identities, near
duplicates, obstructed faces and distracting watermarks or overlays. If using the
final JSON directly with Image Studio, attach the reference and turn off Magic Prompt
to avoid rewriting the structured instruction.

## Visual tools

Generate drafts and Draft with Muse use Sapiens2 Pose and Segmentation 0.4B
by default. Set `PAIR_SAPIENS_SIZE` to `0.4b`, `0.8b` or `1b` before starting
the service. Install both matching checkpoints first. The selected size, configs
and weights are part of the cache key. Check `sapiens_size` in `/batch/status`
to see the configured size. The helper runs under `$PAIR_SAPIENS_ROOT/.venv/bin/python` (default
`/ssd1/projects/manga-analyze-translate/sapiens2`) with local checkpoints
under `$PAIR_SAPIENS_WEIGHTS` (default `/ssd1/models/sapiens2`). It loads
one model at a time on `PAIR_SAPIENS_GPU`, then exits. Pair Studio's
`run.sh` defaults to GPU 1 and shares the SAM worker lock. Standalone scripts
default to GPU 0. Batches
prefetch edited inputs in groups of up to 32. The browser reports cache reuse.

The largest connected foreground region gives the pose model a subject box.
If two regions compete, a face cannot be confirmed or the worker is unavailable,
Muse uses full images. Missing points do not prove that a hand is absent.
Muse checks face, hands and outfit using crops anchored in both edited images.
An initial profile scan can also use a face detail. Previously saved profiles
and review decisions are retained. Accessories without body-part classes
are checked in the full views. SAM 3.1 remains available for manual masks.

The clothing check samples interior pixels inside a pose-constrained region
of the target's upper or lower clothing mask. It only suggests a hue when
three brightness ranges agree. Check layered garments, patterned fabric and
unusual lighting by eye. These measurements do not change saved selections.

## Local services

Pair Studio shares the user service `muse15-dflash` on GPU 0. It serves Muse
Glimmer 1.5 30B NVFP4 and DFlash-2 via vLLM at `http://127.0.0.1:8000/v1`
as `muse`. The launcher calls `/ssd1/projects/vllm/serve_muse15_nightly.sh`
with a 4 GiB KV cache, up to 4,096 tokens per scheduler batch and up to 16
concurrent sequences. The 32,768-token limit includes input and output for
one request. Active requests share the cache. The launcher allows 17 images
per request so Image Studio can send 16 ordered Qwen references and a separate
caption target. Pair Studio's Qwen training pairs still use two or three
references and one target. Magic Prompt also uses GPU 0.

The Ideogram planner sends medium reasoning, temperature 1.0, top_p 0.95, top_k 64
and seed 17. It supplies the JSON schema to both the API and the model's
template, validates the final answer and retries invalid JSON once. Previous
image observations are kept separate from this model's cache.

Up to three independent face, hand and outfit checks run in parallel. They
return in their original order. The planner, Magic Prompt and verification
run in sequence. Set `PAIR_MUSE_SLOTS` to 1, 2 or 3 in the Pair Studio
environment and restart Pair Studio to change the limit. See `detail_slots`
in `/batch/status` after a request. Parallelism can affect sampled outputs.

A detected outfit change triggers a separate Muse clothing check. It supplies
the main instruction with garment names, colors and layering and backs up a
missing clothing operation in the content changes. Review small accessories,
exposure-dependent shades and occluded limbs before approving.

Muse loads when requested and stays warm until another model needs GPU 0.
Unload it from Review before training. Image Studio on port 7860 releases
its models before Muse starts. Chat, Magic Prompt and image generation
release idle Muse first. A combined draft switches back to Muse for the
requested verification step. Finishing a render never restarts Muse.
A busy model blocks the switch. For diagnostics check `journalctl --user -u ideogram-pair-editor`
and `journalctl --user -u muse15-dflash`.

LaMa runs on demand in a separate process and releases its GPU context after each
preview. On GPU 1, LaMa waits for any active SAM call and can run while Muse
drafts on GPU 0. You can preview any image, but edits to a queued image can
only be applied after its last queued use or after pausing the batch. On GPU 0,
LaMa still waits for drafting to finish. Set `PAIR_LAMA_MODEL` for a different local 512-square FP16 TorchScript
export or `PAIR_LAMA_DEVICE` for a different CUDA device.

SAM 3.1 uses the local multiplex checkpoint with the fine-tuned `studio-378`
interactive decoder for character selection and erase masks. The adapter verifies
the decoder checkpoint before accepting clicks and rectangles. A missing or
incorrect checkpoint stops selection. Saved masks are unchanged. It loads on
the first selection and caches the last image's features. It waits 90 seconds
after interactive use before releasing the model.
With SAM on GPU 1, manual masks can run during a Muse request.
The SAM worker serializes manual mask calls. During a batch,
pending and active input images stay protected until their last queued use.
You can still preview masks or edit other images. On a shared GPU, SAM waits
for Muse to finish. Override the default second GPU with
`PAIR_SAM_GPU`, the worker interpreter with `PAIR_SAM_PYTHON` and the local
adapter directory with `PAIR_SAM_SCRIPTS`.

Run `../../.venv/bin/python -m unittest discover` from this directory for offline
validation, export, split, cache and parallel inference checks.

### Checking framing in an existing description

In **Descriptions → Camera**, choose **Check framing with Muse**. Muse compares
the full original with a close-up of its bottom edge. It checks framing, visible
boundaries, feet and footwear without seeing the saved answer. **Use** applies
one suggestion locally. **Dismiss** closes the suggestions. Save the draft or
mark it reviewed to keep edits. **Revert** discards all unsaved edits.

New descriptions and framing checks use short examples of partial crops, clothing
occlusion, thigh-up framing and fully visible shoes. An original matching an
example's SHA-256 never receives its own example. Segmentation edge contacts
are hints. Inspect small or overlapping shoes yourself.
