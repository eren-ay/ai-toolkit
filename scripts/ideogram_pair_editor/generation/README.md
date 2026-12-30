# Test generation from Pair Studio

Open [Generation](http://127.0.0.1:8676/generation) after **Review**. Choose **Base · no LoRA** for the unadapted Ideogram 4.6 NF4 model or choose a checkpoint such as **V1 · 100**. This setting applies to both the scene and the face pass. The scene pass receives every reference in order. The face pass uses only the portraits. The face pass uses identity guidance even with Base. If the face mask or motion check fails, the original is kept.

**Ask Muse & generate** turns your instruction into a validated Ideogram prompt and renders it in one job. Choose **New scene**, enter the scene you want, allow GPU access and click the button. Use **View prompt** to see the generated JSON. If you prefer to adjust it before rendering, use the manual controls below.

The progress bar shows the current operation and total elapsed time. It moves continuously while models load or unload. During image generation and face refinement it shows the current step for that pass. Once **New image saved** appears, you can inspect or download the image immediately.

For an edit, choose **Edit photo 1** and put the source first, followed by up to seven optional reference images. Tell Muse what to change and which reference numbers to use. Click **Ask Muse & edit**. **Edit result** uses the displayed full-resolution image as the source, even when zoomed to the face. Choose **Source** or **Edited** to compare. Edits approximate the source aspect ratio at about 1.3 MP and skip face refinement. Generative edits can also change nearby details.

Select **Custom selection…** in the reference menu to start with empty slots. Choose or upload one to eight photos and click **Use photos**. **Cancel** and Escape preserve your current set. To change just one reference, click its swap button or select its slot inside **Choose / upload**.

Open **Choose / upload → Person only**, select a character and click a saved reference cutout. Switch to **Photos** to mix in originals or backgrounds. In **Edit photo 1**, keep the source first and add cutouts in the following slots. To create another cutout, apply a reference mask in **Select images**. The picker uses the saved crop, cleanup and mask on a neutral gray background. Full previews and generation inputs are saved locally under the pilot’s `cutouts` folder so later mask edits leave past runs reproducible. A cutout without a detectable face still guides the scene and is skipped during face refinement.

For **New scene**, add a portrait and a room or landscape. Photos without one clear face are automatically labeled **BG**. **Add background** in the picker forces this role even if the room contains a face. For example, “Place the person from @1 in the bedroom from @2. Match the window light.” Backgrounds count toward the eight inputs and keep their image numbers. A background-only scene skips face refinement.

Drop photos from your desktop or paste an image into Generation to append it. Click a photo to inspect it or use its swap button to replace it. You can drag to reorder on the main page or within the picker. Drag a library photo onto a slot to fill it.

Type **@** in the instruction to choose a thumbnail with the arrow keys and Enter or Tab. Click a numbered badge or drag a photo into the instruction to insert its tag. For example, “Keep the pose in @1 and use the jacket from @2.” The server translates tags to image numbers before prompting. Tags follow photos when reordered. Replace or delete any missing tag after removing a photo. In edit mode the first slot always determines the source.

In **Descriptions**, open **Test**. **Use reference** imports the exact selected view as the primary input. The picker lets you add up to seven more, reorder or upload. **Use target** copies scene, clothing, expression, camera, pose and lighting information into the brief. It does not send the target image to the generator. In **Review**, **Use pair** imports the displayed reference and current instruction JSON, including edits. With an empty instruction it uses the matching target description if available. These actions leave approvals, roles and training pairs unchanged.

Select a manual mode, choose **Build JSON**, edit any field, use **Validate & format** and then run the JSON. The server checks the five instruction fields again before rendering. Rebuild the caption after changing the prompt, mode, seed or references. Switching only the model preserves edited JSON. **Use settings** reloads the saved caption and inputs.

- Direct keeps the preset instruction or uses a custom brief with identity and photographic style constraints. Unused change lists are empty.
- Muse sees every ordered reference and the brief. For new scenes it can also read matching face notes. Above four images, Muse sees the first image separately and the remaining photos in numbered preview grids. Ideogram always receives each input separately. Eight inputs is a Pair Studio limit.
- Magic Prompt uses Image Studio's local multi-image chat endpoint with resized previews and the selected seed.
- Muse + Magic Prompt checks the expansion against the original photos and brief. GPU 0 switches models on demand. A Magic Prompt draft leaves Image Studio ready for another request. A Muse draft leaves Muse running. Rendering releases idle models as needed and does not restart Muse when it finishes.

[Compare Base & V1](http://127.0.0.1:8676/generation?compare=1) shows the saved tests side by side. Pick a scene and use **Before**, **Refined**, **Both** and **Faces** to inspect full photos or face crops. Pick one mode to enlarge the pair. **Load settings** copies a result into the editor. Saved benchmark scores compare with eight additional photos. Some overlap training. AdaFace guides refinement, so use SFace as the independent check.

For a custom comparison, generate once with each model. Change only the model between runs. The viewer pairs the latest matching results with the same final caption, prompt mode, brief, seed and ordered references. Both outputs must be saved before the pair appears in the scene list. Single-model sets with all four modes can also be viewed.

## Local requirements

This is an interface to the private Char 5 pilot. It needs that experiment's checkpoints, evaluation scripts, reference library, and Sapiens2 face pass. They are outside Git. Set `PAIR_TEST_WORK` to the pilot's `v5/refine/play` folder if needed. Start `scripts/ideogram_pair_editor/generation/start.sh` alongside Pair Studio (8676), the Toolkit queue (8675), and Image Studio (7860). The renderer binds only to 127.0.0.1 on port 8678. Open [Pair Studio](http://127.0.0.1:8676/descriptions) and click **Test**.

Uploaded photos and imported custom views are stored as local RGB PNGs in the pilot's uploads directory, including after canceling a selection. Originals referenced by library ID stay in place. Outputs, settings and comparison scores stay under the private runs directory. The picker accepts still JPEG, PNG and WebP files up to 20 MiB and 32 MP. In edit mode, uploads can also contain non-portrait subjects. Those uploads appear only in the edit picker. Clearing the picker does not delete files.
