# Test generation from Pair Studio

In **Descriptions**, open **Test**. **Use reference** imports the exact selected view as the primary input. The picker lets you add two more, reorder or upload. **Use target** copies scene, clothing, expression, camera, pose and lighting information into the brief. It does not send the target image to the generator. In **Review**, **Use pair** imports the displayed reference and current instruction JSON, including edits. With an empty instruction it uses the matching target description if available. These actions leave approvals, roles and training pairs unchanged.

Select a mode, choose **Build JSON**, edit any field and use **Validate & format**. The server checks the five instruction fields again before rendering. If the inputs change, rebuild the caption. **Use settings** reloads the saved caption and inputs.

- Direct keeps the preset instruction or uses a custom brief with identity and photographic style constraints. Unused change lists are empty.
- Muse sees every ordered reference, the brief and matching original face notes when available.
- Magic Prompt uses Image Studio's local multi-image chat endpoint with resized previews and the selected seed.
- Muse + Magic Prompt checks the expansion against the original photos and brief. Allow an idle Muse pause for Magic Prompt. GPU 0 is also shared during rendering. The session waits for Muse to restart.

**Compare 4 modes** shows the saved V1 benchmarks, before or after refinement, with full images or face crops. For a custom set, generate each mode separately using V1 with identical ordered references, prompt and seed. The most recent matching result per mode appears in the scene list once all four are available. Saved benchmark scores compare with eight additional photos. These are descriptive scores on a small sample with training overlap.

## Local requirements

This is an interface to the private Char 5 pilot. It needs that experiment's checkpoints, evaluation scripts, reference library, Sapiens2 face pass and Muse restoration script. They are outside Git. Set `PAIR_TEST_WORK` to the pilot's `v5/refine/play` folder if needed. Start `scripts/ideogram_pair_editor/generation/start.sh` alongside Pair Studio (8676), the Toolkit queue (8675), and Image Studio (7860). The renderer binds only to 127.0.0.1 on port 8678. Open [Pair Studio](http://127.0.0.1:8676/descriptions) and click **Test**.

Uploaded photos and imported custom views are stored as local RGB PNGs in the pilot's uploads directory, including after canceling a selection. Originals referenced by library ID stay in place. Outputs, settings and comparison scores stay under the private runs directory. The picker accepts still JPEG, PNG and WebP files up to 20 MiB and 32 MP with one clear face. Clearing the picker does not delete files.
