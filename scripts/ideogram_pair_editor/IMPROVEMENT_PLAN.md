# Pair Studio improvement plan

Two workstreams support the same goal. Edits should preserve the intended character, and captions should explain exactly what changed. This document lists proposed work. Scores express estimated usefulness, not measured results.

## First cleanup milestone

Start with items 1, 2, 3 and 6. The original item numbers stay fixed so each change can be tracked across reviews.

| ID | Benefit | Proposed behavior | Acceptance check |
|---|---|---|---|
| 1 | 10/10 | Protect the character during background cleanup. Subtract the selected role’s current character mask from the erase mask. Show protected pixels and allow an explicit override for intentional edits. If a compatible mask is missing, offer selection before cleanup. | Brush across hair, clothing, hands and face. Confirm exact preservation of all protected pixels and that the override applies only to the selected edit. |
| 2 | 10/10 | Undo after applying. Save a separate revision history per image and role, including crop, cleanup, mask, threshold and background setting. An edit to both roles creates two linked revisions with independent predecessors. | Start with different versions. Apply to both, undo Target, reload, then undo Reference. Each role returns to its own earlier version without affecting the other. |
| 3 | 9/10 | Improve multi-area erase. Group nearby components of the effective mask. Give distant groups separate padded context windows. Process each from the same source and composite only the selected pixels. | Compare against the current one-window LaMa path on identical inputs using the experiment below. |
| 6 | 9/10 | Add and subtract with a correction brush on the selected SAM mask. Respect zoom and pan. Retain the original probability map so threshold adjustments can replay corrections. | Correct a hair edge, subtract a sleeve, undo one stroke and change the threshold. Verify the final preview and applied region agree at native resolution. |

### Multi-area erase experiment

[Current LaMa implementation](cleanup.py) uses a single bounding box and scales its context to 512 × 512. Two distant marks can leave each with very few model pixels.

- Freeze source bytes and masks for one mark, two close marks, opposite corners, edge lettering, a large connected patch and a mark touching hair. Include photos, renders and illustrations.
- Compare one window and grouped windows with identical inputs. Record cold start separately from repeated latency, separating GPU wait time from processing time. Log group count, peak memory, median and p95 latency. Include the current behavior as the fallback for one group.
- Inspect full-resolution crops in shuffled order for residual marks, seams, lost texture and damage to the person. Require zero changed pixels outside the effective mask, zero protected changes unless explicitly overridden, and an unchanged alpha channel. Compare the final exported files as well as the previews.

## Next cleanup work

| ID | Benefit | Proposed behavior and check |
|---|---|---|
| 4 | 9/10 | Hold a key to reveal the original. Restore the exact viewport, tool and pending strokes on release or focus loss. Avoid the existing Space shortcuts. |
| 5 | 9/10 | Run LaMa in the background. Bind each result to the original image, role, version and mask. Navigate away and alter the destination version while it runs. A stale result should remain a reviewable preview and never overwrite the active image. |
| 7 | 8/10 | Offer adjustable edge feathering, off by default. Blend inside the effective mask only and recheck outside pixels and protected boundaries. |
| 8 | 8/10 | Suggest watermark masks for review. Require visible evidence and user confirmation. Challenge with logos on clothes, speech bubbles and empty corners. Never erase automatically. |
| 9 | 8/10 | Keep LaMa warm briefly only when GPU 1 has room. Release it before a cold SAM start if needed. Measure repeated edit latency and confirm SAM can still start under load. |
| 10 | 8/10 | Stage edits to queued images separately. Apply after the last use only when the version still matches and the user authorized application. Test pause, resume, cancellation and an intervening edit. |

## Constraints for every cleanup milestone

- Preserve [the shared GPU gate](app.py). SAM and LaMa serialize individual GPU 1 calls through `subject.worker_lock`. Muse can draft on GPU 0 at the same time. Reuse the existing worker. Do not launch an extra SAM copy for comparisons. Keep the same-device fallback.
- Preserve [queued image protection](batch.py). Previewing or staging an edit cannot mutate a pending or working input. Route commits and undo through the same queue guard and version check. Reject stale changes and leave originals untouched.
- Keep review and approval specific to the exact reference and target versions. A revision must never inherit approval for a different image pair.

## Caption and training priorities

Start with verified removal evidence, preserving the same subject, and checks for contradictory instructions. Track hands separately. Make outfit changes explicit in both the summary and content changes. Compare the final JSON with and without Magic Prompt under matched generation settings. Test unseen identities with the same edit and seed before committing to training.

- [15 ranked fixes for observed caption failures](../../datasets/character-consistency/comparisons/muse-t1-20261227-232027/solutions.md)
- [21 research ideas for visual checks, editing and training](../../datasets/character-consistency/comparisons/muse-t1-20261227-232027/priorities.md)
- [13-case comparison and rendered examples](../../datasets/character-consistency/comparisons/muse-t1-20261227-232027/compare.html)

Research scores use a 20-point scale for impact, feasibility and confidence. The cleanup track uses the original 10-point usefulness estimates. Compare rankings within each track.
