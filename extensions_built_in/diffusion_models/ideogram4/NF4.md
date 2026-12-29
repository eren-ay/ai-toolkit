# Training a local Ideogram 4.6 NF4 LoRA

In **New Job → Model Architecture**, select **Ideogram 4.6 Heretic (NF4, local)**.
The default path is `models/Ideogram-4.6-dev-nf4-Heretic` relative to the toolkit
root. A directory symlink works. To use a different local checkpoint, enter its
absolute directory in **Name or Path**.

The directory must contain the fused bitsandbytes NF4 `transformer/`,
`text_encoder/`, `tokenizer/` and `vae/`. The preset uses the bundled encoder,
including Heretic when present. Leave **Training Adapter Path** empty for
offline training. The optional training adapter used by the standard preset
is separate from the base model.

Select a captioned dataset, set the training name and steps, and use GPU 0
if that is the intended CUDA device. The preset enables latent and text
embedding caching so the frozen encoder can be unloaded before training.
Use a separate checkpoint directory when changing encoders to keep caches distinct.

The preset sets `model.arch` to `ideogram4.6:nf4` and
`model.model_kwargs.local_nf4` to `true`. Keep `quantize`, `quantize_te`,
and layer offloading off. The checkpoint is already quantized. Train a
separate LoRA with `train_text_encoder: false` and no merge on save.

## Generate with Image Studio

The local Heretic preset in **Generate** sends requests to Image Studio at
`127.0.0.1:7860` via its shared Gradio queue. Keep Image Studio
running. The Toolkit inference engine can stay stopped. Other presets still
use the Toolkit engine. Both NF4 controls are read-only because the model
is already quantized.

Studio handles the prompt, image dimensions, seed, Magic Prompt and transparency.
It uses 12 steps and guidance 1. Intermediate previews are unavailable through
this API. **Stop waiting** disconnects the viewer while
Studio finishes its request. Toolkit history uses a copy under
`image_studio/outputs` in the configured training folder.

Training still runs in its own process. Release Image Studio's GPU memory
before training if the two workloads would exceed available VRAM.

### Trying a trained image LoRA

In **Generate**, choose **Add LoRA** and open **Training jobs** for saved
checkpoints or **Models folder** for files in `models/loras`. On port 7860,
open **Image → Image LoRAs · AI Toolkit** and press **Refresh LoRAs** after
a new save. Select Heretic in both UIs to keep the same encoder loaded.

Each UI keeps its own selection. Up to three AI Toolkit Ideogram 4.6 image
LoRAs can be combined per image. Strength 1 uses the trained update, 0
bypasses it, and the range is −2 to 3. The image adapters use a temporary
view of the cached transformer. They do not merge into the NF4 weights or
change the chat and Magic Prompt adapters.
