import type { DatasetConfig, ProcessConfig } from '@/types';

export const ideogramNF4 = 'ideogram4.6:nf4';

// Only the rank-256 settings come from Ideogram. The smaller runs trade
// effective batch size and adapter capacity for single-GPU training time.
// https://github.com/ideogram-oss/ideogram4.6/blob/main/examples/lora_training/train_lora.sh
export const ideogramPresets = [
  { label: 'Identity', rank: 16, lr: 2e-5, accumulation: 1 },
  { label: 'Balanced', rank: 32, lr: 1e-5, accumulation: 1 },
  { label: 'High capacity', rank: 64, lr: 1e-5, accumulation: 1 },
  { label: 'Official recipe', rank: 256, lr: 1e-5, accumulation: 48 },
];

export function hasPresetOptimizer(train: ProcessConfig['train']) {
  return (
    train.optimizer === 'adamw' && train.optimizer_params?.eps === 1e-15 && train.optimizer_params.betas?.[1] === 0.95
  );
}

export function presetDataset(dataset: DatasetConfig): DatasetConfig {
  return {
    ...dataset,
    resolution: [1024],
    caption_dropout_rate: 0.1,
    unconditional_dropout: true,
    cache_latents_to_disk: true,
    shuffle_tokens: false,
    batch_size: undefined, // inherit the training batch size
  };
}

export function applyIdeogramPreset(process: ProcessConfig, preset: (typeof ideogramPresets)[number]): ProcessConfig {
  const { network, model, train } = process;
  if (process.type !== 'diffusion_trainer' || model.arch !== ideogramNF4 || network?.type !== 'lora') {
    return process;
  }

  return {
    ...process,
    training_seed: 0,
    model: {
      ...model,
      model_kwargs: { ...model.model_kwargs, local_nf4: true },
      quantize: false,
      quantize_te: false,
      layer_offloading: undefined,
      low_vram: true,
      assistant_lora_path: undefined,
    },
    network: {
      ...network,
      rank: undefined, // legacy rank would override linear
      linear: preset.rank,
      linear_alpha: preset.rank,
      conv: undefined,
      conv_alpha: undefined,
      transformer_only: true,
      // The local transformer fuses Q/K/V. Keep attention and feed-forward projections.
      network_kwargs: { ignore_if_contains: ['adaln_modulation'] },
    },
    train: {
      ...train,
      batch_size: 1,
      gradient_accumulation: preset.accumulation,
      gradient_accumulation_steps: undefined,
      steps: 2500,
      train_unet: true,
      train_text_encoder: false,
      gradient_checkpointing: true,
      cache_text_embeddings: true,
      unload_text_encoder: false,
      merge_network_on_save: false,
      dtype: 'bf16',
      noise_scheduler: 'flowmatch',
      timestep_type: 'ideogram_logit_normal',
      linear_timesteps: undefined,
      linear_timesteps2: undefined,
      content_or_style: 'balanced',
      loss_type: 'mse',
      diff_output_preservation: false,
      blank_prompt_preservation: false,
      do_guidance_loss: false,
      optimizer: 'adamw',
      optimizer_params: { betas: [0.9, 0.95], eps: 1e-15, weight_decay: 0 },
      lr: preset.lr,
      unet_lr: undefined,
      lr_scheduler: 'constant',
      lr_scheduler_params: {},
      ema_config: { use_ema: true, ema_decay: 0.999 },
    },
    save: { ...process.save, save_every: 500 },
    datasets: process.datasets.map(presetDataset),
  };
}
