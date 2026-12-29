// node --experimental-strip-types --test testing/ideogram_presets.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyIdeogramPreset, ideogramPresets } from '../ui/src/app/jobs/new/ideogramPresets.ts';

const job = {
  type: 'diffusion_trainer',
  model: {
    arch: 'ideogram4.6:nf4',
    name_or_path: '/models/custom-Heretic',
    model_kwargs: { match_target_res: false },
    quantize: true,
    quantize_te: true,
    assistant_lora_path: 'other.safetensors',
    layer_offloading: true,
  },
  network: { type: 'lora', rank: 8, linear_alpha: 8, conv: 4 },
  train: { gradient_accumulation_steps: 4, unet_lr: 0.1, merge_network_on_save: true },
  datasets: [{ folder_path: '/a', control_path_1: '/ref', batch_size: 2 }, { folder_path: '/b' }],
  save: { push_to_hub: false },
  sample: { seed: 123, samples: [{ prompt: 'keep', ctrl_img_1: '/sample.png' }] },
};

test('official and adapted recipes serialize as editable NF4 training configs', () => {
  const before = structuredClone(job);
  assert.deepEqual(
    ideogramPresets.map(p => p.rank),
    [16, 32, 64, 256],
  );
  for (const preset of ideogramPresets) {
    const result = JSON.parse(JSON.stringify(applyIdeogramPreset(job, preset)));
    const { network, model, train, datasets } = result;
    assert.equal(model.name_or_path, job.model.name_or_path);
    assert.deepEqual(model.model_kwargs, { match_target_res: false, local_nf4: true });
    assert.ok(!model.quantize && !model.quantize_te && !model.layer_offloading && !model.assistant_lora_path);
    assert.deepEqual(result.sample, job.sample);
    assert.deepEqual(
      datasets.map(ds => ds.folder_path),
      ['/a', '/b'],
    );
    assert.equal(datasets[0].control_path_1, '/ref');
    for (const ds of datasets) {
      assert.deepEqual(ds.resolution, [1024]);
      assert.equal(ds.caption_dropout_rate, 0.1);
      assert.ok(ds.unconditional_dropout && ds.cache_latents_to_disk && !ds.batch_size);
    }
    assert.equal(network.linear, preset.rank);
    assert.equal(network.linear_alpha, preset.rank);
    assert.ok(!network.rank && !network.conv && network.transformer_only);
    assert.deepEqual(network.network_kwargs.ignore_if_contains, ['adaln_modulation']);
    assert.ok(!train.gradient_accumulation_steps && !train.unet_lr && !train.merge_network_on_save);
    assert.equal(train.batch_size * train.gradient_accumulation, preset.rank === 256 ? 48 : 1);
    assert.equal(train.lr, preset.rank === 16 ? 2e-5 : 1e-5);
    assert.equal(train.steps, 2500);
    assert.equal(train.optimizer, 'adamw');
    assert.deepEqual(train.optimizer_params, { betas: [0.9, 0.95], eps: 1e-15, weight_decay: 0 });
    assert.equal(train.timestep_type, 'ideogram_logit_normal');
    assert.deepEqual(train.ema_config, { use_ema: true, ema_decay: 0.999 });
    assert.equal(result.save.save_every, 500);
    assert.ok(train.cache_text_embeddings && train.gradient_checkpointing && !train.train_text_encoder);
  }
  assert.deepEqual(job, before);
});

test('unrelated architectures, job types and LoKr are unchanged', () => {
  for (const override of [{ model: { arch: 'ideogram4.6' } }, { type: 'slider' }, { network: { type: 'lokr' } }]) {
    const other = { ...job, ...override };
    assert.equal(applyIdeogramPreset(other, ideogramPresets[0]), other);
  }
});
