export type Recipe = {
  chars: number[];
  lora: boolean;
  fusion: boolean;
  spatial: boolean;
  extra: boolean;
  lr: number;
  lr_ref: number;
  rank: number;
  area: number;
  reference: string;
};
export type Loss = {
  step: number;
  loss: number;
  mse: number;
  spatial: number;
  identity?: number;
  geometry?: number;
  seconds: number;
  gib: number;
  sigma: number;
  target: string;
};
export type Sample = {
  name: string;
  method: string;
  scene: string;
  step: number;
  seed: number;
  width: number;
  height: number;
  prompt: string;
};
export type Run = {
  name: string;
  recipe: Recipe;
  state: 'Training' | 'Rendering' | 'Waiting' | 'Interrupted' | 'Complete' | 'Skipped';
  step: number;
  total: number;
  loss: number | null;
  seconds: number | null;
  expected: number;
  checkpoints: number[];
  samples: number;
  active: boolean;
};
export type Evidence = {
  history: Loss[];
  images: Sample[];
  files: { name: string; size: number }[];
};
export type Monitor = { runs: Run[]; selected?: string; detail?: Evidence };
export const runTitle = (r: Run) => {
  const c = r.recipe;
  const type = c.fusion
    ? c.lora
      ? 'Fusion + LoRA'
      : 'Fusion only'
    : c.spatial
      ? 'Face-weighted LoRA'
      : 'Standard LoRA';
  return type + (c.extra ? ' · identity loss' : '');
};
export const characters = (r: Run) => 'Char ' + r.recipe.chars.join(' + ');
export const linkFor = (name?: string) => '/jobs/fusion' + (name ? '?run=' + encodeURIComponent(name) : '');
