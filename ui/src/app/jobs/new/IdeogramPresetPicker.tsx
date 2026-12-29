import { useState } from 'react';
import { ideogramPresets } from './ideogramPresets';

export default function IdeogramPresetPicker({
  initialRank,
  onApply,
}: {
  initialRank: number;
  onApply: (preset: (typeof ideogramPresets)[number]) => void;
}) {
  const [preset, setPreset] = useState(() => ideogramPresets.find(p => p.rank === initialRank) ?? ideogramPresets[1]);
  const [applied, setApplied] = useState(false);
  return (
    <div className="mb-5 rounded-lg border border-gray-700 bg-gray-900/40 p-4 text-sm">
      <div className="flex flex-wrap items-center gap-3">
        <label htmlFor="ideogram-preset" className="font-medium">
          Ideogram 4.6 NF4 LoRA preset
        </label>
        <select
          id="ideogram-preset"
          className="rounded border border-gray-600 bg-gray-800 px-3 py-2"
          value={preset.rank}
          onChange={event => {
            setPreset(ideogramPresets.find(p => p.rank === Number(event.target.value))!);
            setApplied(false);
          }}
        >
          {ideogramPresets.map(p => (
            <option key={p.rank} value={p.rank}>
              {p.label} · Rank {p.rank}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="rounded bg-blue-600 px-4 py-2 font-medium text-white hover:bg-blue-500"
          onClick={() => {
            onApply(preset);
            setApplied(true);
          }}
        >
          Apply preset
        </button>
        <span role="status" className="text-emerald-400">
          {applied && 'Applied. You can edit the settings below.'}
        </span>
      </div>
      <p className="mt-3">
        {preset.rank === 256 ? 'Official recipe adapted to NF4' : 'Single-GPU adaptation'} · LR{' '}
        {preset.lr.toExponential()} · AdamW · 2,500 steps · Batch 1 × {preset.accumulation} · EMA 0.999 · Save every 500
        steps
      </p>
      <p className="mt-1 text-gray-400">
        Sets all datasets to 1024 px with caching and 10% joint dropout. Resets the training adapter and layer filters.
        Keeps your checkpoint, dataset paths and sample prompts.
      </p>
      {preset.rank === 256 && (
        <p className="mt-2 text-amber-300">
          High memory use. Matching the published batch on one GPU takes 48 passes per update (120,000 images total).
        </p>
      )}
    </div>
  );
}
