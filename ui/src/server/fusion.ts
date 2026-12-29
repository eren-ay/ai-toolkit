import { promises as fs } from 'fs';
import path from 'path';
import { TOOLKIT_ROOT } from '@/paths';
import type { Recipe, Run, Loss, Monitor, Evidence, Sample } from '@/fusion';

// Nested under the toolkit-owned pilots directory. No arbitrary file or job path parameters.
const root = path.join(TOOLKIT_ROOT, 'datasets/character-consistency/pilots/fusion-04');
const safeRun = /^[A-Za-z0-9_-]{1,60}$/;
const safeSample = /^[A-Za-z0-9_]+-[A-Za-z0-9_]+-[0-9]+\.png$/;
const safeWeight = /^(lora|fusion)-[0-9]{4,6}\.safetensors$/;
type Batch = { pid: number; ticks: string; steps: number[]; samples: number; runs: { name: string; recipe: Recipe }[] };
type Tracked = { run: Run; history: Loss[]; images: { step: number; name: string }[]; files: string[] };
async function isSafe(file: string) {
  if (!file.startsWith(root + path.sep)) return false;
  try {
    return (await fs.realpath(file)) === file;
  } catch {
    return false;
  }
}
async function files(dir: string) {
  if (!(await isSafe(dir))) return [];
  const entries = await fs.readdir(dir, { withFileTypes: true });
  return entries.filter(f => f.isFile()).map(f => f.name);
}
async function read(file: string) {
  if (!(await isSafe(file))) return '';
  return fs.readFile(file, 'utf8');
}
async function jsonFile<T>(file: string): Promise<T | null> {
  const raw = await read(file);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}
async function live(batch: Batch) {
  if (!Number.isSafeInteger(batch.pid) || batch.pid < 1) return false;
  try {
    const stat = await fs.readFile('/proc/' + batch.pid + '/stat', 'utf8');
    const fields = stat
      .slice(stat.lastIndexOf(')') + 1)
      .trim()
      .split(/\s+/);
    return fields[0] !== 'Z' && fields[19] === batch.ticks;
  } catch {
    return false;
  }
}
const folder = (name: string) => path.join(root, 'models', name);
const renders = (name: string, step: number) => path.join(root, 'eval', name + '_' + String(step).padStart(3, '0'));
async function track(name: string, recipe: Recipe, b: Batch, alive: boolean): Promise<Tracked> {
  const dir = folder(name);
  const total = Math.max(...b.steps);
  const lines = (await read(path.join(dir, 'loss.jsonl'))).split('\n');
  const history: Loss[] = [];
  for (const line of lines) {
    if (!line) continue;
    try {
      const row: Loss = JSON.parse(line);
      if (Number.isInteger(row.step) && Number.isFinite(row.loss)) history.push(row);
    } catch {
      /* The trainer may still be flushing the last line. */
    }
  }
  const last = history.at(-1);
  const step = last?.step ?? 0;
  const list = await files(dir);
  const checkpoints = b.steps.filter(s => list.includes(String(s).padStart(4, '0') + '.json'));
  const weights = list
    .filter(f => safeWeight.test(f) && checkpoints.includes(Number(f.split('-')[1].split('.')[0])))
    .sort();
  const images = (
    await Promise.all(
      checkpoints.map(async s => {
        const names = await files(renders(name, s));
        const set = new Set(names);
        return names
          .filter(n => safeSample.test(n) && set.has(n.replace(/\.png$/, '.json')))
          .sort()
          .map(n => ({ step: s, name: n }));
      }),
    )
  ).flat();
  const expected = b.samples * b.steps.length;
  const done = step === total && checkpoints.length === b.steps.length && images.length >= expected;
  const waiting = !step && !list.length;
  const rendering = b.steps.includes(step) && images.filter(i => i.step === step).length < b.samples;
  const state: Run['state'] = done
    ? 'Complete'
    : !alive
      ? waiting
        ? 'Skipped'
        : 'Interrupted'
      : waiting
        ? 'Waiting'
        : rendering
          ? 'Rendering'
          : 'Training';
  const run: Run = {
    name,
    recipe,
    state,
    step,
    total,
    active: state === 'Rendering' || state === 'Training',
    checkpoints,
    samples: images.length,
    expected,
    loss: last?.loss ?? null,
    seconds: last?.seconds ?? null,
  };
  return { run, history, images, files: weights };
}
async function entries() {
  const dir = path.join(root, 'monitor');
  const result: Tracked[] = [];
  for (const n of (await files(dir)).filter(f => /^\d+-\d+\.json$/.test(f)).sort()) {
    const b = await jsonFile<Batch>(path.join(dir, n));
    if (
      !b ||
      !Array.isArray(b.runs) ||
      !Array.isArray(b.steps) ||
      !b.steps.length ||
      !b.steps.every(s => Number.isSafeInteger(s) && s > 0)
    )
      continue;
    const running = await live(b);
    result.push(
      ...(await Promise.all(b.runs.filter(r => safeRun.test(r.name)).map(r => track(r.name, r.recipe, b, running)))),
    );
  }
  return result;
}
export async function monitor(name: string | null, details: boolean): Promise<Monitor> {
  const all = await entries();
  const runs = all.map(t => t.run);
  const current = all.find(t => t.run.active) ?? all.filter(t => t.run.step > 0).at(-1) ?? all[0];
  const row = name ? all.find(t => t.run.name === name) : current;
  if (!row || !details) return { runs, selected: row?.run.name };
  const images: Sample[] = [];
  for (const img of row.images) {
    const manifest = await jsonFile<{
      request: {
        seed: number;
        case: string;
        method: string;
        width: number;
        height: number;
        caption: { instruction_caption?: { high_level_instruction?: string } };
      };
    }>(path.join(renders(row.run.name, img.step), img.name.replace(/\.png$/, '.json')));
    if (!manifest) continue;
    const s = manifest.request;
    images.push({
      ...img,
      scene: s.case,
      method: s.method,
      seed: s.seed,
      width: s.width,
      height: s.height,
      prompt: s.caption.instruction_caption?.high_level_instruction ?? '',
    });
  }
  const files = await Promise.all(
    row.files.map(async n => ({ name: n, size: (await fs.stat(path.join(folder(row.run.name), n))).size })),
  );
  const detail: Evidence = { history: row.history, files, images };
  return { runs, selected: row.run.name, detail };
}
export async function artifact(name: string, file: string, step: number, base: boolean) {
  if (!safeRun.test(name)) return null;
  const isImage = safeSample.test(file);
  if (!isImage && !safeWeight.test(file)) return null;
  const t = (await entries()).find(t => t.run.name === name);
  if (!t) return null;
  let p: string;
  if (isImage) {
    if (!t.images.some(i => i.name === file && i.step === step)) return null;
    p = path.join(base ? path.join(root, 'eval/base') : renders(name, step), file);
  } else {
    if (!t.files.includes(file)) return null;
    p = path.join(folder(name), file);
  }
  if (!(await isSafe(p))) return null;
  const stat = await fs.stat(p);
  if (!stat.isFile() || stat.size > 128 * 1024 * 1024) return null;
  return { isImage, bytes: new Uint8Array(await fs.readFile(p)) };
}
