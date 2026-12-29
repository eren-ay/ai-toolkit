import { randomInt, randomUUID } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { getTrainingFolder } from '@/server/settings';
import { canSnapback } from '@/studioReferences';
import { StudioReference, uploadReferences } from './studioReferences';

// Use the same Gradio queue as Image Studio's Image, Chat and Refine tabs.
// Never forward browser credentials or accept a caller-controlled endpoint.
const API = 'http://127.0.0.1:7860/gradio_api';
const CALL = API + '/call/';
export const STUDIO_OUTPUTS = 'image_studio/outputs';
const offline = 'Image Studio on port 7860 is unavailable. Start Image Studio and retry.';

export async function studioAvailable(): Promise<boolean> {
  try {
    const res = await fetch(API + '/info', {
      signal: AbortSignal.timeout(2500),
      cache: 'no-store',
      redirect: 'error',
    });
    const args = (await res.json()).named_endpoints?.['/generate_multi']?.parameters;
    return !!args?.find((p: any) => p.parameter_name === 'encoder')?.type?.enum?.includes('Heretic');
  } catch {
    return false;
  }
}

interface StudioSample {
  prompt: string;
  width: number;
  height: number;
  seed: number;
  magic_prompt?: boolean;
  transparent?: boolean;
  match_size?: boolean;
  snapback?: boolean;
}

interface StudioLora {
  path: string;
  strength: number;
}

async function render(id: string, sample: StudioSample, loras: StudioLora[], refs: StudioReference[]) {
  const start = Date.now();
  const { prompt, width, height, seed, magic_prompt = true, transparent = false } = sample;
  const options: RequestInit = { signal: AbortSignal.timeout(600_000), cache: 'no-store', redirect: 'error' };
  const endpoint = CALL + (refs.length ? 'generate_edit' : loras.length ? 'generate_loras' : 'generate_multi');
  const gallery = refs.length ? await uploadReferences(API, refs, options) : [];
  const data = [prompt, gallery, width, height, seed, magic_prompt, 'Heretic', transparent];
  if (refs.length || loras.length) data.push(JSON.stringify(loras.map(({ path, strength }) => ({ path, strength }))));
  if (refs.length) data.push(!!sample.match_size, !!sample.snapback);
  const submit = await fetch(endpoint, {
    ...options,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data }),
  });
  if (refs.length && submit.status === 404)
    throw new Error('Install the Image Studio generate-edit patch and restart Image Studio.');
  const event = submit.ok && (await submit.json()).event_id;
  if (typeof event !== 'string' || !/^[a-f0-9]{32}$/.test(event)) throw new Error('Image Studio rejected the request.');

  // The non-streaming Gradio function emits heartbeats followed by one terminal event.
  const stream = await fetch(endpoint + '/' + event, options);
  if (!stream.ok) throw new Error('Image Studio lost the queued request.');
  const terminal = (await stream.text()).match(/^event: (complete|error)\r?\ndata: (.+)$/m);
  if (!terminal) throw new Error('Image Studio ended the request without a result.');
  const result = JSON.parse(terminal[2]);
  if (terminal[1] === 'error') throw new Error(result?.error || 'Image Studio could not generate this image.');
  if (!result?.[0] && typeof result?.[1] === 'string') {
    throw new Error(JSON.parse(result[1]).error || 'Image Studio could not generate this image.');
  }
  const file = result?.[0]?.path;
  if (typeof file !== 'string' || !/^\/tmp\/gradio\/[a-f0-9]+\/image\.png$/.test(file)) {
    throw new Error('Unexpected Image Studio result path.');
  }
  const image = await fetch(API + '/file=' + file, options);
  if (!image.ok) throw new Error('Could not retrieve the Image Studio PNG.');
  const bytes = Buffer.from(await image.arrayBuffer());
  if (bytes.length < 24 || bytes.readUInt32BE(0) !== 0x89504e47) throw new Error('Invalid Image Studio PNG.');
  const folder = path.join(await getTrainingFolder(), STUDIO_OUTPUTS, id);
  await mkdir(folder, { recursive: true });
  const output = path.join(folder, 'image.png');
  await writeFile(output, bytes, { flag: 'wx' });
  return {
    type: 'result',
    path: output,
    seed,
    width: bytes.readUInt32BE(16),
    height: bytes.readUInt32BE(20),
    kind: 'image',
    ext: 'png',
    steps: 12,
    seconds: (Date.now() - start) / 1000,
  };
}

// Keep one upstream consumer across page reloads. Reattaching must not enqueue a second image.
type StudioRun = { sample: StudioSample; result: Promise<Record<string, unknown>> };
const runs = new Map<string, StudioRun>();

export function startStudioRun(model: any, input: StudioSample, refs: StudioReference[] = []): Response {
  const invalid = (message: string) => new Response(message, { status: 400 });
  if (!input || typeof input.prompt !== 'string' || !input.prompt.trim()) return invalid('Enter a prompt first.');
  const loras: StudioLora[] = model.loras ?? [];
  if (!Array.isArray(loras) || loras.length > 3) return invalid('Select up to three Ideogram LoRAs.');
  if (
    loras.some(l => typeof l?.path !== 'string' || !Number.isFinite(l.strength) || l.strength < -2 || l.strength > 3)
  ) {
    return invalid('Choose a local LoRA and a strength between -2 and 3.');
  }
  const match_size = refs.length > 0 && input.match_size === true;
  const { width, height } = match_size ? refs[0] : input;
  if (
    !match_size &&
    (![width, height].every(n => Number.isInteger(n) && n >= 256 && n <= 4096 && n % 16 === 0) ||
      Math.max(width, height) > 6 * Math.min(width, height))
  ) {
    return invalid('Use multiples of 16 from 256 to 4096, with an aspect ratio up to 6:1.');
  }
  const seed = input.seed === -1 ? randomInt(2 ** 32) : input.seed;
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) return invalid('Invalid seed.');
  const id = 'studio-' + randomUUID();
  const sample = {
    prompt: input.prompt,
    width,
    height,
    seed,
    magic_prompt: input.magic_prompt !== false,
    transparent: input.transparent === true,
    match_size,
    snapback: input.snapback !== false && canSnapback(refs[0], { width, height }, !!input.transparent),
  };
  const result = render(id, sample, loras, refs)
    .catch(e => ({ type: 'error', message: e instanceof TypeError ? offline : e.message }))
    .finally(() => setTimeout(() => runs.delete(id), 120_000).unref());
  runs.set(id, { sample, result });
  return studioStream(id);
}

export function studioStream(id: string): Response {
  const run = runs.get(id);
  if (!run) return new Response('Image Studio request expired.', { status: 404 });
  // Same framing as the native inference engine, without latent previews.
  let detached = false;
  const body = new ReadableStream({
    async start(controller) {
      const send = (header: Record<string, unknown>) => {
        const json = Buffer.from(JSON.stringify({ ...header, request_id: id }));
        const frame = Buffer.alloc(4 + json.length + 8);
        frame.writeUInt32LE(json.length);
        json.copy(frame, 4);
        controller.enqueue(frame);
      };
      send({ type: 'start', model: { arch: 'ideogram4.6:nf4' }, sample: run.sample });
      send({ type: 'status', message: 'Generating in Image Studio · Heretic NF4' });
      const result = await run.result;
      if (detached) return;
      send(result);
      send({ type: 'end', status: result.type === 'result' ? 'done' : 'error' });
      controller.close();
    },
    cancel() {
      detached = true;
    },
  });
  return new Response(body, {
    headers: {
      'Content-Type': 'application/octet-stream',
      'Cache-Control': 'no-store',
      'X-Request-ID': id,
    },
  });
}
