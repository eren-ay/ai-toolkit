'use client';
import { Suspense, useState, useEffect, useRef } from 'react';
import Link from 'next/link';
import { useSearchParams, useRouter } from 'next/navigation';
import { ArrowLeft, Download, Maximize2, X } from 'lucide-react';
import { TopBar, MainContent } from '@/components/layout';
import { Progress, Status, usePilots } from '@/components/FusionJobs';
import { apiClient } from '@/utils/api';
import { characters, linkFor, runTitle, type Loss, type Sample, type Run, type Evidence } from '@/fusion';

const panel = 'border border-gray-700 rounded-lg bg-gray-900';
const input = 'max-w-full bg-gray-800 border border-gray-600 rounded text-sm py-1.5 px-2';
function LossPlot({ history }: { history: Loss[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [field, setField] = useState<'loss' | 'mse' | 'identity' | 'geometry'>('loss');
  const all = history.filter(r => typeof r[field] === 'number');
  const values = all.map(row => row[field] as number);
  const top = Math.max(0.1, ...values) * 1.05;
  const n = history.length;
  const at = (s: number) => Math.max(0, (s - 1) / Math.max(n - 1, 1)) * 640;
  const line = (smoothed: boolean) =>
    values
      .map((v, i) => {
        const recent = values.slice(Math.max(0, i - 4), i + 1);
        const value = smoothed ? recent.reduce((a, b) => a + b, 0) / recent.length : v;
        return (i ? 'L' : 'M') + at(all[i].step) + ' ' + (180 - (value / top) * 175);
      })
      .join(' ');
  const current = (hover === null ? null : all[hover]) ?? all.at(-1);
  return (
    <section className={panel + ' p-3'}>
      <div className="flex flex-wrap items-center justify-between mb-2 gap-2">
        <h2 className="font-semibold">Loss graph</h2>
        <select
          aria-label="Loss metric"
          className={input}
          value={field}
          onChange={e => {
            setField(e.target.value as typeof field);
            setHover(null);
          }}
        >
          <option value="loss">Total loss</option>
          <option value="mse">Unweighted error</option>
          {history.some(h => typeof h.identity === 'number') && (
            <>
              <option value="identity">Face identity</option>
              <option value="geometry">Facial structure</option>
            </>
          )}
        </select>
      </div>
      {current ? (
        <>
          <div className="flex gap-x-4 gap-y-1 text-sm text-gray-300 flex-wrap tabular-nums">
            <b>
              Step {current.step} · {(current[field] as number).toFixed(4)}
            </b>
            <span>{current.seconds.toFixed(2)} s/step</span>
            <span>Noise {current.sigma.toFixed(2)}</span>
          </div>
          <div className="flex items-stretch gap-2 my-2">
            <div className="flex flex-col justify-between text-xs text-gray-400 tabular-nums">
              <span>{top.toFixed(2)}</span>
              <span>{(top / 2).toFixed(2)}</span>
              <span>0</span>
            </div>
            <svg
              className="w-full h-40 min-w-0 touch-pan-y"
              role="img"
              aria-label="Training loss by optimizer step"
              viewBox="0 0 640 185"
              preserveAspectRatio="none"
              onPointerLeave={() => setHover(null)}
              onPointerMove={e => {
                const rect = e.currentTarget.getBoundingClientRect();
                const x = ((e.clientX - rect.left) * 640) / rect.width;
                setHover(
                  all.reduce((a, v, i) => (Math.abs(at(v.step) - x) < Math.abs(at(all[a].step) - x) ? i : a), 0),
                );
              }}
            >
              {[5, 92.5, 180].map(y => (
                <path key={y} d={'M0 ' + y + ' H640'} stroke="currentColor" opacity=".18" />
              ))}
              <path
                d={line(false)}
                stroke="#60a5fa"
                strokeWidth="1.8"
                opacity=".6"
                fill="none"
                vectorEffect="non-scaling-stroke"
              />
              <path d={line(true)} stroke="#0fb897" strokeWidth="2.2" fill="none" vectorEffect="non-scaling-stroke" />
              <path d={'M' + at(current.step) + ' 0 V185'} stroke="currentColor" opacity=".5" strokeDasharray="3 4" />
              <circle
                cx={at(current.step)}
                cy={180 - ((current[field] as number) / top) * 175}
                r="3.5"
                fill="#60a5fa"
              />
            </svg>
          </div>
          <div className="flex justify-between text-xs text-gray-400 pl-10">
            <span>1</span>
            <span className="text-blue-600 dark:text-blue-300">Per step</span>
            <span className="text-emerald-600 dark:text-emerald-300">5-point mean</span>
            <span>{n}</span>
          </div>
        </>
      ) : (
        <p className="text-gray-400 text-sm">Waiting for training data.</p>
      )}
    </section>
  );
}
function Picture({ url, label }: { url: string; label: string }) {
  const [src, setSrc] = useState('');
  const [bad, setBad] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const ac = new AbortController();
    let tmp = '';
    setBad(false);
    setSrc('');
    apiClient
      .get(url, { responseType: 'blob', signal: ac.signal })
      .then(res => {
        if (ac.signal.aborted) return;
        tmp = URL.createObjectURL(res.data);
        setSrc(tmp);
      })
      .catch(() => {
        if (!ac.signal.aborted) setBad(true);
      });
    return () => {
      ac.abort();
      if (tmp) URL.revokeObjectURL(tmp);
    };
  }, [url]);
  return (
    <div className="rounded-md p-1 bg-gray-950 border border-gray-700 min-w-0">
      <button className="group block w-full" disabled={!src} onClick={() => dialog.current?.showModal()}>
        <div className="flex items-center justify-between px-1 mb-1 text-xs font-medium">
          {label}
          <Maximize2 size={12} />
        </div>
        <div className="aspect-[4/5] flex items-center justify-center w-full text-xs">
          {src ? (
            <img alt={label} className="block object-contain w-full h-full" src={src} />
          ) : bad ? (
            'Image unavailable'
          ) : (
            'Loading…'
          )}
        </div>
      </button>
      <dialog
        className="p-0 bg-transparent backdrop:bg-black/90 max-w-[98vw] max-h-[98vh]"
        ref={dialog}
        onClick={() => dialog.current?.close()}
      >
        {src && <img alt={label} className="object-contain w-auto h-auto max-w-[96vw] max-h-[94vh]" src={src} />}
        <button aria-label="Close" className="absolute top-2 right-2 bg-black/70 rounded-full text-white p-2">
          <X size={18} />
        </button>
      </dialog>
    </div>
  );
}
const sceneNames: Record<string, string> = {
  fire: 'Fire · scene',
  add: 'Fire · add setting',
  plain: 'Fire · cutouts',
  remove: 'Fire · remove setting',
  balcony: 'Balcony',
  cut: 'Balcony · cutouts',
  tree: 'Christmas tree',
  street: 'Night walk',
};
const kindNames: Record<string, string> = {
  edit: 'Full reference',
  compact: 'Full + face',
  dual: 'Full + large face',
  zoom: 'Full + same crop',
};
function Samples({ run, images }: { run: Run; images: Sample[] }) {
  const choices = Array.from(new Map(images.map(x => [x.name, x])).values()).sort(
    (a, b) =>
      ['fire', 'add', 'tree', 'balcony'].indexOf(a.scene) - ['fire', 'add', 'tree', 'balcony'].indexOf(b.scene) ||
      a.method.localeCompare(b.method),
  );
  const [requested, choose] = useState('');
  const cur = choices.find(i => i.name === requested) ?? choices[0];
  const versions = cur ? images.filter(i => i.name === cur.name) : [];
  const url = (img: Sample, base = false) =>
    '/api/fusion?' +
    new URLSearchParams({ run: run.name, file: img.name, step: String(img.step), base: base ? '1' : '0' });
  return (
    <section className={panel + ' p-3'}>
      <div className="flex flex-wrap items-center gap-2 justify-between">
        <h2 className="font-semibold">
          Samples{' '}
          <small className="text-gray-400">
            {images.length} / {run.expected}
          </small>
        </h2>
        {cur && (
          <select aria-label="Sample" className={input} value={cur.name} onChange={e => choose(e.target.value)}>
            {choices.map(s => (
              <option key={s.name} value={s.name}>
                {sceneNames[s.scene] ?? s.scene} · {kindNames[s.method] ?? s.method}
              </option>
            ))}
          </select>
        )}
      </div>
      {cur ? (
        <>
          <p className="my-2 text-sm text-gray-300">{cur.prompt}</p>
          <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-2">
            <Picture key={'base' + cur.name} label="Base" url={url(cur, true)} />
            {versions.map(v => (
              <Picture key={v.step + v.name} label={'Step ' + v.step} url={url(v)} />
            ))}
          </div>
          <p className="mt-2 text-xs text-gray-400">
            Seed {cur.seed} · {cur.width} × {cur.height} · Click an image to enlarge
          </p>
        </>
      ) : (
        <p className="mt-2 text-sm text-gray-400">Images appear here as each checkpoint renders.</p>
      )}
    </section>
  );
}
function Checkpoints({ run, detail }: { run: Run; detail: Evidence }) {
  const [error, fail] = useState(false);
  const download = async (file: string) => {
    try {
      fail(false);
      const res = await apiClient.get('/api/fusion', { params: { run: run.name, file }, responseType: 'blob' });
      const tmp = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = tmp;
      a.download = run.name + '-' + file;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(tmp), 30000);
    } catch {
      fail(true);
    }
  };
  return (
    <section className={panel + ' p-3'}>
      <h2 className="font-semibold">Checkpoints</h2>
      {run.recipe.fusion && (
        <p className="text-xs my-2 text-gray-400">
          Fusion weights require the custom reference adapter. Only LoRA files work in the standard LoRA picker.
        </p>
      )}
      {detail.files.length === 0 && <p className="text-sm mt-1 text-gray-400">No checkpoints yet.</p>}
      <div className="grid gap-2 mt-2 sm:grid-cols-2">
        {detail.files.map(f => (
          <button
            key={f.name}
            onClick={() => download(f.name)}
            className="flex items-center gap-2 py-2 px-2 rounded text-sm bg-gray-800 hover:bg-gray-700"
          >
            <Download size={15} />
            <span className="break-all">{f.name}</span>
            <span className="ml-auto text-xs text-gray-400">{(f.size / 1048576).toFixed(1)} MB</span>
          </button>
        ))}
      </div>
      {error && <div role="alert">Download failed. Try again.</div>}
    </section>
  );
}
function View({ name }: { name: string }) {
  const router = useRouter();
  const { data, error } = usePilots(true, name);
  const run = data?.runs.find(r => r.name === data?.selected);
  const d = data?.detail;
  return (
    <>
      <TopBar>
        <Link className="flex items-center gap-2 text-sm mr-4" href="/jobs">
          <ArrowLeft size={16} />
          Queue
        </Link>
        <h1 className="text-base sm:text-lg">Character training</h1>
        <small className="ml-auto hidden sm:inline text-gray-400">Read-only · Updates every 4s</small>
      </TopBar>
      <MainContent belowTopBar>
        <div className="max-w-6xl mx-auto flex flex-col gap-3 pb-6">
          {error && (
            <p role="alert" className="text-orange-500">
              Unable to refresh. Retrying…
            </p>
          )}
          {!run && !error && <p className="text-sm">{data ? 'No registered training runs.' : 'Loading…'}</p>}
          {run && d && (
            <>
              <section className={panel + ' p-3'}>
                <div className="flex gap-3 flex-wrap justify-between items-center">
                  <select
                    className={input + ' flex-1 sm:flex-none'}
                    aria-label="Run"
                    value={name}
                    onChange={e => router.replace(linkFor(e.target.value), { scroll: false })}
                  >
                    <option value="">Follow latest run</option>
                    {data?.runs.map(r => (
                      <option key={r.name} value={r.name}>
                        {r.name} · {characters(r)} · {r.state}
                      </option>
                    ))}
                  </select>
                  <Status run={run} />
                </div>
                <h2 className="mt-3 font-semibold">
                  {runTitle(run)} · {characters(run)}
                </h2>
                <div className="text-sm text-gray-400 mt-1">{run.name} · Ideogram 4.6 Heretic NF4 · GPU 0</div>
                <div className="flex flex-wrap justify-between gap-1 mt-3 text-sm tabular-nums">
                  <span>
                    Step {run.step} / {run.total}
                  </span>
                  <span>Loss {run.loss?.toFixed(4) ?? '—'}</span>
                  <span>
                    {run.recipe.lora
                      ? 'Rank ' + run.recipe.rank + ' · LR ' + run.recipe.lr
                      : 'Adapter LR ' + run.recipe.lr_ref}
                  </span>
                </div>
                <Progress run={run} />
              </section>
              <Samples run={run} images={d.images} />
              <LossPlot key={run.name} history={d.history} />
              <Checkpoints run={run} detail={d} />
              <details className={panel + ' p-3 text-sm'}>
                <summary className="cursor-pointer">Training settings</summary>
                <pre className="mt-2 text-xs overflow-auto">{JSON.stringify(run.recipe, null, 2)}</pre>
              </details>
              <p className="text-xs text-gray-400">
                This trainer runs outside the queue. The loss graph tracks training error. Use the samples to judge
                facial consistency.
              </p>
            </>
          )}
        </div>
      </MainContent>
    </>
  );
}
function SelectRun() {
  const search = useSearchParams();
  const name = search.get('run') ?? '';
  return <View key={name} name={name} />;
}
export default function Page() {
  return (
    <Suspense fallback={null}>
      <SelectRun />
    </Suspense>
  );
}
