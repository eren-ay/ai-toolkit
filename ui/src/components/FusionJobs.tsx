'use client';
import Link from 'next/link';
import { useState } from 'react';
import { Activity, ChevronDown, ChevronRight } from 'lucide-react';
import usePollLoop from '@/hooks/usePollLoop';
import { apiClient } from '@/utils/api';
import { characters, linkFor, runTitle, type Monitor, type Run } from '@/fusion';

export function usePilots(detail = false, name = '') {
  const [data, setData] = useState<Monitor>();
  const [error, setError] = useState(false);
  usePollLoop(
    async () => {
      try {
        const res = await apiClient.get<Monitor>('/api/fusion', {
          params: { detail: detail ? '1' : '0', run: name || undefined },
        });
        setData(res.data);
        setError(false);
      } catch {
        setError(true);
      }
    },
    4000,
    [detail, name],
  );
  return { data, error };
}
export function Progress({ run: r }: { run: Run }) {
  return (
    <div
      className="mt-2 w-full h-1.5 bg-gray-700 rounded overflow-hidden"
      role="progressbar"
      aria-label={r.name + ' steps'}
      aria-valuenow={r.step}
      aria-valuemin={0}
      aria-valuemax={r.total}
    >
      <div
        className={'h-full transition-all ' + (r.active ? 'bg-sky-400' : 'bg-emerald-500')}
        style={{ width: (100 * r.step) / r.total + '%' }}
      />
    </div>
  );
}
export function Status({ run: r }: { run: Run }) {
  return (
    <span
      className={
        'inline-flex gap-1.5 items-center text-xs ' +
        (r.active
          ? 'text-sky-600 dark:text-sky-300'
          : r.state === 'Complete'
            ? 'text-emerald-600 dark:text-emerald-300'
            : r.state === 'Interrupted'
              ? 'text-amber-600 dark:text-amber-300'
              : 'text-gray-400')
      }
    >
      <span className={'inline-block rounded-full w-2 h-2 bg-current ' + (r.active ? 'animate-pulse' : '')} />
      {r.state}
    </span>
  );
}
export default function FusionJobs({ onlyActive = false }: { onlyActive?: boolean }) {
  const { data, error } = usePilots();
  const [expanded, setExpanded] = useState(false);
  const runs = data?.runs ?? [];
  const focus = runs.find(r => r.name === data?.selected);
  if (!focus || (onlyActive && !focus.active)) return null;
  const rows = expanded ? runs : [focus];
  const done = runs.filter(r => r.state === 'Complete').length;
  return (
    <section
      aria-label="Character training"
      className="mb-4 rounded-lg border border-gray-700 overflow-hidden text-gray-100"
    >
      <div className="flex flex-wrap items-center gap-2 px-3 py-2 bg-gray-800">
        <Activity className="text-sky-500 shrink-0" size={16} />
        <Link href={linkFor()} className="text-sm font-semibold hover:underline">
          Character training
        </Link>
        <span className="text-xs text-gray-400">
          {done}/{runs.length} complete {error ? '· refresh failed' : ''}
        </span>
        {!onlyActive && (
          <button
            className="ml-auto flex items-center gap-1 text-xs px-2 py-1 rounded hover:bg-gray-700"
            onClick={() => setExpanded(!expanded)}
            aria-expanded={expanded}
          >
            {expanded ? 'Collapse' : 'All runs'} <ChevronDown className={expanded ? 'rotate-180' : ''} size={15} />
          </button>
        )}
      </div>
      {rows.map(r => (
        <Link
          href={linkFor(r.name)}
          key={r.name}
          className="flex gap-3 items-center px-3 py-2.5 border-t border-gray-700 bg-gray-900 hover:bg-gray-800"
        >
          <div className="flex-1 min-w-0">
            <div className="text-sm font-semibold">{runTitle(r)}</div>
            <div className="mt-1 flex items-center flex-wrap gap-x-2 text-xs text-gray-400">
              <Status run={r} />
              <span>{characters(r)}</span>
              <span>{r.samples} samples</span>
            </div>
          </div>
          <div className="min-w-[110px] sm:w-1/3">
            <div className="flex gap-2 justify-between items-center flex-wrap text-xs tabular-nums">
              <span>
                {r.step} / {r.total} steps
              </span>
              {r.loss !== null && <span className="text-gray-400 hidden sm:inline">Loss {r.loss.toFixed(4)}</span>}
            </div>
            <Progress run={r} />
          </div>
          <ChevronRight size={17} className="text-gray-400" />
        </Link>
      ))}
      {!onlyActive && (
        <div className="px-3 py-1.5 text-xs text-gray-400 border-t border-gray-700 flex gap-2 flex-wrap">
          Ideogram 4.6 NF4 · External trainer · Read-only
          <Link className="ml-auto text-sky-600 dark:text-sky-300 hover:underline" href={linkFor()}>
            Open monitor →
          </Link>
        </div>
      )}
    </section>
  );
}
