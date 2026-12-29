'use client';

import React, { useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowUp, GripVertical, ImagePlus, X } from 'lucide-react';
import { Checkbox } from '@/components/formInputs';
import { ImageSize, MAX_REFERENCES, MAX_REFERENCE_BYTES, REFERENCE_TYPES, referenceIssue } from '@/studioReferences';

export type Reference = ImageSize & { file: File; id: string };

function Thumbnail({ file }: { file: File }) {
  const [url, setUrl] = useState('');
  useEffect(() => {
    const src = URL.createObjectURL(file);
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [file]);
  return url ? (
    <img src={url} alt="" draggable={false} className="h-12 w-12 shrink-0 rounded bg-gray-950 object-contain" />
  ) : null;
}

async function inspect(file: File): Promise<Reference> {
  if (!REFERENCE_TYPES.includes(file.type) || !file.size || file.size > MAX_REFERENCE_BYTES) {
    throw new Error('Use PNG, JPEG or WebP files up to 16 MiB each.');
  }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return { file, id: url, width: image.naturalWidth, height: image.naturalHeight };
  } catch {
    throw new Error(`Cannot open ${file.name}. Try another image.`);
  } finally {
    URL.revokeObjectURL(url);
  }
}

interface Props {
  items: Reference[];
  onChange: (items: Reference[]) => void;
  onMention: (number: number) => void;
  onReading: (reading: boolean) => void;
  disabled: boolean;
  match: boolean;
  onMatch: (match: boolean) => void;
  snapback: boolean;
  onSnapback: (snapback: boolean) => void;
  eligible: boolean;
  transparent: boolean;
}

export default function StudioReferences({
  items,
  onChange,
  onMention,
  onReading,
  disabled,
  match,
  onMatch,
  snapback,
  onSnapback,
  eligible,
  transparent,
}: Props) {
  const picker = useRef<HTMLInputElement>(null);
  const dragged = useRef<number | null>(null);
  const [target, setTarget] = useState<number | null>(null);
  const [error, setError] = useState('');
  const [hover, setHover] = useState(false);
  const full = items.length >= MAX_REFERENCES;

  async function add(files: File[]) {
    if (disabled || !files.length) return;
    if (files.length + items.length > MAX_REFERENCES) {
      setError('Use up to four references.');
      return;
    }
    onReading(true);
    try {
      const next = [...items, ...(await Promise.all(files.map(inspect)))];
      const issue = referenceIssue(next);
      if (issue) throw new Error(issue);
      setError('');
      onChange(next);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not read these images.');
    } finally {
      onReading(false);
    }
  }

  function move(from: number, to: number) {
    if (disabled || from === to || to < 0 || to >= items.length) return;
    const next = [...items];
    next.splice(to, 0, ...next.splice(from, 1));
    onChange(next);
  }

  const icon =
    'rounded p-1 text-gray-400 hover:bg-gray-700 hover:text-white disabled:opacity-25 disabled:hover:bg-transparent';
  return (
    <div
      className="space-y-2 text-xs"
      onDragOver={e => {
        if (e.dataTransfer.types.includes('Files')) {
          e.preventDefault();
          setHover(true);
        }
      }}
      onDragLeave={e => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setHover(false);
      }}
      onDrop={e => {
        e.preventDefault();
        setHover(false);
        void add(Array.from(e.dataTransfer.files));
      }}
      onPaste={e => {
        if (e.clipboardData.files.length) void add(Array.from(e.clipboardData.files));
      }}
    >
      <input
        type="file"
        ref={picker}
        multiple
        accept={REFERENCE_TYPES.join(',')}
        className="hidden"
        aria-label="Choose reference images"
        disabled={disabled || full}
        onChange={e => {
          void add(Array.from(e.target.files ?? []));
          e.target.value = '';
        }}
      />
      {items.map((item, i) => (
        <div
          key={item.id}
          draggable={!disabled}
          className={`flex items-center gap-1 rounded-lg border p-1 ${target === i ? 'border-blue-400 bg-blue-950' : 'border-gray-700 bg-gray-950/50'}`}
          onDragStart={e => {
            dragged.current = i;
            e.dataTransfer.effectAllowed = 'move';
            e.dataTransfer.setData('text/plain', '@' + (i + 1));
          }}
          onDragOver={e => {
            if (dragged.current !== null) {
              e.preventDefault();
              setTarget(i);
            }
          }}
          onDragEnd={() => {
            dragged.current = null;
            setTarget(null);
          }}
          onDrop={e => {
            if (dragged.current === null) return;
            e.preventDefault();
            e.stopPropagation();
            move(dragged.current, i);
            dragged.current = null;
            setTarget(null);
          }}
        >
          <GripVertical size={14} className="shrink-0 cursor-grab text-gray-500" />
          <Thumbnail file={item.file} />
          <div className="min-w-0 flex-1 px-1">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                className="font-semibold text-blue-400 hover:underline"
                disabled={disabled}
                onClick={() => onMention(i + 1)}
                title="Insert into prompt"
              >
                @{i + 1}
              </button>
              <span className="truncate text-gray-200" title={item.file.name}>
                {item.file.name}
              </span>
            </div>
            <div className="mt-1 text-[11px] text-gray-400">
              {item.width} × {item.height}
            </div>
          </div>
          <button
            type="button"
            className={icon}
            disabled={disabled || !i}
            aria-label={`Move image ${i + 1} up`}
            onClick={() => move(i, i - 1)}
          >
            <ArrowUp size={14} />
          </button>
          <button
            type="button"
            className={icon}
            disabled={disabled || i === items.length - 1}
            aria-label={`Move image ${i + 1} down`}
            onClick={() => move(i, i + 1)}
          >
            <ArrowDown size={14} />
          </button>
          <button
            type="button"
            className={icon}
            disabled={disabled}
            aria-label={`Remove image ${i + 1}`}
            onClick={() => {
              setError('');
              onChange(items.filter(x => x.id !== item.id));
            }}
          >
            <X size={15} />
          </button>
        </div>
      ))}
      {!full && (
        <button
          type="button"
          disabled={disabled}
          onClick={() => picker.current?.click()}
          className={`flex w-full items-center justify-center gap-2 rounded-lg border border-dashed px-2 py-3 transition-colors hover:border-blue-400 hover:bg-blue-950/30 ${hover ? 'border-blue-400 bg-blue-950' : 'border-gray-600 bg-gray-950/40'}`}
        >
          <ImagePlus size={17} className="text-blue-400" />
          <span className="text-gray-200">{items.length ? 'Add more images' : 'Drop images or browse'}</span>
        </button>
      )}
      {error && (
        <p role="alert" className="text-red-400">
          {error}
        </p>
      )}
      {items.length ? (
        <>
          <p className="text-[11px] text-gray-400">
            Drag to reorder. Click @1 or @2 to insert its number in the prompt.
          </p>
          <div className="space-y-2 border-t border-gray-800 pt-2">
            <Checkbox
              label={`Match @1 · ${items[0].width} × ${items[0].height}`}
              checked={match}
              disabled={disabled}
              onChange={onMatch}
            />
            <Checkbox
              label="Snapback"
              checked={eligible && snapback}
              disabled={disabled || !eligible}
              onChange={onSnapback}
            />
            <p className="text-[11px] leading-4 text-gray-400">
              {transparent
                ? 'Turn off Transparent PNG to use Snapback.'
                : !eligible
                  ? 'Match the size of @1 to enable Snapback.'
                  : 'Restore unchanged areas from @1. Turn off for a full restyle.'}
            </p>
          </div>
        </>
      ) : (
        <p className="text-[11px] text-gray-400">PNG, JPEG or WebP · 16 MiB each · 256 px minimum</p>
      )}
    </div>
  );
}
