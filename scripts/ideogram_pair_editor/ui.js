'use strict';
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const button = (label, fn, cls) => {
  let e = el('button', label, cls);
  e.onclick = fn;
  return e;
};
const keys = [
  'high_level_instruction',
  'content_change_instructions',
  'content_that_stay_the_same',
  'style_change_instructions',
  'style_that_stay_the_same',
];
const labels = [
  'High-level instruction',
  'Content changes',
  'Keep unchanged',
  'Style changes',
  'Preserve style',
];
const types = [
  '',
  'character_reference:character_modify',
  'character_reference:character_same',
  'color_palette',
  'style_reference',
];
const blank = () => ({ instruction_caption: Object.fromEntries(keys.map((k, i) => [k, i ? [] : ''])) });
const modeNames = { scene: 'Scene', cutout: 'Cutout' };
const viewCode = (pair) =>
  JSON.parse(pair.variant)
    .map((v) => (v?.cutout ? 'cutout' : 'scene'))
    .join('-');
const viewLabel = (code) =>
  code
    .split('-')
    .map((v) => modeNames[v])
    .join(' → ');
const sideIndex = (k) => (k === 'ref' ? 0 : 1);
let views = 'scene-scene';
function modes(p, k, state = data) {
  const mask = state.choices[p]?.subjects?.[k];
  return mask?.both ? ['scene', 'cutout'] : [mask?.enabled ? 'cutout' : 'scene'];
}
function combinations(a, b, state = data) {
  return modes(a, 'ref', state).flatMap((x) =>
    modes(b, 'target', state)
      .filter((y) => a !== b || x !== y)
      .map((y) => x + '-' + y),
  );
}
function currentMode(p, k) {
  if (p === (k === 'ref' ? ref : target)) return views.split('-')[sideIndex(k)];
  return modes(p, k)[0];
}
const currentPair = (p) => p.ref === ref && p.target === target && p.variant === variant();
function openRecord(p) {
  return choose(p.ref.split('/')[0], p.ref, p.target, false, p.focus, dest, viewCode(p));
}
const src = (p, k, mode = currentMode(p, k)) => {
  const c = data.choices[p];
  const path = p.split('/').map(encodeURIComponent).join('/');
  return k
    ? '/crop/' + k + '/' + path + '?v=' + (c?.updated || 0) + '&cutout=' + (mode === 'cutout')
    : '/image/' + path;
};
function allowed(p, k, state = data) {
  return ['unset', 'both', k].includes(state.choices[p]?.role || 'unset');
}
function view(p, k) {
  const c = data.choices[p],
    box = c?.[k] || null;
  const clean = c?.['clean_' + k];
  const selected = c?.subjects?.[k];
  if (currentMode(p, k) !== 'cutout' && !clean) return box;
  const settings = clean ? { box, clean } : { box };
  if (currentMode(p, k) === 'cutout') {
    settings.cutout = selected.token;
    if ((selected.threshold ?? 50) !== 50) settings.threshold = selected.threshold;
  }
  return settings;
}
const variant = () => JSON.stringify([view(ref, 'ref'), view(target, 'target')]);
function drafts() {
  return data.pairs
    .filter((p) => p.selected && !p.approved)
    .sort((a, b) => a.target.localeCompare(b.target) || a.ref.localeCompare(b.ref));
}
function firstPair(d) {
  const rows = data.images[d];
  const records = byGroup(d);
  const saved =
    records.find((p) => p.selected && !p.approved) || records.find((p) => p.selected) || records[0];
  if (saved) return [saved.ref, saved.target, viewCode(saved)];
  const ordered = [...rows].sort(
    (a, b) =>
      Number(!data.choices[a]?.role || data.choices[a].role === 'unset') -
      Number(!data.choices[b]?.role || data.choices[b].role === 'unset'),
  );
  for (const r of ordered.filter((p) => allowed(p, 'ref'))) {
    const t = ordered.find((p) => p !== r && allowed(p, 'target'));
    if (t) return [r, t];
  }
  const same = ordered.find((p) => allowed(p, 'ref') && allowed(p, 'target') && combinations(p, p).length);
  if (same) return [same, same];
}
$('nextDraft').onclick = tryRun(async () => {
  if (busy) return;
  const latest = await api('/state');
  if (JSON.stringify(latest.choices) !== JSON.stringify(data.choices))
    return toast('Selections changed. Save your edits and refresh Review.');
  data.pairs = latest.pairs;
  const queue = drafts();
  const i = queue.findIndex(currentPair);
  const next = queue[(i + 1) % queue.length];
  if (!next || (queue.length === 1 && i === 0))
    return toast(i === 0 ? 'This is the last selected draft.' : 'No more selected drafts to review.');
  openRecord(next);
});

const base = (p) => p.split('/')[1];
let data,
  group,
  ref,
  target,
  dest = 'target',
  doc,
  record,
  dirty = false,
  raw = false,
  proposal = null,
  busy = false,
  timer;
const approved = () => data.pairs.filter((p) => p.approved);
const heldOut = (pair) => !!data.splits[pair.ref.split('/')[0]];
const skipTraining = (pair) => !heldOut(pair) && viewCode(pair).endsWith('-cutout');
const files = () => data.images[group];
const byGroup = (d) => data.pairs.filter((p) => p.ref.startsWith(d + '/'));
function toast(s) {
  $('toast').textContent = s;
  $('toast').hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => ($('toast').hidden = true), 4800);
}
async function api(path, body) {
  const res = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Pair-Editor': '1' },
          body: JSON.stringify(body),
        },
  );
  const r = await res.json();
  if (!res.ok) throw Error(typeof r.detail === 'string' ? r.detail : 'Check your inputs and try again.');
  // The editor may still be running a batch from before protection was added.
  if (path === '/state') {
    for (const p of r.pairs) {
      if (p.focus === 'manual' && p.protected === undefined) {
        p.protected = p.legacyManual = true;
        p.focus = 'auto';
      }
    }
  }
  return r;
}
function tryRun(fn) {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (e) {
      toast(e.message);
    }
  };
}
function modal(title, zoom = false) {
  $('title').textContent = title;
  $('panel').replaceChildren();
  $('modal').scrollTop = 0;
  $('modal').scrollLeft = 0;
  $('modal').style.width = zoom ? 'min(90vw,1100px)' : '';
  if (!$('modal').open) $('modal').showModal();
  return $('panel');
}
$('close').onclick = () => $('modal').close();
// Keep the same editing controls mounted, including any unfinished raw JSON.
const textSizeKey = 'pair-studio-text-adjustment';
let adjustment = Number(localStorage.getItem(textSizeKey)) || 0;
function sizePrompt(delta) {
  adjustment = Math.min(6, Math.max(-2, adjustment + delta));
  document.body.style.setProperty('--text-adjustment', adjustment + 'px');
  $('smaller').disabled = adjustment <= -2;
  $('larger').disabled = adjustment >= 6;
  if (delta) localStorage.setItem(textSizeKey, adjustment);
}
sizePrompt(0);
$('larger').onclick = () => sizePrompt(1);
$('smaller').onclick = () => sizePrompt(-1);
const expandPrompt = $('expandPrompt');
let previousScroll = 0;
function togglePrompt() {
  const expanded = !document.body.classList.contains('reading');
  if (expanded) previousScroll = window.scrollY;
  document.body.classList.toggle('reading', expanded);
  expandPrompt.setAttribute('aria-expanded', String(expanded));
  expandPrompt.querySelector('span').textContent = expanded ? 'Restore' : 'Expand';
  expandPrompt.title = expanded ? 'Restore image comparison (Esc)' : 'Expand prompt and Muse feedback';
  expandPrompt
    .querySelector('path')
    .setAttribute(
      'd',
      expanded ? 'M3 8h5V3m4 0v5h5m0 4h-5v5m-4 0v-5H3' : 'M3 8V3h5m4 0h5v5m0 4v5h-5m-4 0H3v-5',
    );
  if (!expanded) window.scrollTo(0, previousScroll);
}
expandPrompt.onclick = togglePrompt;
window.addEventListener('keydown', (e) => {
  if (
    e.key === 'Escape' &&
    !$('modal').open &&
    !e.defaultPrevented &&
    document.body.classList.contains('reading')
  )
    togglePrompt();
});
function status() {
  $('state').textContent = proposal
    ? 'Review'
    : dirty
      ? 'Edited'
      : record?.approved
        ? 'Approved'
        : record
          ? 'Draft'
          : 'New';
  $('count').textContent = approved().length;
  $('nextDraft').textContent = 'Next draft · ' + drafts().length + ' →';
  $('nextDraft').title = 'Unapproved drafts with both roles selected across all characters';
  $('proposals').hidden = !proposal;
  $('engine').classList.toggle('live', data.running);
  $('actions').hidden = !!proposal;
  $('manualNotice').hidden = !record?.protected;
  $('manualNotice').textContent = record?.legacyManual
    ? 'Protected from Muse. Approval is available now. Manual text edits need an editor restart after the batch.'
    : 'Manual draft · Protected from Muse. You can edit the prompt by hand.';
  $('composer').hidden = !!record?.protected;
  $('ask').disabled = busy || !!proposal || !!record?.protected;
  $('focus').disabled = busy || !!proposal;
  $('ask').querySelector('span').textContent = busy
    ? 'Working…'
    : record || dirty
      ? 'Ask Muse'
      : 'Draft with Muse';
  $('magicOption').hidden = busy || !!proposal;
  $('context').textContent = busy ? 'Preparing Muse…' : '';
  $('proposalSource').textContent = $('magicPrompt').checked ? 'Muse + Magic Prompt' : 'Muse only';
  $('approve').disabled = busy || !!proposal || !!(record?.approved && !dirty);
  $('save').disabled = busy || !!proposal || !!(record && !record.approved && !dirty);
  $('save').textContent = record?.approved ? 'Move to draft' : 'Save draft';
  $('fields').classList.toggle('on', !raw);
  $('raw').classList.toggle('on', raw);
}
function change() {
  dirty = true;
  status();
}
function area(v, on, label, cls) {
  const t = el('textarea', null, cls);
  t.readOnly = !!record?.legacyManual;
  t.value = v;
  t.setAttribute('aria-label', label);
  if (!cls) t.rows = Math.min(6, Math.max(2, Math.ceil(v.length / 43)));
  t.oninput = () => {
    on(t.value);
    change();
  };
  return t;
}
function drawForm() {
  const box = $('form');
  box.replaceChildren();
  if (raw) {
    box.append(area(JSON.stringify(doc, null, 2), () => {}, 'Instruction caption JSON', 'code'));
    status();
    return;
  }
  const ic = doc.instruction_caption;
  keys.forEach((k, i) => {
    const section = el('div', null, 'section'),
      head = el('div', null, 'row');
    head.append(el('span', labels[i]), el('div', null, 'grow'));
    section.append(head);
    box.append(section);
    if (!i) {
      const field = area(ic[k], (s) => (ic[k] = s), labels[i]);
      field.placeholder = 'Describe the edit or ask Muse to draft it.';
      section.append(field);
      return;
    }
    const plus = button('+', () => {
      ic[k].push({ type: types[i], desc: '' });
      change();
      drawForm();
      box.querySelectorAll('.section')[i].querySelector('.entry:last-child textarea')?.focus();
    });
    plus.title = 'Add entry to ' + labels[i];
    plus.disabled = !!record?.legacyManual;
    head.append(plus);
    if (!ic[k].length) section.classList.add('empty');
    ic[k].forEach((row, j) => {
      const entry = el('div', null, 'entry'),
        h = el('div', null, 'row'),
        type = el('input');
      type.setAttribute('aria-label', labels[i] + ' type ' + (j + 1));
      type.value = row.type;
      type.readOnly = !!record?.legacyManual;
      type.oninput = () => {
        row.type = type.value;
        change();
      };
      const rm = button('×', () => {
        ic[k].splice(j, 1);
        change();
        drawForm();
      });
      rm.title = 'Remove entry';
      rm.disabled = !!record?.legacyManual;
      h.append(type, rm);
      entry.append(
        h,
        area(row.desc, (v) => (row.desc = v), labels[i] + ' ' + (j + 1)),
      );
      section.append(entry);
    });
  });
  status();
}
function read() {
  if (raw) {
    const temp = JSON.parse($('form').querySelector('textarea').value),
      c = temp?.instruction_caption;
    if (
      !c ||
      Object.keys(temp).length !== 1 ||
      Object.keys(c).length !== 5 ||
      typeof c[keys[0]] !== 'string' ||
      !keys
        .slice(1)
        .every(
          (k) =>
            Array.isArray(c[k]) &&
            c[k].every(
              (e) => typeof e?.type === 'string' && typeof e.desc === 'string' && Object.keys(e).length === 2,
            ),
        )
    )
      throw Error('Check the five instruction fields and entry types in the JSON.');
    doc = temp;
  }
  return doc;
}
$('raw').onclick = () => {
  if (!raw) {
    raw = true;
    drawForm();
  }
};
$('fields').onclick = tryRun(() => {
  if (raw) {
    read();
    raw = false;
    drawForm();
  }
});
let switching = false;
async function choose(d, a, b, force = false, focus = null, destination = dest, requested = null) {
  if (switching) return;
  if (busy) return toast('Wait for Muse to finish.');
  if (
    !force &&
    (dirty || proposal || $('note').value) &&
    !confirm('Discard the unsaved edits and feedback for this pair?')
  )
    return;
  if (group) {
    endThumbDrag();
    switching = true;
    const panel = document.querySelector('main > aside');
    panel.inert = true;
    try {
      const latest = await api('/state');
      if (
        a &&
        (!latest.images[d]?.includes(a) ||
          !latest.images[d].includes(b) ||
          !combinations(a, b, latest).length ||
          !allowed(a, 'ref', latest) ||
          !allowed(b, 'target', latest))
      )
        return toast('That pair is unavailable. Check roles in Select images.');
      data = latest;
    } catch (e) {
      return toast(e.message);
    } finally {
      switching = false;
      panel.inert = false;
    }
  }
  const rows = data.images[d];

  if (!a) {
    const pair = firstPair(d);
    if (!pair) return toast('Select a reference and a target, or a scene and cutout for one image.');
    [a, b, requested] = pair;
  }
  if (!allowed(a, 'ref') || !allowed(b, 'target')) return toast('This role is disabled in Select images.');
  const options = combinations(a, b);
  if (!options.length) return toast('Choose a scene and a cutout for a same-image edit.');
  const candidates = data.pairs.filter((p) => p.ref === a && p.target === b);
  const preferred = [currentMode(a, 'ref'), currentMode(b, 'target')].join('-');
  if (requested && !options.includes(requested))
    toast('That version is no longer selected. Showing an available version.');
  const matches = (code) =>
    (a !== ref || code.split('-')[0] === currentMode(a, 'ref')) &&
    (b !== target || code.split('-')[1] === currentMode(b, 'target'));
  const existing = candidates.find((p) => matches(viewCode(p)));
  views = options.includes(requested)
    ? requested
    : existing
      ? viewCode(existing)
      : options.includes(preferred)
        ? preferred
        : options.find(matches) || options[0];
  $('swap').disabled = !allowed(b, 'ref') || !allowed(a, 'target') || (a === b && options.length < 2);
  group = d;
  ref = a;
  target = b;
  record = data.pairs.find(currentPair);
  doc = structuredClone(record?.doc || blank());
  $('focus').value = record?.focus || (a === b ? 'scene' : focus) || 'auto';
  if (!$('focus').value) $('focus').value = 'auto';
  dirty = false;
  proposal = null;
  $('note').value = '';
  history.replaceState(
    null,
    '',
    '/editor?' + new URLSearchParams({ ref, target, views, focus: $('focus').value }),
  );
  localStorage.setItem('pair-studio-current', JSON.stringify([group, ref, target, views]));
  $('folders').replaceChildren();
  for (const [name, imgs] of Object.entries(data.images)) {
    const tab = button(
      name.replace('char-', 'Char '),
      () => {
        if (name !== group) choose(name);
      },
      name === group ? 'on' : '',
    );
    tab.append(el('small', imgs.length));
    tab.title = data.styles[name];
    $('folders').append(tab);
  }
  $('group').textContent = 'Character ' + d.split('-')[1];
  $('style').textContent = data.styles[d] + ' · ' + (data.splits[d] ? 'Holdout' : 'Training');
  $('saved').textContent = 'Saved pairs · ' + byGroup(d).length;
  for (const [side, p] of [
    ['left', ref],
    ['right', target],
  ]) {
    const card = $(side),
      image = card.querySelector('img');
    const k = side === 'left' ? 'ref' : 'target';
    image.src = src(p, k);
    const version =
      data.choices[p]?.clean_ref || data.choices[p]?.clean_target
        ? view(p, k)?.clean
          ? 'Cleaned · '
          : 'Original · '
        : '';
    const maskLabel = modeNames[currentMode(p, k)] + ' · ';
    card.querySelector('small').textContent =
      maskLabel + version + (data.choices[p]?.[k] ? 'Cropped · ' : '') + base(p);
    image.draggable = false;
    image.onclick = card.querySelector('.zoom').onclick = () => zoomImage(p, k);
  }
  renderVersions();
  const before = $('strip').scrollLeft;
  $('strip').replaceChildren();
  rows.forEach((p) => {
    const thumb = button(
      null,
      () => zoomImage(p, thumb.dataset.side, true),
      p === ref && p === target ? 'ref target' : p === ref ? 'ref' : p === target ? 'target' : '',
    );
    thumb.title = base(p);
    const im = el('img');
    im.loading = 'lazy';
    im.alt = base(p);
    im.draggable = false;
    attachDrag(thumb, p);
    im.src = src(p, p === ref ? 'ref' : p === target ? 'target' : dest);
    thumb.append(im);
    if (p === ref || p === target) thumb.append(el('b', ref === target ? '01+02' : p === ref ? '01' : '02'));
    $('strip').append(thumb);
  });
  $('strip').scrollLeft = before;
  setDest(destination);
  drawForm();
  $('form').scrollTop = 0;
}
function renderVersions() {
  const options = combinations(ref, target);
  for (const [side, k] of [
    ['left', 'ref'],
    ['right', 'target'],
  ]) {
    const card = $(side);
    let tabs = card.querySelector('.viewTabs');
    if (!tabs) {
      tabs = el('div', null, 'segments viewTabs');
      tabs.setAttribute('role', 'group');
      tabs.setAttribute('aria-label', k === 'ref' ? 'Reference versions' : 'Target versions');
      card.querySelector('.zoom').before(tabs);
    }
    tabs.replaceChildren();
    const idx = sideIndex(k);
    const p = idx === 0 ? ref : target;
    if (!data.choices[p]?.subjects?.[k]) {
      const link = el('a', '+ Mask', 'addMask');
      link.title = 'Select a character with SAM and keep both versions';
      link.setAttribute('aria-label', 'Add mask for ' + (idx === 0 ? 'reference' : 'target'));
      link.href = '/ideogram?' + new URLSearchParams({ image: p, mask: k, ref, target, views });
      tabs.append(link);
      continue;
    }
    for (const mode of ['scene', 'cutout']) {
      const active = currentMode(p, k) === mode;
      const code = options.find(
        (code) =>
          code.split('-')[idx] === mode &&
          (ref === target || code.split('-')[1 - idx] === views.split('-')[1 - idx]),
      );
      const saved = data.pairs.find(
        (row) => row.ref === ref && row.target === target && viewCode(row) === code,
      );
      const b = button(
        modeNames[mode],
        () => {
          if (!code || active) return;
          choose(group, ref, target, false, $('focus').value, k, code);
        },
        active ? 'on' : '',
      );
      b.setAttribute('aria-pressed', String(active));
      b.disabled = !code;
      const status = saved?.approved ? 'Approved' : saved ? 'Draft' : 'New';
      b.title = code ? viewLabel(code) + ' · ' + status : 'Enable Both in Select images to use this version';
      if (saved) b.dataset.status = status;
      tabs.append(b);
    }
  }
}
function setDest(v) {
  dest = v;
  const image = v === 'ref' ? ref : target;
  const params = new URLSearchParams({image});
  if (image && view(image, v)) params.set('view', v + '-' + currentMode(image, v));
  document.querySelector('.descriptionLink').href = '/descriptions?' + params;
  files().forEach((p, i) => {
    const thumb = $('strip').children[i];
    const image = thumb.querySelector('img');
    thumb.dataset.side =
      p === ref && p === target
        ? v
        : p === ref
          ? 'ref'
          : p === target
            ? 'target'
            : allowed(p, v)
              ? v
              : v === 'ref'
                ? 'target'
                : 'ref';
    const url = src(p, thumb.dataset.side);
    if (image.getAttribute('src') !== url) image.src = url;
    thumb.disabled = !allowed(p, 'ref') && !allowed(p, 'target');
    const pending =
      p === (v === 'ref' ? ref : target)
        ? record
        : data.pairs.find((pair) =>
            v === 'ref'
              ? pair.ref === p &&
                pair.target === target &&
                viewCode(pair).split('-')[1] === currentMode(target, 'target')
              : pair.ref === ref &&
                pair.target === p &&
                viewCode(pair).split('-')[0] === currentMode(ref, 'ref'),
          );
    thumb.classList.toggle('hasDraft', !!pending);
    thumb.title =
      base(p) +
      (thumb.disabled
        ? ' · Skipped'
        : pending
          ? pending.approved
            ? ' · Approved pair'
            : ' · Draft saved'
          : ' · Click to zoom or drag to either image');
  });
  for (const id of ['ref', 'target']) $(id).classList.toggle('on', id === v);
  $('browseRole').textContent = v === 'ref' ? 'Reference' : 'Target';
  $('total').textContent = files().indexOf(dest === 'ref' ? ref : target) + 1 + ' / ' + files().length;
  const strip = $('strip');
  const active = strip.querySelector('.' + dest);
  if (active) {
    const x = active.getBoundingClientRect().left - strip.getBoundingClientRect().left;
    if (x < 0) strip.scrollLeft += x;
    else if (x + active.offsetWidth > strip.clientWidth)
      strip.scrollLeft += x + active.offsetWidth - strip.clientWidth;
  }
}
function zoomImage(p, k, assign = false) {
  const panel = modal(base(p), true);
  if (assign) {
    const tools = el('div', null, 'row');
    for (const [role, label] of [
      ['ref', 'Use as Reference'],
      ['target', 'Use as Target'],
    ]) {
      const b = button(label, () => {
        $('modal').close();
        dropImage(p, role);
      });
      b.disabled = !canDrop(p, role);
      tools.append(b);
    }
    if (allowed(p, 'ref') && allowed(p, 'target')) {
      for (const code of combinations(p, p)) {
        tools.append(
          button(viewLabel(code), () => {
            $('modal').close();
            choose(group, p, p, false, 'scene', k, code);
          }),
        );
      }
    }
    panel.append(tools);
  }
  const image = el('img', null, 'enlarged');
  image.alt = base(p);
  image.src = src(p, k);
  image.onclick = () => image.classList.toggle('nativeSize');
  panel.append(image);
}
function canDrop(p, k) {
  if (!allowed(p, k)) return false;
  const opposite = k === 'ref' ? target : ref;
  return p !== opposite || (allowed(target, 'ref') && allowed(ref, 'target'));
}
function dropImage(p, k) {
  if (!canDrop(p, k)) return toast('This image is disabled for that role.');
  if (p === (k === 'ref' ? ref : target)) return setDest(k);
  if (p === (k === 'ref' ? target : ref)) return swapSides(k);
  choose(group, k === 'ref' ? p : ref, k === 'target' ? p : target, false, null, k);
}
const dropZones = [
  ['left', 'ref'],
  ['right', 'target'],
];
let dragThumb = null;
function endThumbDrag() {
  if (!dragThumb) return;
  const { ghost, button, id } = dragThumb;
  dragThumb = null;
  ghost?.remove();
  if (button.hasPointerCapture(id)) button.releasePointerCapture(id);
  for (const [side] of dropZones) $(side).classList.remove('dropReady', 'dropActive');
}
function dropZone(e) {
  const card = document.elementFromPoint(e.clientX, e.clientY)?.closest('#compare article');
  return dropZones.find(([id]) => id === card?.id)?.[1];
}
function attachDrag(thumb, p) {
  let moved = false;
  thumb.addEventListener(
    'click',
    (e) => {
      if (moved && e.detail) {
        e.preventDefault();
        e.stopImmediatePropagation();
      }
      moved = false;
    },
    true,
  );
  thumb.onpointerdown = (e) => {
    moved = false;
    if (e.button !== 0 || !e.isPrimary || busy || switching || dragThumb) return;
    dragThumb = { id: e.pointerId, x: e.clientX, y: e.clientY, button: thumb };
    thumb.setPointerCapture(e.pointerId);
  };
  thumb.onpointermove = (e) => {
    const drag = dragThumb;
    if (!drag || drag.id !== e.pointerId || drag.button !== thumb) return;
    if (!moved) {
      if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6) return;
      moved = true;
      drag.ghost = thumb.querySelector('img').cloneNode();
      drag.ghost.className = 'floatingThumb';
      drag.ghost.setAttribute('aria-hidden', 'true');
      document.body.append(drag.ghost);
      for (const [side, role] of dropZones) $(side).classList.toggle('dropReady', canDrop(p, role));
    }
    drag.ghost.style.transform = 'translate(' + (e.clientX + 12) + 'px,' + (e.clientY + 10) + 'px)';
    const zone = dropZone(e);
    for (const [side, role] of dropZones)
      $(side).classList.toggle('dropActive', zone === role && canDrop(p, role));
  };
  thumb.onpointerup = (e) => {
    if (dragThumb?.id !== e.pointerId) return;
    const zone = dropZone(e);
    endThumbDrag();
    if (moved && zone) dropImage(p, zone);
  };
  thumb.onpointercancel = thumb.onlostpointercapture = (e) => {
    if (dragThumb?.id === e.pointerId) endThumbDrag();
  };
}
window.addEventListener('blur', endThumbDrag);
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') endThumbDrag();
});
function select(p) {
  if (p === ref || p === target) {
    setDest(p === ref ? 'ref' : 'target');
    return;
  }
  choose(group, dest === 'ref' ? p : ref, dest === 'target' ? p : target);
}
function step(by) {
  const list = files().filter((p) => allowed(p, dest) && p !== (dest === 'ref' ? target : ref));
  if (!list.length) return;
  select(list[(list.indexOf(dest === 'ref' ? ref : target) + by + list.length) % list.length]);
}
$('prev').onclick = () => step(-1);
$('next').onclick = () => step(1);
$('ref').onclick = () => setDest('ref');
$('target').onclick = () => setDest('target');
function swapSides(k) {
  const code = views.split('-').reverse().join('-');
  choose(group, target, ref, false, null, k, combinations(target, ref).includes(code) ? code : null);
}
$('swap').onclick = () => swapSides(dest);
async function save(approve) {
  if (switching || busy) return;
  const edited = read();
  const manual = !!record?.protected && JSON.stringify(edited) !== JSON.stringify(record.doc);
  if (manual && record.legacyManual) return toast('Refresh Review after the editor restarts.');
  if (manual && !confirm('Save these manual changes? The prompt will stay protected from Muse.')) return;
  switching = true;
  const panel = document.querySelector('main > aside');
  panel.inert = true;
  let result;
  try {
    result = await api('/save', {
      ref,
      target,
      variant: variant(),
      focus: $('focus').value,
      doc: edited,
      confirm_manual_edit: manual,
      approved: approve,
      updated: record?.updated || 0,
    });
  } finally {
    switching = false;
    panel.inert = false;
  }
  if (record?.legacyManual && result.protected === undefined) result.protected = result.legacyManual = true;
  data.pairs = [result, ...data.pairs.filter((p) => !currentPair(p))];
  record = result;
  renderVersions();
  doc = structuredClone(result.doc);
  dirty = false;
  $('saved').textContent = 'Saved pairs · ' + byGroup(group).length;
  drawForm();
  setDest(dest);
  if (!approve) toast('Draft saved locally');
  else if (skipTraining(result)) toast('Approved for review. Training skips cutout targets.');
  else toast('Pair approved for export');
}
$('save').onclick = tryRun(() => save(false));
$('approve').onclick = tryRun(() => save(true));
$('ask').onclick = tryRun(async () => {
  if (record?.protected) return;
  const prev = read(),
    note = $('note').value.trim();
  busy = true;
  status();
  $('form').inert = true;
  $('note').disabled = true;
  let finished = false;
  const timer = setInterval(async () => {
    try {
      const { stage } = await api('/draft/status');
      if (!finished && stage) $('context').textContent = stage;
    } catch {
      /* The original request reports any errors. */
    }
  }, 1800);
  try {
    const result = await api('/suggest', {
      ref,
      target,
      variant: variant(),
      focus: $('focus').value,
      magic_prompt: $('magicPrompt').checked,
      doc: prev.instruction_caption.high_level_instruction.trim() ? prev : null,
      note,
    });
    proposal = { prev, dirty };
    doc = result;
    data.running = true;
    drawForm();
    $('form').scrollTop = 0;
  } finally {
    finished = true;
    clearInterval(timer);
    busy = false;
    $('form').inert = false;
    $('note').disabled = false;
    status();
  }
});
$('note').onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') $('ask').click();
};
$('discard').onclick = () => {
  doc = proposal.prev;
  dirty = proposal.dirty;
  proposal = null;
  drawForm();
};
$('accept').onclick = tryRun(() => {
  read();
  proposal = null;
  dirty = true;
  $('note').value = '';
  status();
  toast('Applied locally. Save the draft or approve the pair.');
});
$('saved').onclick = () => {
  const panel = modal('Saved pairs · ' + group);
  if (!byGroup(group).length)
    panel.append(
      el('p', 'No saved pairs yet. Choose a reference and a target, then draft an edit.', 'muted'),
    );
  byGroup(group).forEach((p) => {
    const item = button(
      null,
      () => {
        $('modal').close();
        openRecord(p);
      },
      'item',
    );
    for (const k of ['ref', 'target']) {
      let im = el('img', null, 'thumb');
      im.src = src(p[k], k, viewCode(p).split('-')[sideIndex(k)]);
      item.append(im);
    }
    item.append(
      el('span', viewLabel(viewCode(p)) + ' · ' + base(p.ref) + ' → ' + base(p.target)),
      el('span', null, 'grow'),
      el('span', (p.approved ? 'Approved' : 'Draft') + (p.protected ? ' · Protected' : ''), 'muted'),
    );
    panel.append(item);
  });
};
$('review').onclick = () => {
  const panel = modal('Review & export');
  panel.append(
    el(
      'p',
      'Training accepts original or cutout references and requires a scene target. Holdouts include all approved versions. Split changes save immediately.',
      'muted',
    ),
  );
  for (const s of new Set(Object.values(data.styles))) {
    const groups = Object.keys(data.styles).filter((d) => data.styles[d] === s);
    panel.append(el('h3', s));
    for (const d of groups) {
      const row = el('div', null, 'row split'),
        sel = el('select');
      sel.append(new Option('Training', '0'), new Option('Holdout', '1'));
      sel.value = data.splits[d];
      sel.setAttribute('aria-label', d + ' split');
      sel.onchange = tryRun(async () => {
        await api('/split/' + d + '/' + sel.value, {});
        data.splits[d] = +sel.value;
        if (d === group) $('style').textContent = s + ' · ' + sel.selectedOptions[0].text;
        summary();
      });
      row.append(
        el('strong', d),
        el(
          'span',
          data.images[d].length + ' images · ' + byGroup(d).filter((p) => p.approved).length + ' approved',
          'muted',
        ),
        el('span', null, 'grow'),
        sel,
      );
      panel.append(row);
    }
  }
  const report = el('p', null, 'muted'),
    out = el('div');
  function summary() {
    const pairs = approved();
    const holdouts = pairs.filter(heldOut).length;
    const skipped = pairs.filter(skipTraining).length;
    report.textContent = `${pairs.length - holdouts - skipped} training · ${holdouts} held out · ${skipped} cutout targets skipped`;
    exp.disabled = pairs.length === skipped;
  }
  const exp = button(
    'Export approved pairs',
    async () => {
      exp.disabled = true;
      try {
        const r = await api('/export', {});
        out.replaceChildren(el('code', `${r.count} pairs saved to ${r.path} · ${r.skipped} skipped`));
      } catch (e) {
        out.textContent = e.message;
      } finally {
        summary();
      }
    },
    'primary',
  );
  summary();
  panel.append(report, exp, out);
};
$('engine').onclick = () => {
  const panel = modal('Muse Glimmer 1.5 · 30B');
  panel.append(
    el('p', (data.muse_backend || 'Local vLLM') + ' · ' + (data.running ? 'Service active' : 'On demand')),
    el(
      'p',
      'Sapiens2 Pose and Segmentation locate faces, hands and clothing. Muse compares matching close-ups and checks the full images for framing, text and watermarks. Ask about a specific detail such as the handbag or jeans color in Feedback for Muse. With Magic Prompt on, Image Studio on port 7860 expands the edit using only the reference. With it off, Muse writes the JSON directly. Muse stays warm on GPU 0. Image generation releases the idle server. Unload Muse before training. The next draft starts it again.',
      'muted',
    ),
  );
  const off = button('Unload Muse', async () => {
    try {
      await api('/unload', {});
      data.running = false;
      status();
      $('modal').close();
      toast('Muse unloaded');
    } catch (e) {
      panel.append(el('p', e.message));
    }
  });
  off.disabled = !data.running || busy;
  panel.append(off);
};
window.addEventListener('pageshow', (e) => {
  if (e.persisted && !dirty && !proposal && !$('note').value) location.reload();
});
window.onbeforeunload = (e) => {
  if (dirty || proposal || busy || $('note').value) {
    e.preventDefault();
    e.returnValue = '';
  }
};
tryRun(async () => {
  data = await api('/state');
  const saved = JSON.parse(localStorage.getItem('pair-studio-current') || 'null');
  const query = new URLSearchParams(location.search);
  const a = query.get('ref'),
    b = query.get('target'),
    d = a?.split('/')[0];
  if (
    a &&
    b &&
    combinations(a, b).length &&
    data.images[d]?.includes(a) &&
    data.images[d].includes(b) &&
    allowed(a, 'ref') &&
    allowed(b, 'target')
  ) {
    choose(d, a, b, false, query.get('focus'), dest, query.get('views'));
    return;
  }
  const next = drafts()[0];
  if (next) openRecord(next);
  else if (
    saved &&
    data.images[saved[0]]?.includes(saved[1]) &&
    data.images[saved[0]].includes(saved[2]) &&
    allowed(saved[1], 'ref') &&
    combinations(saved[1], saved[2]).length &&
    allowed(saved[2], 'target')
  )
    choose(saved[0], saved[1], saved[2], false, null, dest, saved[3]);
  else {
    const p =
      data.pairs.find((p) => p.selected) ||
      data.pairs.find((p) => p.target.endsWith('/13855145.jpg')) ||
      data.pairs[0];
    if (p) openRecord(p);
    else {
      const d = Object.keys(data.images).find(firstPair);
      if (d) choose(d);
      else {
        document
          .querySelector('main')
          .replaceChildren(
            el('h2', 'Select a reference and a different target for the same character to begin.'),
          );
      }
    }
  }
})();
