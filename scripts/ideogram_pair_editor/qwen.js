'use strict';
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
function bind(id, fn) {
  $(id).onclick = () => Promise.resolve().then(fn).catch(fail);
}
async function api(path, body) {
  const response = await fetch(
    '/qwen/' + path,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Pair-Editor': '1' },
          body: JSON.stringify(body),
        },
  );
  const result = await response
    .json()
    .catch(() => ({ detail: 'Pair Studio returned an unexpected response.' }));
  if (!response.ok) throw new Error(Array.isArray(result.detail) ? result.detail[0].msg : result.detail);
  return result;
}
function message(text = '', warning = false) {
  $('message').textContent = text;
  $('message').classList.toggle('warn', warning);
}
function fail(e) {
  if ($('picker').open) {
    $('pickHelp').textContent = e.message;
    return;
  }
  message(e.message, true);
  $('message').scrollIntoView({ block: 'nearest' });
}
function info(title, text) {
  $('title').textContent = title;
  $('text').textContent = text;
  $('info').showModal();
}
const label = (name) => name.replace(/\.[^.]+$/, '');
const src = (name) => '/image/char-5/' + encodeURIComponent(name);
const asset = (p, name) => '/qwen/' + p.id + '/asset/' + name;
let data,
  pair,
  run,
  other,
  faces = false,
  triple = false,
  sliding = false,
  busy = false,
  timer;
const held = (p) => [p.target, ...p.refs].some((n) => data.evaluation.includes(n));
const dirty = () => pair && $('caption').value.trim() !== pair.caption;
const canLeave = () => !dirty() || confirm('Discard your unsaved caption edits?');
window.onbeforeunload = (e) => {
  if (dirty()) {
    e.preventDefault();
    e.returnValue = true;
  }
};
function photo(name, text, action, source, tag) {
  const b = el('button', 'photo');
  b.onclick = action;
  if (name) {
    const im = el('img');
    im.loading = 'lazy';
    im.alt = '';
    im.src = source || src(name);
    b.append(im);
  }
  if (tag) b.append(el('b', '', tag));
  b.append(el('span', '', text));
  return b;
}
function alternate(p) {
  return data.pairs.find(
    (q) =>
      q.target === p.target &&
      q.portrait === p.portrait &&
      p.refs.length !== q.refs.length &&
      q.refs[0] === p.refs[0] &&
      q.refs[1] === p.refs[1] &&
      q.runs.some((r) => r.seed === run?.seed && r.size.join() === run?.size.join()),
  );
}
function controls() {
  const valid = !!$('caption').value.trim();
  $('new').disabled = busy || data.photos.length < 3;
  $('batch').disabled = busy || !data.pairs.some((p) => !held(p) && !p.caption);
  $('export').disabled = busy || !data.pairs.some((p) => p.approved);
  if (!pair) return;
  $('badge').textContent = dirty()
    ? 'Unsaved'
    : held(pair)
      ? 'Evaluation'
      : pair.approved
        ? 'Approved'
        : pair.caption
          ? 'Draft'
          : 'Empty';
  $('badge').className = pair.approved && !dirty() ? 'approved' : '';
  $('approve').textContent = pair.approved ? 'Unapprove' : 'Approve';
  $('approve').disabled = busy || dirty() || !valid || held(pair);
  $('save').disabled = busy || !dirty() || !valid;
  $('draft').disabled = busy || pair.approved;
  $('run').disabled = busy || !valid;
  $('run').textContent = dirty() ? 'Save & run comparison' : 'Run comparison';
  $('caption').readOnly = busy;
  $('change').disabled = busy;
  $('refs')
    .querySelectorAll('button')
    .forEach((b) => (b.disabled = busy));
}
function updateList(p) {
  $('workspace').hidden = !p;
  $('pairs').replaceChildren();
  const approved = data.pairs.filter((x) => x.approved).length;
  const written = data.pairs.filter((x) => x.caption).length;
  $('counts').textContent = written + ' / ' + data.pairs.length + ' captioned · ' + approved + ' approved';
  for (const [i, x] of data.pairs.entries()) {
    const status = x.error ? '! ' : held(x) ? 'Eval · ' : x.approved ? '✓ ' : x.caption ? '● ' : '';
    $('pairs').add(
      new Option(
        i +
          1 +
          ' · ' +
          status +
          label(x.target) +
          ' ← ' +
          x.refs.map(label).join(' + ') +
          (x.portrait ? ' · Crop' : ''),
        x.id,
      ),
    );
  }
  for (const id of ['prev', 'next', 'pairs']) $(id).disabled = !p;
  if (p) $('pairs').value = p.id;
}
function select(p, params) {
  pair = p;
  updateList(p);
  if (!p) {
    message(
      data.photos.length >= 3
        ? 'Create your first pair with two or three references and one target.'
        : 'Add at least three original photos to Char 5.',
    );
    controls();
    return;
  }
  message(
    p.error || (held(p) ? 'Evaluation only · This pair is excluded from training exports.' : ''),
    !!p.error,
  );
  $('refs').replaceChildren(
    ...p.refs.map((n, i) => {
      const cropped = i === 0 && p.portrait;
      return photo(
        n,
        label(n) + (cropped ? ' · Crop' : ''),
        () => picker(i + 1),
        cropped ? asset(p, 'portrait') : null,
        '@' + (i + 1),
      );
    }),
  );
  if (p.refs.length === 2) {
    const b = el('button', 'photo add', '+ Third ref');
    b.onclick = () => picker(3);
    $('refs').append(b);
  }
  $('caption').value = p.caption;
  $('runs').replaceChildren();
  for (const [i, r] of p.runs.entries()) {
    $('runs').add(
      new Option(
        '#' +
          (p.runs.length - i) +
          ' · Seed ' +
          r.seed +
          ' · ' +
          r.size.join(' × ') +
          ' · ' +
          r.seconds +
          ' s',
        r.id,
      ),
    );
  }
  if (!p.runs.length) $('runs').add(new Option('No saved runs', ''));
  run = p.runs.find((r) => r.id === params?.get('run')) || p.runs[0];
  if (run) $('runs').value = run.id;
  triple = params?.get('compare') === 'both';
  if (params) {
    faces = params.get('view') === 'face';
    sliding = params.get('compare') === 'slide';
  }
  controls();
  compare();
}
function navigate(p) {
  if (canLeave()) select(p);
  else $('pairs').value = pair.id;
}
$('pairs').onchange = () => navigate(data.pairs.find((p) => p.id === $('pairs').value));
for (const [id, d] of [
  ['prev', -1],
  ['next', 1],
])
  bind(id, () => {
    const rows = data.pairs;
    navigate(rows[(rows.indexOf(pair) + d + rows.length) % rows.length]);
  });
$('caption').oninput = controls;
$('runs').onchange = () => {
  run = pair.runs.find((r) => r.id === $('runs').value);
  triple = false;
  compare();
};
function zoom(url) {
  $('large').className = '';
  $('large').src = url;
  $('zoom').showModal();
}
$('large').onclick = () => $('large').classList.toggle('actual');
for (const d of document.querySelectorAll('dialog')) {
  d.querySelector('[data-close]').onclick = () => d.close();
  d.onclick = (e) => {
    if (e.target === d && d.id === 'zoom') d.close();
  };
}
function picture(title, tag, url, box, meta) {
  const f = el('figure');
  const h = el('figcaption', '', title);
  h.append(el('span', '', tag));
  const view = el(url ? 'button' : 'div', 'view');
  const details = el('div', 'meta', meta);
  if (url) {
    const im = el('img');
    im.alt = title + ' ' + tag;
    view.onclick = () => zoom(url);
    view.tabIndex = sliding ? -1 : 0;
    view.setAttribute('aria-label', 'Enlarge ' + title);
    im.onload = () => {
      if (!meta) details.textContent = im.naturalWidth + ' × ' + im.naturalHeight + ' · Original';
      if (!box) return;
      const [x, y, w, h] = box;
      const size = Math.min(im.naturalWidth, im.naturalHeight, Math.round(Math.max(w, h) * 1.95));
      const left = Math.max(0, Math.min(im.naturalWidth - size, x + (w - size) / 2));
      const top = Math.max(0, Math.min(im.naturalHeight - size, y + (h - size) / 2));
      const c = el('canvas');
      c.width = c.height = size;
      c.getContext('2d').drawImage(im, left, top, size, size, 0, 0, size, size);
      im.hidden = true;
      view.append(c);
    };
    im.onerror = () => {
      view.textContent = 'Photo unavailable';
    };
    im.src = url;
    view.append(im);
  } else
    view.textContent = pair.caption
      ? 'Run comparison to see Qwen’s result.'
      : 'Draft a caption, then run Qwen.';
  f.append(h, view, details);
  $('pictures').append(f);
}
function slider() {
  const control = el('input', 'divider');
  control.type = 'range';
  control.setAttribute('aria-label', 'Reveal ground truth on the left');
  control.value = 50;
  control.oninput = () => $('pictures').style.setProperty('--split', control.value + '%');
  control.oninput();
  $('pictures').append(control);
}
function compare() {
  const sibling = alternate(pair);
  other = sibling?.runs.find((r) => r.seed === run.seed && r.size.join() === run.size.join());
  if (!other) triple = false;
  const results = [[pair, run]];
  if (triple) results.push([sibling, other]);
  results.sort(([a], [b]) => a.refs.length - b.refs.length);
  $('face').disabled = results.some(([, r]) => !r?.target_box || !r.result_box);
  if ($('face').disabled) faces = false;
  $('full').classList.toggle('active', !faces);
  $('face').classList.toggle('active', faces);
  $('both').classList.toggle('active', triple);
  $('both').disabled = !other;
  if (!run || triple) sliding = false;
  $('slide').disabled = !run;
  $('slide').classList.toggle('active', sliding);
  $('slide').setAttribute('aria-pressed', sliding);
  $('pictures').classList.toggle('sliding', sliding);
  $('both').title = 'Compare saved runs with the same first two references, target, size and seed.';
  $('pictures').classList.toggle('triple', triple);
  const params = new URLSearchParams({ pair: pair.id });
  if (run) params.set('run', run.id);
  if (faces) params.set('view', 'face');
  if (triple || sliding) params.set('compare', triple ? 'both' : 'slide');
  history.replaceState(null, '', '/?' + params);
  $('pictures').replaceChildren();
  picture('Ground truth', label(pair.target), src(pair.target), faces && run.target_box, '');
  for (const [p, r] of results) {
    const score = r?.score == null ? '' : 'Face cosine ' + r.score.toFixed(3);
    picture(
      'Qwen · ' + p.refs.length + ' refs',
      score,
      r && asset(p, r.id),
      faces && r.result_box,
      r ? r.note || 'Seed ' + r.seed + ' · ' + r.size.join(' × ') : '',
    );
  }
  if (sliding) slider();
  $('details').disabled = $('runs').disabled = !run;
  const stale = results.some(([p, r]) => r && r.caption !== p.caption);
  $('explain').textContent = stale
    ? 'Saved result uses an earlier caption. See Run details or run again.'
    : sliding
      ? 'Drag across the image to reveal the original on the left and the Qwen result on the right.'
      : triple
        ? 'Same target, first two references, seed and size. Each run uses its own caption.'
        : run?.score != null
          ? 'SFace cosine compares the two faces from −1 to 1. Higher means closer features. Check expression, pose and background visually.'
          : 'Only Muse sees the target. Qwen gets the numbered references, saved caption and output dimensions.';
  $('explain').classList.toggle('warn', !!stale);
}
bind('full', () => {
  faces = false;
  compare();
});
bind('face', () => {
  faces = true;
  compare();
});
bind('slide', () => {
  triple = false;
  sliding = !sliding;
  compare();
});
bind('both', () => {
  triple = !triple;
  compare();
});
bind('details', () => {
  const list = triple ? [run, other] : [run];
  info(
    'Saved run',
    list
      .map((r) =>
        [
          r.model + ' · Seed ' + r.seed + ' · ' + r.seconds + ' s',
          data.pairs.find((p) => p.runs.includes(r)).refs.join(' + '),
          r.caption,
        ].join('\n'),
      )
      .join('\n\n'),
  );
});
let slots, active;
function picker(index) {
  if (busy || !canLeave()) return;
  slots = index == null ? [null, null, null] : [pair.target, ...pair.refs];
  if (index === 3 && slots.length === 3) slots.push(null);
  active = index || 0;
  $('portrait').checked = index != null && pair.portrait;
  paintPicker();
  $('picker').showModal();
}
function paintPicker() {
  const names = ['Target', 'Ref 1', 'Ref 2', 'Ref 3'];
  $('slots').replaceChildren(
    ...slots.map((n, i) => {
      const btn = photo(n, names[i] + (n ? ' · ' + label(n) : ''), () => {
        active = i;
        paintPicker();
      });
      btn.classList.toggle('active', i === active);
      return btn;
    }),
  );
  $('toggle3').textContent = slots.length === 4 ? 'Remove ref 3' : '+ Third ref';
  $('create').disabled = slots.includes(null);
  $('pickHelp').textContent =
    'Select ' +
    names[active].toLowerCase() +
    ' below. Click a used photo to swap slots. Eval photos stay out of exports.';
  $('grid').replaceChildren(
    ...data.photos.map((n) => {
      const index = slots.indexOf(n);
      return photo(
        n,
        label(n) + (data.evaluation.includes(n) ? ' · Eval' : ''),
        () => {
          if (index >= 0) slots[index] = slots[active];
          slots[active] = n;
          const empty = slots.indexOf(null);
          if (empty !== -1) active = empty;
          paintPicker();
        },
        null,
        names[index],
      );
    }),
  );
}
bind('toggle3', () => {
  if (slots.length === 4) {
    slots.pop();
    active = Math.min(active, 2);
  } else {
    slots.push(null);
    active = 3;
  }
  paintPicker();
});
bind('create', async () => {
  const [target, ...refs] = slots;
  $('create').disabled = true;
  $('pickHelp').textContent = 'Preparing reference photos…';
  try {
    const p = await api('pairs', { target, refs, portrait: $('portrait').checked });
    $('picker').close();
    await load(p.id);
  } finally {
    $('create').disabled = false;
  }
});
bind('new', () => picker());
bind('change', () => picker(0));
async function save(approved) {
  const row = pair;
  const next = await api(row.id + '/caption', {
    caption: $('caption').value,
    approved,
    version: row.version,
  });
  data.pairs[data.pairs.indexOf(row)] = next;
  if (pair === row) select(next);
  return next;
}
bind('save', () => save(false));
bind('approve', () => save(!pair.approved));
bind('random', () => ($('seed').value = Math.floor(Math.random() * 2147483648)));
function activity(s) {
  busy = s.busy;
  $('busy').hidden = !s.busy;
  $('phase').textContent = s.status;
  $('elapsed').textContent = Math.round(s.elapsed || 0) + ' s';
  $('pause').hidden = s.action !== 'batch';
  controls();
}
let lastRefresh = -1;
async function poll() {
  try {
    const s = await api('status');
    activity(s);
    if (s.busy) {
      // Keep completed drafts readable during long batches, without resetting
      // the selected history item or the comparison slider on every tick.
      if (s.action === 'batch' && Math.floor(s.elapsed / 4) !== lastRefresh) {
        lastRefresh = Math.floor(s.elapsed / 4);
        const fresh = await api('library');
        const updates = new Map(fresh.pairs.map((p) => [p.id, p]));
        const current = updates.get(pair?.id);
        data.pairs = data.pairs.map((p) => (updates.get(p.id)?.version > p.version ? updates.get(p.id) : p));
        if (current && current.version > pair.version) select(current);
        else updateList(pair);
      }
      timer = setTimeout(poll, 500);
    } else {
      await load(pair?.id);
      message(s.status, s.failed);
    }
  } catch (e) {
    fail(e);
    timer = setTimeout(poll, 2000);
  }
}
async function job(action) {
  if (busy) return;
  if (
    action === 'draft' &&
    (pair.caption || dirty()) &&
    !confirm('Replace the current draft with a new Muse caption?')
  )
    return;
  if (action === 'batch' && !canLeave()) return;
  if (
    action === 'batch' &&
    !confirm('Draft all missing training captions with Muse? Existing captions will be kept.')
  )
    return;
  if (action === 'render' && !$('seed').reportValidity()) return;
  message();
  activity({ busy: true, status: 'Preparing ' + (action === 'render' ? 'Qwen' : 'Muse') + '…' });
  try {
    const row = action === 'render' && dirty() ? await save(false) : pair;
    const s = await api('job', {
      key: row.id,
      version: row.version,
      action,
      seed: Number($('seed').value),
      mp: Number($('mp').value),
    });
    activity(s);
    await poll();
  } catch (e) {
    activity({ busy: false });
    throw e;
  }
}
bind('pause', async () => {
  await api('pause', {});
  $('pause').disabled = true;
  $('pause').textContent = 'Pausing…';
});
bind('batch', () => {
  $('pause').disabled = false;
  $('pause').textContent = 'Pause after this pair';
  return job('batch');
});
bind('run', () => job('render'));
bind('draft', () => job('draft'));
bind('export', async () => {
  if (dirty()) throw new Error('Save your caption changes before exporting.');
  activity({ busy: true, status: 'Exporting approved training pairs…' });
  try {
    const output = await api('export', {});
    info(
      'Exported ' + output.count + ' training pairs',
      output.path +
        '\n\nThe dataset configuration is in datasets.json. Only approved captions and photos were exported.',
    );
  } finally {
    activity({ busy: false });
  }
});
async function load(key, params) {
  clearTimeout(timer);
  data = await api('library');
  data.pairs.sort((a, b) => a.target.localeCompare(b.target) || a.refs.length - b.refs.length);
  const first =
    data.pairs.find((p) => p.id === key) || data.pairs.find((p) => p.runs.length) || data.pairs[0];
  select(first, params);
  activity(data.status);
  if (busy) timer = setTimeout(poll, 500);
}
if (location.hash === '#batch') location.replace('/ideogram' + location.search + '#batch');
else {
  const params = new URLSearchParams(location.search);
  load(params.get('pair'), params).catch(fail);
}
