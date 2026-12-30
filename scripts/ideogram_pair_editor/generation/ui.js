'use strict';
const $ = (id) => document.getElementById(id);
const labels = { direct: 'Direct', muse: 'Muse', magic: 'Magic Prompt', combined: 'Muse + Magic Prompt' };
const hints = {
  direct: 'Use the scene as written. Preset examples keep their original instructions.',
  muse: 'Muse reads the photos and scene brief to draft the five fields.',
  magic: 'Magic Prompt expands the brief with your photos. Allow a Muse pause below.',
  combined: 'Magic Prompt drafts the edit, then Muse checks it against the photos and brief.',
};
const opts = new URLSearchParams(location.search);
if (self !== parent) document.body.classList.add('embedded');
let validated = '',
  setup,
  rows = [],
  busy = true,
  face = false,
  after = true,
  signature = '',
  pending = false;
let draftFor = '',
  original = '',
  priorEdit = false,
  closeup = false,
  refined = true;
const current = () => rows.find((x) => x.id === $('runs').value);
const preset = () => setup.presets[exampleKey];
const pretty = (doc) => JSON.stringify(doc, null, 2);
const settings = () => ({
  model: $('model').value,
  case: exampleKey,
  refs: selected,
  mode: $('method').value,
  seed: $('seed').valueAsNumber,
  prompt: $('prompt').value.trim(),
});
const fingerprint = () => JSON.stringify(settings());
function problem(text = '') {
  $('problem').textContent = text;
  $('problem').hidden = !text;
}
function sync() {
  const s = settings(),
    stale = draftFor !== fingerprint(),
    magic = ['magic', 'combined'].includes(s.mode);
  const valid =
    setup && s.prompt && selected.length && Number.isInteger(s.seed) && s.seed >= 0 && s.seed <= 4294967295;
  $('hint').textContent = hints[s.mode];
  $('draft').disabled = !valid || pending || (busy && s.mode !== 'direct') || (magic && !$('pause').checked);
  $('state').textContent = stale
    ? draftFor
      ? 'Rebuild for new inputs'
      : 'Build first'
    : $('caption').value === validated
      ? 'Validated'
      : $('caption').value !== original || priorEdit
        ? 'Edited'
        : 'Ready';
  $('go').disabled = !valid || stale || busy || pending || !$('pause').checked || !$('caption').value.trim();
  $('validate').disabled = stale || pending;
  $('undo').disabled = !original || pending;
  $('reuse').disabled = pending || !current();
}
function install(doc, edited = false) {
  original = pretty(doc);
  priorEdit = edited;
  $('caption').value = original;
  draftFor = fingerprint();
  problem();
  sync();
}
function example() {
  $('seed').value = preset().seed;
  $('prompt').value = preset().prompt;
  sync();
}
function reuse() {
  const r = current();
  if (!r) return;
  $('seed').value = r.seed;
  exampleKey = r.case;
  selected = r.refs.slice();
  $('model').value = r.model;
  $('prompt').value = r.prompt;
  $('method').value = r.mode;
  refs();
  install(r.caption, r.edited);
}
function display() {
  const r = current();
  if (!r) return;
  if (!r.crop) face = false;
  $('face').disabled = !r.crop;
  for (let [id, on] of Object.entries({ face, full: !face, before: !after, after }))
    $(id).setAttribute('aria-pressed', String(on));
  let link = '/image/' + r.id + '/' + (after ? 'hi_detail' : 'hi');
  $('photo').src = link + (face ? '-face' : '');
  $('open').href = $('download').href = link;
  $('download').download =
    'char5-' + r.model + '-' + r.mode + '-' + r.seed + (after ? '-refined' : '-before') + '.png';
  $('details').textContent =
    labels[r.mode] +
    (r.edited ? ' (edited)' : '') +
    ' · Seed ' +
    r.seed +
    ' · ' +
    r.refs.map(labelFor).join(' + ') +
    ' · ' +
    (!after ? 'Original' : r.applied ? 'Face refined' : 'Original kept. ' + r.reason);
  $('used').textContent = r.prompt + '\n\n' + pretty(r.caption);
}
async function refresh() {
  const resp = await fetch('/status');
  if (!resp.ok) throw Error('Could not load results');
  const data = await resp.json();
  busy = data.busy;
  $('status').textContent = data.status + (busy ? '' : ' · Muse ' + (data.muse ? 'on' : 'off'));
  const next = data.results.map((x) => x.id).join(',');
  if (next !== signature) {
    signature = next;
    rows = data.results;
    $('runs').replaceChildren(
      ...rows.map(
        (r) =>
          new Option(
            r.model.slice(0, 2).toUpperCase() +
              ' · ' +
              labels[r.mode] +
              ' · ' +
              r.seed +
              ' · ' +
              (r.scene || r.prompt.slice(0, 32)),
            r.id,
          ),
      ),
    );
    after = true;
    face = false;
    display();
    if ($('comparison').open) compare();
  }
  sync();
}
async function post(url, body) {
  const headers = { 'X-Local': setup.token };
  if (!(body instanceof Blob)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const resp = await fetch(url, { method: 'POST', headers, body });
  if (resp.status === 403) throw Error('Refresh this page to reconnect to the renderer.');
  const d = await resp.json();
  if (!resp.ok) throw Error(d.error || 'Request failed');
  return d;
}
async function submit(action) {
  if (pending) return;
  const build = action === 'draft',
    s = settings();
  if (!build && draftFor !== fingerprint()) {
    problem('Build JSON after changing the inputs.');
    return;
  }
  if (
    build &&
    original &&
    $('caption').value !== original &&
    !confirm('Replace your JSON edits with a new draft?')
  )
    return;
  pending = true;
  problem();
  $('inputs').inert = true;
  sync();
  const old = fingerprint();
  try {
    s.pause = $('pause').checked;
    if (!build) {
      s.caption = JSON.parse($('caption').value);
      s.edited = priorEdit || pretty(s.caption) !== original;
    }
    $('status').textContent = build ? 'Building ' + labels[s.mode] + '…' : 'Checking JSON…';
    const result = await post('/' + action, s);
    if (action === 'generate') {
      busy = true;
      $('pause').checked = false;
    } else if (old === fingerprint()) {
      if (build) {
        install(result.caption);
        $('editor').open = true;
      } else {
        validated = $('caption').value = pretty(result.caption);
      }
    }
  } catch (e) {
    problem(e.message);
  } finally {
    pending = false;
    $('inputs').inert = false;
    await refresh().catch((e) => problem(e.message));
    sync();
  }
}
$('go').onclick = () => submit('generate');
$('draft').onclick = () => submit('draft');
$('validate').onclick = () => submit('validate');
$('undo').onclick = () => {
  $('caption').value = original;
  problem();
  sync();
};
for (const id of ['prompt', 'seed', 'model', 'method', 'pause', 'caption'])
  $(id).oninput = () => {
    problem();
    sync();
  };
$('set').onchange = () => {
  exampleKey = $('set').value;
  selected = preset().refs.slice();
  refs();
  sync();
};
$('random').onclick = () => {
  $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0];
  sync();
};
$('reset').onclick = example;
$('reuse').onclick = reuse;
$('runs').onchange = display;
$('face').onclick = () => {
  face = true;
  display();
};
$('full').onclick = () => {
  face = false;
  display();
};
$('after').onclick = () => {
  after = true;
  display();
};
$('before').onclick = () => {
  after = false;
  display();
};
$('load').onclick = () => {
  $('used').hidden = !$('used').hidden;
  $('load').textContent = $('used').hidden ? 'View prompt' : 'Hide prompt';
};
// A scene label alone is insufficient. Keep seed, prompt and ordered inputs fixed.
function matchingGroups() {
  const groups = new Map();
  for (const row of rows) {
    if (row.model !== 'v1_100') continue;
    const key = JSON.stringify([row.scene, row.seed, row.prompt, row.refs]);
    if (!groups.has(key)) groups.set(key, new Map());
    const group = groups.get(key);
    if (!group.has(row.mode)) group.set(row.mode, row); // newest result for each mode
  }
  return [...groups.values()].map((group) => [...group.values()]).filter((group) => group.length === 4);
}
function compare() {
  const groups = matchingGroups();
  const select = $('scene');
  const previous = select.value;
  select.querySelectorAll('[data-custom]').forEach((el) => el.remove());
  for (const group of groups) {
    const first = group[0];
    if (first.scene) continue;
    const option = new Option('My test · ' + first.seed + ' · ' + first.prompt.slice(0, 32), first.id);
    option.dataset.custom = 'true';
    select.add(option);
  }
  if ([...select.options].some((o) => o.value === previous)) select.value = previous;
  const group = groups.find((g) => (g[0].scene || g[0].id) === select.value) || [];
  $('grid').replaceChildren();
  $('brief').textContent = '';
  $('compareFace').setAttribute('aria-pressed', String(closeup));
  $('compareStage').setAttribute('aria-pressed', String(refined));
  $('compareStage').textContent = refined ? 'Refined' : 'Before';
  if (group.length !== 4) {
    $('match').textContent = 'The full set is not available yet.';
    return;
  }
  const first = group[0];
  $('match').textContent =
    'V1 · 100 steps · Seed ' +
    first.seed +
    ' · References ' +
    first.refs.join(' + ') +
    ' · ' +
    (refined ? 'After refinement' : 'Before refinement');
  $('brief').textContent = first.prompt;
  for (const mode of Object.keys(labels)) {
    const r = group.find((row) => row.mode === mode);
    const card = document.createElement('article'),
      title = document.createElement('strong'),
      im = new Image();
    title.textContent = labels[mode] + (r.edited ? ' (edited)' : '');
    const stage = refined ? 'hi_detail' : 'hi';
    const link = document.createElement('a');
    link.href = '/image/' + r.id + '/' + stage;
    link.target = '_blank';
    link.rel = 'noopener';
    im.src = link.href + (closeup && r.crop ? '-face' : '');
    im.alt = labels[mode];
    link.append(im);
    const score = document.createElement('p'),
      values = r.score?.[stage];
    score.textContent = values
      ? 'SFace ' + values[0].toFixed(3) + ' · AdaFace ' + values[1].toFixed(3)
      : 'Unscored';
    if (refined && !r.applied) score.textContent += ' · Original kept';
    const use = button('Load settings', 'Load ' + labels[mode], () => {
      $('runs').value = r.id;
      face = closeup;
      after = refined;
      display();
      reuse();
      $('comparison').close();
    });
    card.append(title, link, score, use);
    $('grid').append(card);
  }
}
$('compare').onclick = () => {
  compare();
  $('comparison').showModal();
};
$('closeCompare').onclick = () => $('comparison').close();
$('scene').onchange = compare;
$('compareFace').onclick = () => {
  closeup = !closeup;
  compare();
};
$('compareStage').onclick = () => {
  refined = !refined;
  compare();
};
const parents = ['http://127.0.0.1:8676', 'http://localhost:8676'];
window.addEventListener('message', async (e) => {
  if (!parents.includes(e.origin) || e.source !== parent || e.data?.type !== 'pair-input') return;
  const info = (text) => parent.postMessage({ type: 'test-feedback', text }, e.origin);
  if (pending || $('picker').open || $('comparison').open)
    return info('Finish the current action or close the inner dialog first.');
  try {
    const d = e.data;
    if (original && $('caption').value !== original && !confirm('Replace the edited JSON with these inputs?'))
      return info('Import canceled.');
    if (d.prompt?.length > 1800)
      throw Error('The target description is longer than 1,800 characters. Shorten the instructions first.');
    if (d.file) {
      const res = await post('/upload', d.file);
      d.key = res.key;
      if (!setup.uploads.includes(d.key)) setup.uploads.unshift(d.key);
    }
    if (d.key) {
      selected = [d.key];
      refs();
    }
    if (!d.caption) {
      draftFor = '';
      original = '';
      $('caption').value = '';
      $('editor').open = false;
    }
    if (d.prompt) $('prompt').value = d.prompt;
    if (d.caption) {
      $('method').value = 'direct';
      install(d.caption, true);
      $('editor').open = true;
    }
    sync();
    info(
      d.caption || (d.key && d.prompt)
        ? 'Pair loaded. Review the JSON before generating.'
        : d.key
          ? 'Reference loaded. Add more from the picker.'
          : 'Target description loaded. Choose a mode and build JSON.',
    );
  } catch (err) {
    info(err.message);
  }
});
async function init() {
  setup = await (await fetch('/init')).json();
  selected = preset().refs.slice();
  refs();
  example();
  await refresh();
  if (current()?.scene) {
    const baseline = rows.find((r) => r.scene === 'seaside' && r.mode === 'direct');
    if (baseline) {
      $('runs').value = baseline.id;
      display();
    }
  }
  reuse();
  $('edit').disabled = false;
  if (self !== parent) parent.postMessage({ type: 'test-ready' }, '*');
  if (opts.has('compare')) $('compare').click();
  setInterval(() => {
    if (busy || pending || ($('comparison').open && !rows.some((r) => r.scene)))
      refresh().catch(() => {
        $('status').textContent = 'Reconnecting…';
      });
  }, 2500);
}
init().catch((e) => problem(e.message));
