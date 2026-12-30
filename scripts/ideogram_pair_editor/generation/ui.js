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
  stageChoice = 'compareStage';
const current = () => rows.find((x) => x.id === $('runs').value);
const preset = () => setup.presets[exampleKey];
const pretty = (doc) => JSON.stringify(doc, null, 2);
const settings = () => ({
  task: $('task').value,
  model: $('model').value,
  case: exampleKey,
  refs: selected,
  mode: $('method').value,
  seed: $('seed').valueAsNumber,
  prompt: $('prompt').value.trim(),
});
// Captions are model-independent. Switching adapters must preserve exact edits.
const fingerprint = () => JSON.stringify({ ...settings(), model: undefined });
const modelName = (model) => (model === 'base' ? 'Base' : model.split('_')[0].toUpperCase());
function problem(text = '') {
  $('problem').textContent = text;
  $('problem').hidden = !text;
}
function sync() {
  const s = settings(),
    stale = draftFor !== fingerprint(),
    magic = ['magic', 'combined'].includes(s.mode);
  const valid =
    validateTags() &&
    setup &&
    s.prompt &&
    selected.length &&
    Number.isInteger(s.seed) &&
    s.seed >= 0 &&
    s.seed <= 4294967295;
  $('ask').disabled = !valid || busy || pending || !$('pause').checked;
  $('ask').textContent = isEdit() ? 'Ask Muse & edit' : 'Ask Muse & generate';
  $('editResult').disabled = pending || !current();
  $('reset').hidden = isEdit();
  $('promptLabel').textContent = isEdit() ? 'What should change?' : 'Your instruction';
  $('prompt').placeholder = isEdit()
    ? 'Change the jacket in @1 to match @2. Keep the face and background.'
    : 'Type @ to select a reference. Describe the scene, pose and lighting.';
  $('recipe').textContent = isEdit()
    ? 'Edit photo 1 · Match framing · No face pass'
    : selected.length && selected.every(isBackground)
      ? '960 × 1344 · 12 steps · Background only · No face pass'
      : '960 × 1344 · 12 steps · 640 px face pass';
  $('hint').textContent =
    isEdit() && s.mode === 'direct' ? 'Edit the first photo with the instruction as written.' : hints[s.mode];
  $('go').textContent = isEdit() ? 'Edit from JSON' : 'Generate from JSON';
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
  validated = '';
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
  $('task').value = r.task || 'scene';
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
  const edit = r.task === 'edit';
  if (!r.crop) face = false;
  $('before').textContent = edit ? 'Source' : 'Before';
  $('after').textContent = edit ? 'Edited' : 'Refined';
  $('face').disabled = !r.crop;
  for (let [id, on] of Object.entries({ face, full: !face, before: !after, after }))
    $(id).setAttribute('aria-pressed', String(on));
  const stage = edit ? (after ? 'hi' : 'source') : after ? 'hi_detail' : 'hi';
  const link = '/image/' + r.id + '/' + stage;
  $('photo').src = link + (face ? '-face' : '');
  $('open').href = $('download').href = link;
  $('download').download =
    'char5-' +
    r.model +
    '-' +
    r.mode +
    '-' +
    r.seed +
    (edit ? (after ? '-edited' : '-source') : after ? '-refined' : '-before') +
    '.png';
  $('details').textContent =
    labels[r.mode] +
    (r.edited ? ' (edited)' : '') +
    ' · Seed ' +
    r.seed +
    ' · ' +
    r.refs.map(labelFor).join(' + ') +
    ' · ' +
    (edit
      ? after
        ? 'Edited image'
        : 'Source image'
      : !after
        ? 'Original'
        : r.applied
          ? 'Face refined'
          : 'Original kept. ' + r.reason);
  $('used').textContent = r.prompt + '\n\n' + pretty(r.caption);
}
// The child models only report step counts during sampling. All other
// phases stay indeterminate and use elapsed time from the renderer.
const actions = { instruct: 'ask', generate: 'go', draft: 'draft', validate: 'validate', edit: 'editResult' };
let submittedJob,
  activeSince = 0,
  version = 0,
  polling = false;
function duration(seconds) {
  const n = Math.max(0, Math.floor(seconds));
  return Math.floor(n / 60) + ':' + String(n % 60).padStart(2, '0');
}
function tick() {
  $('elapsed').textContent = duration((performance.now() - activeSince) / 1000);
}
function activity(data) {
  const active = data.busy;
  if (active && $('activity').hidden) activeSince = performance.now();
  $('activity').hidden = !active;
  $('resultStatus').hidden = !active || !data.id;
  for (const [action, id] of Object.entries(actions)) {
    $(id).setAttribute('aria-busy', String(active && data.action === action));
  }
  const status = $('status');
  status.classList.toggle('failed', !!data.failed);
  if (!active) {
    const took = data.elapsed ? ' · ' + duration(data.elapsed) : '';
    const muse = data.muse == null ? '' : ' · Muse ' + (data.muse ? 'on' : 'off');
    status.textContent = data.status + took + muse;
    return;
  }
  if (data.elapsed != null) activeSince = performance.now() - data.elapsed * 1000;
  tick();
  const counting = data.total > 0 && data.step > 0;
  const step = counting ? 'Step ' + data.step + ' of ' + data.total : '';
  if ($('stage').textContent !== data.status) $('stage').textContent = data.status;
  $('step').textContent = step;
  const detail = data.status + (counting ? ' · ' + step : '');
  if (status.textContent !== detail) status.textContent = detail;
  let note = 'Pair Studio';
  if (data.action === 'draft') note = 'Preparing editable JSON';
  if (data.id) note = data.id === submittedJob?.id ? submittedJob.note : 'Ideogram 4.6';
  if (data.resultReady) note = 'Image saved · You can view it now';
  $('activityNote').textContent = note;
  $('resultStatus').textContent = data.resultReady
    ? 'New image saved'
    : rows.length
      ? 'New image pending · Showing saved results'
      : 'Waiting for the first image…';
  const meter = $('meter');
  if (counting) {
    meter.max = data.total;
    meter.value = data.step;
  } else meter.removeAttribute('value');
}
function acknowledge(action, status) {
  version++;
  activity({ busy: true, action, status, elapsed: 0 });
}
function disconnected() {
  $('status').textContent = 'Reconnecting to the renderer…';
  if (!$('activity').hidden) {
    $('stage').textContent = $('status').textContent;
    $('activityNote').textContent = 'Waiting for an update';
    $('step').textContent = '';
    $('meter').removeAttribute('value');
  }
}
async function pollProgress() {
  if (polling || !(busy || pending)) return;
  const request = version;
  polling = true;
  try {
    const response = await fetch('/progress', { signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw Error('Could not load progress');
    const data = await response.json();
    if (version !== request) return;
    if (data.busy) {
      if (!busy) {
        busy = true;
        sync();
      }
      activity(data);
      if (data.resultReady && !rows.some((r) => r.id === data.id)) await refresh();
    } else if (!pending) await refresh();
  } catch {
    if (version === request || (busy && !pending)) disconnected();
  } finally {
    polling = false;
  }
}
async function reconcile() {
  try {
    await refresh();
  } catch {
    busy = true;
    disconnected();
    sync();
  }
}
async function refresh() {
  const request = ++version;
  const resp = await fetch('/status', { signal: AbortSignal.timeout(10000) });
  if (!resp.ok) throw Error('Could not load results');
  const data = await resp.json();
  if (request !== version) return;
  busy = data.busy;
  activity(data);
  const next = data.results.map((x) => x.id).join(',');
  if (next !== signature) {
    signature = next;
    rows = data.results;
    $('runs').replaceChildren(
      ...rows.map(
        (r) =>
          new Option(
            modelName(r.model) +
              ' · ' +
              (r.task === 'edit' ? 'Edit · ' : '') +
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
    const finished = rows.find((row) => row.id === autoRun?.id);
    if (finished) {
      if (autoRun.inputs === fingerprint() && !$('caption').value) install(finished.caption);
      autoRun = null;
    }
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
  const auto = action === 'instruct',
    build = action === 'draft' || auto,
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
    acknowledge(
      action,
      action === 'generate'
        ? 'Submitting the image request…'
        : auto
          ? 'Sending to Muse…'
          : build
            ? 'Building ' + labels[s.mode] + '…'
            : 'Checking JSON…',
    );
    const result = await post('/' + action, s);
    if (action === 'generate' || auto) {
      const task = s.task === 'edit' ? 'Edit' : 'New scene';
      const count = s.refs.length;
      submittedJob = {
        id: result.id,
        note: [task, modelName(s.model), count === 1 ? '1 photo' : count + ' photos'].join(' · '),
      };
      if (auto) {
        $('method').value = 'muse';
        autoRun = { id: result.id, inputs: fingerprint() };
        clearCaption();
      }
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
    await reconcile();
  }
}
let autoRun = null;
function clearCaption() {
  draftFor = original = validated = '';
  priorEdit = false;
  $('caption').value = '';
  $('editor').open = false;
}
function changeTask() {
  if (!isEdit() && selected.some((k) => k.startsWith('e'))) applyReferences(preset().refs.slice());
  clearCaption();
  refs();
  problem();
  sync();
}
$('task').onchange = () => {
  if (original && $('caption').value !== original && !confirm('Discard edited JSON and change tasks?')) {
    $('task').value = isEdit() ? 'scene' : 'edit';
    return;
  }
  if (isEdit() && $('prompt').value === current()?.prompt) $('prompt').value = '';
  changeTask();
};
$('editResult').onclick = async () => {
  const row = current();
  if (!row || pending) return;
  if (original && $('caption').value !== original && !confirm('Replace your JSON edits with this result?'))
    return;
  pending = true;
  $('inputs').inert = true;
  try {
    acknowledge('edit', 'Preparing the full image for editing…');
    // Always use the full image, even when the viewer is zoomed to the face.
    const resp = await fetch($('open').href);
    if (!resp.ok) throw Error('Cannot read the selected result.');
    const { key } = await post('/edit-upload', await resp.blob());
    if (!setup.uploads.includes(key)) setup.uploads.unshift(key);
    selected = [key];
    $('task').value = 'edit';
    $('method').value = 'muse';
    $('prompt').value = '';
    changeTask();
  } catch (e) {
    problem(e.message);
  } finally {
    pending = false;
    $('inputs').inert = false;
    await reconcile();
    $('prompt').focus();
  }
};
$('ask').onclick = () => submit('instruct');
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
  if ($('set').value === 'custom') {
    // Only commit changes on Apply. Cancel and Escape keep the active set.
    refs();
    openPicker(0, []);
    return;
  }
  exampleKey = $('set').value;
  applyReferences(preset().refs.slice());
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
// History is newest first. Only pair results with the same ordered references,
// brief, seed, mode and final JSON. Keep older matches when a user edits a draft.
function matchingGroups() {
  const groups = new Map();
  for (const row of rows) {
    if (row.task === 'edit' || !['base', 'v1_100'].includes(row.model) || !Object.hasOwn(labels, row.mode))
      continue;
    const key = JSON.stringify([row.scene, row.seed, row.prompt, row.refs]);
    if (!groups.has(key)) groups.set(key, new Map());
    const group = groups.get(key);
    const caption = JSON.stringify([row.mode, row.caption]);
    if (!group.has(caption)) group.set(caption, {});
    const pair = group.get(caption);
    pair[row.model] ??= row;
  }
  const sets = [];
  for (const group of groups.values()) {
    const pairs = [...group.values()];
    const matched = pairs.filter((p) => p.base && p.v1_100);
    const first = pairs[0].base || pairs[0].v1_100;
    // Retain standalone four-mode comparisons from earlier sessions.
    const models = matched.length
      ? ['base', 'v1_100']
      : ['v1_100', 'base']
          .filter((m) => Object.keys(labels).every((mode) => pairs.some((p) => p[m]?.mode === mode)))
          .slice(0, 1);
    if (!models.length) continue;
    const cards = [];
    for (const mode of Object.keys(labels)) {
      const pair = (matched.length ? matched : pairs).find((p) => p[models[0]]?.mode === mode);
      if (pair) cards.push(...models.map((m) => pair[m]));
    }
    sets.push({ first, cards, models });
  }
  return sets;
}
function compare() {
  const groups = matchingGroups();
  const select = $('scene');
  const previous = select.value;
  select.querySelectorAll('[data-custom]').forEach((el) => el.remove());
  for (const { first } of groups) {
    if (first.scene) continue;
    const option = new Option('My test · ' + first.seed + ' · ' + first.prompt.slice(0, 32), first.id);
    option.dataset.custom = 'true';
    select.add(option);
  }
  if ([...select.options].some((o) => o.value === previous)) select.value = previous;
  const group = groups.find(({ first }) => (first.scene || first.id) === select.value);
  $('grid').replaceChildren();
  $('brief').textContent = '';
  $('compareFace').setAttribute('aria-pressed', String(closeup));
  for (const id of ['compareBefore', 'compareStage', 'compareBoth'])
    $(id).setAttribute('aria-pressed', String(stageChoice === id));
  const filter = $('filterMode').value;
  const visible = group?.cards.filter((r) => !filter || r.mode === filter);
  if (!visible?.length) {
    $('match').textContent = 'No matching results for this selection yet.';
    return;
  }
  const { first, models } = group;
  $('compareTitle').textContent =
    models.length === 2 ? 'Base vs V1 · Step 100' : modelName(models[0]) + ' · Prompt comparison';
  const both = stageChoice === 'compareBoth';
  const stages = both ? ['hi', 'hi_detail'] : [stageChoice === 'compareStage' ? 'hi_detail' : 'hi'];
  $('grid').classList.toggle('focused', visible.length * stages.length <= 2);
  $('match').textContent =
    models.map(modelName).join(' vs ') +
    ' · Seed ' +
    first.seed +
    ' · References ' +
    first.refs.map(labelFor).join(' + ') +
    ' · ' +
    (both ? 'Before and after' : stages[0] === 'hi_detail' ? 'After refinement' : 'Before refinement');
  $('brief').textContent = first.prompt;
  for (const mode of Object.keys(labels)) {
    const pair = visible.filter((r) => r.mode === mode);
    for (const stage of stages) for (const r of pair) $('grid').append(comparisonCard(r, stage, both));
  }
}
function comparisonCard(r, stage, both) {
  const mode = r.mode;
  const card = document.createElement('article'),
    title = document.createElement('strong'),
    im = new Image();
  title.textContent = modelName(r.model) + ' · ' + labels[mode] + (r.edited ? ' (edited)' : '');
  const refined = stage === 'hi_detail';
  if (both) title.textContent += refined ? ' · Refined' : ' · Before';
  const link = document.createElement('a');
  link.href = '/image/' + r.id + '/' + stage;
  link.target = '_blank';
  link.rel = 'noopener';
  im.src = link.href + (closeup && r.crop ? '-face' : '');
  im.alt = title.textContent;
  link.append(im);
  const score = document.createElement('p'),
    values = r.score?.[stage];
  score.textContent = values
    ? 'SFace ' + values[0].toFixed(3) + ' · AdaFace ' + values[1].toFixed(3)
    : 'Unscored';
  if (refined && !r.applied) score.textContent += ' · Original kept';
  const use = button('Load settings', 'Load ' + title.textContent, () => {
    $('runs').value = r.id;
    face = closeup;
    after = refined;
    display();
    reuse();
    $('comparison').close();
  });
  card.append(title, link, score, use);
  return card;
}
$('compare').onclick = () => {
  compare();
  $('comparison').showModal();
};
$('closeCompare').onclick = () => $('comparison').close();
$('scene').onchange = $('filterMode').onchange = compare;
$('compareFace').onclick = () => {
  closeup = !closeup;
  compare();
};
for (const id of ['compareBefore', 'compareStage', 'compareBoth']) {
  $(id).onclick = () => {
    stageChoice = id;
    compare();
  };
}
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
      $('task').value = 'scene';
      applyReferences([d.key]);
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
  if (!busy && current()?.scene) {
    const baseline = rows.find((r) => r.scene === 'seaside' && r.mode === 'direct' && r.model === 'v1_100');
    if (baseline) {
      $('runs').value = baseline.id;
      display();
    }
  }
  reuse();
  $('set').disabled = $('edit').disabled = false;
  if (self !== parent) parent.postMessage({ type: 'test-ready' }, '*');
  if (opts.has('compare')) $('compare').click();
  setInterval(() => {
    if (!$('activity').hidden) tick();
    pollProgress();
  }, 800);
  $('comparison').addEventListener('close', () => {
    if (!pending) reconcile();
  });
}
init().catch((e) => problem(e.message));
