'use strict';
const $ = (id) => document.getElementById(id);
const labels = {
  draft: 'Draft',
  reviewed: 'Reviewed',
  pending: 'Pending',
  working: 'Analyzing',
  failed: 'Failed',
};
const tips = {
  overview: 'Review this version only. Each version has separate edits and review status.',
  face: 'Describe visible shape and features. Keep expression and makeup separate.',
  pose: 'Use the viewer’s left and right. Mark hidden hands or feet as not visible.',
  makeup: 'Describe the visible look. Use uncertain when lighting, softness or stylization obscures details.',
  camera:
    'Describe the camera separately from head position. Lens, perspective and height are visual estimates.',
  overlays: 'Check only the lettering and position still visible in this version.',
  quality:
    'Assess each use separately. These suggestions do not change your Reference and Target selections.',
};
const titles = {
  overview: 'Overview',
  medium: 'Image Type',
  expression: 'Expression',
  overlays: 'Text & UI',
  quality: 'Quality',
  gender_presentation: 'Gender presentation',
  hand_on_viewer_left: 'Hand on viewer’s left',
  hand_on_viewer_right: 'Hand on viewer’s right',
};
const title = (key) => titles[key] || key[0].toUpperCase() + key.slice(1).replaceAll('_', ' ');
const path = (key) =>
  key.includes('::')
    ? '/descriptions/pixels?name=' + encodeURIComponent(key)
    : '/image/' + key.split('/').map(encodeURIComponent).join('/');
const versionCode = (row) => (row.kind === 'original' ? 'original' : row.role + '-' + row.kind);
const versionLabel = (row) => row.label + (!row.active ? ' (inactive)' : '');
const shortCode = (row) =>
  row.kind === 'original'
    ? ''
    : (row.role === 'ref' ? 'R' : 'T') + (row.kind === 'cutout' ? ' · Cut' : ' · Edit');
const requestedView = new URLSearchParams(location.search).get('view') || 'original';
let previousView = '';
let entries = [],
  shown = [],
  current = '',
  record = null,
  values = null,
  section = 'overview',
  mode = 'fields',
  dirty = false,
  busy = false,
  loading = false,
  generation = 0,
  running = false;
let previousFolder = '',
  previousFilter = '',
  poll,
  thumbKey = '',
  requested = new URLSearchParams(location.search).get('image');
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
async function api(route, body) {
  const res = await fetch(
    '/descriptions/' + route,
    body === undefined
      ? {}
      : {
          method: 'POST',
          body: JSON.stringify(body),
          headers: { 'Content-Type': 'application/json', 'X-Pair-Editor': '1' },
        },
  );
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw Error(typeof data.detail === 'string' ? data.detail : 'Request failed (' + res.status + ')');
  }
  return res.json();
}
function announce(message, error = false) {
  $('feedback').textContent = message;
  $('feedback').className = error ? 'error' : '';
}
function showError(error) {
  announce(error.message, true);
}
function notice(text) {
  $('notice').hidden = !text;
  $('notice').textContent = text;
}
function safeToLeave() {
  return !busy && (!dirty || confirm('Discard unsaved changes to this description?'));
}
function controls() {
  for (const id of ['save', 'approve', 'json', 'fields', 'chat', 'revert']) $(id).disabled = busy || !record;
  $('revert').disabled = !dirty || busy;
  $('save').disabled = busy || !record || (!dirty && !record.reviewed);
  $('save').textContent = record?.reviewed && !dirty ? 'Reopen' : 'Save draft';
  $('approve').textContent = record?.reviewed && !dirty ? 'Next draft →' : '✓ Review & next';
  $('chatPanel').inert = busy;
  $('formFields').inert = busy;
  $('sections').inert = busy;
  $('raw').readOnly = busy;
  $('folder').disabled = $('filter').disabled = $('viewFilter').disabled = busy;
  $('viewSelect').disabled = busy || $('viewSelect').options.length < 2;
}
function changed() {
  dirty = true;
  highlightEdits();
  announce('Unsaved changes · Ctrl + S saves a draft. Review & next confirms your edits.');
  controls();
}
function checkFace(row) {
  return row.version > 0 && (!row.face_width || row.face_width < 96 || !/^(good)\b/i.test(row.identity));
}
function filtered() {
  const mode = $('filter').value,
    version = $('viewFilter').value;
  return entries.filter(
    (x) =>
      (!$('folder').value || x.sourceName.startsWith($('folder').value + '/')) &&
      (!version || version === x.kind || version === x.role) &&
      (!mode ||
        x.state === mode ||
        (mode === 'check' && checkFace(x)) ||
        (mode === 'waiting' && !x.version && x.state !== 'failed')),
  );
}
function thumbs(center = false) {
  const index = shown.findIndex((x) => x.image === current);
  $('position').textContent = index + 1 + ' / ' + shown.length;
  $('prevImage').disabled = $('nextImage').disabled = shown.length < 2;
  const key = shown.map((x) => x.image + ':' + x.state).join('|');
  if (key !== thumbKey) {
    thumbKey = key;
    const scroll = $('thumbs').scrollLeft;
    $('thumbs').replaceChildren(
      ...shown.map((row) => {
        const b = node('button', null, row.state);
        b.title = row.sourceName + ' · ' + versionLabel(row) + ' · ' + labels[row.state];
        b.setAttribute('aria-label', b.title);
        const img = node('img');
        img.loading = 'lazy';
        img.alt = '';
        img.src = path(row.image) + (row.kind === 'original' ? '' : '&thumb=true');
        b.append(
          img,
          node('em', { reviewed: '✓', draft: '●', working: '…', pending: '○', failed: '!' }[row.state]),
        );
        if (shortCode(row)) b.append(node('span', shortCode(row), 'thumbRole ' + row.role));
        b.onclick = () => navigate(row.image);
        return b;
      }),
    );
    $('thumbs').scrollLeft = scroll;
  }
  Array.from($('thumbs').children).forEach((b, i) => {
    b.classList.toggle('on', index === i);
    b.setAttribute('aria-pressed', String(index === i));
    if (center && i === index)
      $('thumbs').scrollLeft =
        b.offsetLeft - $('thumbs').offsetLeft - ($('thumbs').clientWidth - b.clientWidth) / 2;
  });
}
function navigate(name) {
  if (name !== current && safeToLeave()) openImage(name);
}
function step(delta) {
  const idx = shown.findIndex((x) => x.image === current);
  if (shown.length) navigate(shown[(idx + delta + shown.length) % shown.length].image);
}
function setFilter() {
  if (!safeToLeave()) {
    $('folder').value = previousFolder;
    $('filter').value = previousFilter;
    $('viewFilter').value = previousView;
    return;
  }
  previousView = $('viewFilter').value;
  previousFolder = $('folder').value;
  previousFilter = $('filter').value;
  const active = entries.find((x) => x.image === current);
  shown = filtered();
  openImage(
    shown.find((x) => x.image === current)?.image ||
      shown.find((x) => x.sourceName === active?.sourceName)?.image ||
      shown[0]?.image ||
      '',
  );
}
function showVersions(row) {
  const choices = row ? entries.filter((x) => x.sourceName === row.sourceName) : [];
  const id = choices.map((v) => v.image + v.state + v.active).join('|');
  if ($('viewSelect').dataset.id !== id) {
    $('viewSelect').replaceChildren(
      ...choices.map((v) => new Option(versionLabel(v) + ' · ' + labels[v.state], v.image)),
    );
    $('viewSelect').dataset.id = id;
  }
  $('viewSelect').value = row?.image || '';
  $('viewSelect').disabled = busy || choices.length < 2;
  $('viewSelect').dataset.role = row?.role || '';
  $('viewSelect').title = row?.active
    ? 'Edits apply only to the selected version.'
    : 'Saved edit. This role or mask is currently disabled for pairing.';
}
$('viewSelect').onchange = () => {
  const name = $('viewSelect').value;
  if (!safeToLeave()) {
    $('viewSelect').value = current;
    return;
  }
  if (!shown.some((x) => x.image === name)) {
    $('viewFilter').value = previousView = '';
    $('filter').value = previousFilter = '';
    shown = filtered();
  }
  openImage(name);
};
function showDetail(enabled) {
  $('detail').textContent = enabled ? 'Full' : 'Face';
  $('detail').setAttribute('aria-pressed', String(enabled));
  const img = $('original');
  img.style.cssText = '';
  const box = record?.sapiens.face_box_xyxy;
  if (!box || !enabled) return;
  const { width, height } = record.source;
  const [l, t, r, b] = box;
  const pane = $('canvas');
  const scale = Math.min(pane.clientWidth / ((r - l) * 2), pane.clientHeight / ((b - t) * 1.65));
  img.style.width = width * scale + 'px';
  img.style.height = height * scale + 'px';
  img.style.left = (pane.clientWidth - (l + r) * scale) / 2 + 'px';
  img.style.top = (pane.clientHeight - (t + b) * scale) / 2 + 'px';
}
$('detail').onclick = () => showDetail($('detail').getAttribute('aria-pressed') !== 'true');
new ResizeObserver(() => {
  if ($('detail').getAttribute('aria-pressed') === 'true') showDetail(true);
}).observe($('canvas'));
function updateBadge(row) {
  $('badge').textContent = row ? labels[row.state] : '';
  $('badge').className = row?.state || '';
}
async function openImage(name) {
  const seq = ++generation;
  current = name;
  showDetail(false);
  $('detail').hidden = true;
  dirty = false;
  record = null;
  thread = null;
  $('chatPanel').hidden = true;
  $('scroll').hidden = false;
  values = null;
  const row = shown.find((x) => x.image === name);
  showVersions(row);
  thumbs(true);
  updateBadge(row);
  $('filename').textContent = row
    ? row.sourceName.replace('char-', 'Char ').replace('/', '  /  ')
    : 'No matches';
  $('filename').title = row?.sourceName || '';
  if (name) $('original').src = path(name);
  $('original').hidden = $('zoom').disabled = !name;
  $('size').textContent = '';
  $('faceSize').textContent = '';
  $('sections').replaceChildren();
  $('formFields').replaceChildren();
  $('empty').hidden = false;
  $('empty').textContent = !row
    ? 'No images match this filter.'
    : row.error ||
      (!row.version ? 'Waiting for analysis. You can review other images while this runs.' : 'Loading…');
  $('raw').hidden = true;
  $('raw').value = '';
  loading = !!row?.version;
  controls();
  announce('');
  if (!row) {
    history.replaceState(null, '', '/descriptions');
    return;
  }
  const query = new URLSearchParams({ image: row.sourceName });
  if (row.kind !== 'original') query.set('view', versionCode(row));
  history.replaceState(null, '', '/descriptions?' + query);
  if (!loading) return;
  try {
    const data = await api('item?name=' + encodeURIComponent(name));
    if (seq !== generation) return;
    record = data;
    openThread();
    values = structuredClone(data.description);
    $('empty').hidden = true;
    $('size').textContent =
      (row.kind === 'original' ? 'Original' : row.kind === 'cutout' ? 'Cutout' : 'Edited') +
      ' · ' +
      data.source.width +
      ' × ' +
      data.source.height;
    const s = data.sapiens;
    $('detail').hidden = !s.face_box_xyxy;
    if (s.face_box_xyxy && ['face', 'makeup', 'expression'].includes(section) && mode === 'fields')
      showDetail(true);
    $('faceSize').textContent = s.face_width_px
      ? 'Face ≈ ' + s.face_width_px + ' px wide'
      : 'Face box unconfirmed';
    $('faceSize').title =
      s.model +
      ' · ' +
      s.pose_points +
      ' pose points · ' +
      s.foreground_percent +
      '% foreground. Check face flags widths under 96 px, unconfirmed boxes or lower identity ratings.';
    $('faceSize').classList.toggle('warn', checkFace(row));
    announce(
      !row.active
        ? 'This saved view is inactive for pairing. Reviewing it will not enable it.'
        : record.reviewed
          ? 'Reviewed · Used for new pair drafts. Reopen to return to a draft.'
          : 'Check the description. Reviewing does not approve a pair or change roles.',
    );
    drawFields();
  } catch (e) {
    if (seq === generation) {
      $('empty').textContent = e.message;
      showError(e);
    }
  } finally {
    if (seq === generation) loading = false;
  }
}
function framingCheck() {
  const box = node('div', null, 'wide framingCheck');
  const check = node('button', 'Check framing with Muse');
  box.append(check);
  check.onclick = async () => {
    if (busy || !record) return;
    busy = true;
    controls();
    check.textContent = 'Checking image edges…';
    showDetail(false);
    announce('Muse is checking this version and a close-up of the bottom edge.');
    try {
      const result = await api('framing', { image: current, sha256: record.sha256 });
      const heading = node('div', null, 'row');
      const dismiss = node('button', 'Dismiss');
      heading.append(node('strong', 'Framing suggestions'), node('span', null, 'grow'), dismiss);
      box.replaceChildren(heading);
      dismiss.onclick = () => {
        box.replaceWith(framingCheck());
        announce(dirty ? 'Unsaved changes.' : 'No changes made.');
      };
      for (const [group, fields] of Object.entries(result)) {
        for (const [key, text] of Object.entries(fields)) {
          const item = node('div', null, 'suggestion');
          const action = node('button', 'Use');
          action.setAttribute('aria-label', 'Use suggested ' + title(key));
          const bar = node('div', null, 'row');
          bar.append(node('strong', title(group) + ' · ' + title(key)), node('span', null, 'grow'), action);
          item.append(bar, node('small', 'Current · ' + values[group][key]), node('div', text));
          action.onclick = () => {
            values[group][key] = text;
            const input = box.parentElement.querySelector('[data-field="' + group + '.' + key + '"]');
            if (input) input.value = text;
            action.disabled = true;
            action.textContent = 'Applied';
            changed();
          };
          box.append(item);
        }
      }
      announce('Compare each suggestion with the image. Use only the fields you want, then save.');
      $('scroll').scrollTop = 0;
    } catch (e) {
      showError(e);
      check.textContent = 'Retry framing check';
    } finally {
      busy = false;
      controls();
    }
  };
  return box;
}
// Conversations live only in this page. Keep the rendered version key (including
// role) and source digest separate, even for two pixel-identical cutouts.
const threads = new Map();
let thread;
function openThread() {
  const key = current + ':' + record.sha256;
  if (!threads.has(key)) threads.set(key, { turns: [], scope: '', draft: '' });
  thread = threads.get(key);
}
function fieldTitle(field) {
  return field.split('.').map(title).join(' · ');
}
function askField(field) {
  thread.scope = field;
  setMode('chat');
  $('question').focus();
}
function chatControls() {
  $('sendChat').disabled = busy || !!thread.pending || !$('question').value.trim();
  $('clearChat').disabled = busy || !!thread.pending || !thread.turns.length;
  $('chatScope').disabled = busy || !!thread.pending;
  $('question').readOnly = busy;
}
function applySuggestion(turn, fields) {
  if (busy || thread.pending || turn !== thread.turns.at(-1)) return;
  for (const field of fields) {
    const [group, key] = field.split('.');
    if (values[group][key] !== turn.before[field]) continue;
    values[group][key] = turn.changes[field];
    section = group;
    changed();
  }
  drawChat(true);
}
function drawTurn(turn, latest) {
  const box = node('div', null, 'museReply');
  box.append(node('strong', 'Muse'), node('div', turn.reply, 'chatText'));
  const available = [];
  for (const [field, text] of Object.entries(turn.changes)) {
    const [group, key] = field.split('.');
    const value = values[group][key];
    const item = node('div', null, 'suggestion');
    const bar = node('div', null, 'row');
    bar.append(node('strong', fieldTitle(field)), node('span', null, 'grow'));
    if (latest) {
      const matches = value === turn.before[field];
      if (matches) available.push(field);
      const button = node('button', matches ? 'Apply' : value === text ? 'Applied' : 'Field edited');
      button.disabled = !matches || busy || !!thread.pending;
      button.onclick = () => applySuggestion(turn, [field]);
      bar.append(button);
    }
    item.append(bar, node('small', 'Before · ' + turn.before[field]), node('div', text));
    box.append(item);
  }
  if (available.length > 1) {
    const all = node('button', 'Apply all (' + available.length + ')', 'applyAll');
    all.disabled = busy || !!thread.pending;
    all.onclick = () => applySuggestion(turn, available);
    box.append(all);
  }
  return box;
}
function drawChat(keepScroll = false) {
  const list = $('messages'),
    top = list.scrollTop;
  const scope = $('chatScope');
  scope.replaceChildren(new Option('All fields', ''));
  for (const group of Object.keys(values)) scope.add(new Option(title(group), group));
  const field = thread.scope.includes('.') ? thread.scope : thread.turns.at(-1)?.scope;
  if (field?.includes('.')) scope.add(new Option(fieldTitle(field), field));
  scope.value = thread.scope;
  $('question').value = thread.draft;
  list.replaceChildren();
  const newScope = thread.scope !== thread.turns.at(-1)?.scope;
  if (!thread.turns.length && !thread.pending) {
    list.append(
      node('h2', 'Refine this description'),
      node(
        'p',
        'Muse checks this image version and your current edits. Apply suggestions to the draft, then save when ready.',
        'guide',
      ),
    );
  }
  for (const turn of thread.turns) {
    list.append(
      node('div', turn.question, 'userMessage'),
      drawTurn(turn, !newScope && turn === thread.turns.at(-1)),
    );
  }
  if (newScope && !thread.pending) {
    if (thread.scope.includes('.')) {
      const [group, key] = thread.scope.split('.');
      list.append(node('div', 'Current · ' + (values[group][key] || 'Empty field'), 'currentField'));
    }
    const ideas = thread.scope
      ? [
          [
            'Check accuracy',
            'Check the selected details against the image. Correct any unsupported claims and flag uncertainty.',
          ],
          ['Make more precise', 'Describe the selected details more precisely using only visible evidence.'],
          ['Shorten', 'Shorten the selected wording without losing visible details.'],
        ]
      : [
          [
            'Tighten summary',
            'Rewrite only the summary in one natural sentence with the most distinctive visible details.',
          ],
          [
            'Check pose & gaze',
            'Check hand positions, pose and gaze against the image. Fix any mistakes using viewer directions.',
          ],
          [
            'Clarify outfit',
            'Refine the outfit fields with visible colors, patterns and accessories. Avoid guessing materials.',
          ],
        ];
    for (const [label, prompt] of ideas) {
      const button = node('button', label, 'chatIdea');
      button.onclick = () => {
        thread.draft = $('question').value = prompt;
        chatControls();
        $('question').focus();
      };
      list.append(button);
    }
  }
  if (thread.pending)
    list.append(
      node('div', thread.pending, 'userMessage'),
      node('div', 'Muse is checking the image…', 'guide'),
    );
  if (thread.error) list.append(node('div', thread.error, 'chatError'));
  chatControls();
  list.scrollTop = keepScroll ? top : list.scrollHeight;
}
async function sendChat() {
  const chat = thread;
  const question = chat.draft.trim();
  if (!question || busy || chat.pending || !record) return;
  const snapshot = structuredClone(values);
  const scope = chat.scope;
  const history = chat.turns.slice(-4).map((turn) => ({
    question: (turn.scope ? '[' + turn.scope + '] ' + turn.question : turn.question).slice(0, 1200),
    answer: (turn.reply + '\n' + JSON.stringify(turn.changes)).slice(0, 2400),
  }));
  chat.pending = question;
  chat.draft = chat.error = '';
  drawChat();
  try {
    const { reply, changes } = await api('chat', {
      image: current,
      sha256: record.sha256,
      version: record.version,
      description: snapshot,
      scope,
      message: question,
      history,
    });
    const before = {};
    for (const field of Object.keys(changes)) {
      const [group, key] = field.split('.');
      before[field] = snapshot[group][key];
    }
    chat.turns.push({ question, reply, changes, before, scope });
    if (chat.turns.length > 12) chat.turns.shift();
  } catch (error) {
    chat.error = error.message;
    if (!chat.draft) chat.draft = question;
  } finally {
    chat.pending = '';
    if (chat === thread && mode === 'chat' && record) drawChat();
  }
}
$('question').oninput = () => {
  thread.draft = $('question').value;
  chatControls();
};
$('question').onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    event.stopPropagation();
    sendChat();
  }
};
$('chatScope').onchange = () => {
  thread.scope = $('chatScope').value;
  drawChat();
};
$('clearChat').onclick = () => {
  thread.turns = [];
  thread.error = '';
  drawChat();
  $('question').focus();
};
$('sendChat').onclick = sendChat;
function setMode(next) {
  if (!record || busy || mode === next) return;
  if (mode === 'json') {
    try {
      readRaw();
    } catch (e) {
      showError(e);
      return;
    }
  }
  mode = next;
  showDetail(mode === 'fields' && ['face', 'makeup', 'expression'].includes(section));
  drawFields();
}

function drawFields() {
  controls();
  $('sections').replaceChildren();
  $('formFields').replaceChildren();
  $('scroll').scrollTop = 0;
  for (const id of ['fields', 'json', 'chat']) {
    $(id).classList.toggle('on', mode === id);
    $(id).setAttribute('aria-pressed', String(mode === id));
  }
  $('scroll').hidden = mode === 'chat';
  $('chatPanel').hidden = mode !== 'chat';
  $('raw').hidden = mode !== 'json';
  if (mode === 'chat') return drawChat();
  if (mode === 'json') {
    $('raw').value = JSON.stringify(values, null, 2);
    $('raw').scrollTop = 0;
    return;
  }
  for (const key of Object.keys(values)) {
    const tab = node('button', title(key), key === section ? 'on' : '');
    tab.setAttribute('aria-pressed', String(key === section));
    tab.dataset.section = key;
    tab.onclick = () => {
      section = key;
      showDetail(['face', 'makeup', 'expression'].includes(section));
      drawFields();
    };
    $('sections').append(tab);
  }
  if (section === 'camera') $('formFields').append(framingCheck());
  if (tips[section]) $('formFields').append(node('span', tips[section], 'guide'));
  if (section === 'quality') {
    const s = record.sapiens;
    const line = node('div', null, 'metrics');
    line.append(
      node('strong', s.model),
      node('span', s.pose_points ? s.pose_points + ' pose points' : 'Pose unconfirmed'),
      node('span', s.foreground_percent + '% foreground'),
      node('span', s.face_width_px ? 'Face ≈ ' + s.face_width_px + ' px wide' : 'Face box unconfirmed'),
    );
    line.append(
      node(
        'small',
        'Check face flags unconfirmed boxes, widths under 96 px and lower identity ratings. This is a review aid.',
      ),
    );
    $('formFields').append(line);
  }
  for (const [key, text] of Object.entries(values[section])) {
    const field = section + '.' + key;
    const wide = key === 'summary' || key === 'review_notes' || text.length > 95;
    const fieldBox = node('div', null, wide ? 'descriptionField wide' : 'descriptionField');
    const bar = node('div', null, 'row');
    const label = node('label', title(key));
    label.htmlFor = 'edit-' + field;
    const ask = node('button', 'Ask Muse', 'askField');
    ask.setAttribute('aria-label', 'Ask Muse about ' + title(key));
    ask.onclick = () => askField(field);
    bar.append(label, node('span', null, 'grow'), ask);
    const inp = node('textarea');
    inp.id = label.htmlFor;
    inp.dataset.field = field;
    inp.rows = key === 'summary' ? 3 : 1;
    inp.value = text;
    inp.maxLength = 1200;
    inp.oninput = () => {
      values[section][key] = inp.value;
      changed();
    };
    fieldBox.append(bar, inp);
    $('formFields').append(fieldBox);
  }
  highlightEdits();
}
function highlightEdits() {
  if (mode !== 'fields') return;
  for (const tab of $('sections').children) {
    const group = tab.dataset.section;
    tab.classList.toggle(
      'edited',
      Object.keys(values[group]).some((k) => values[group][k] !== record.description[group][k]),
    );
  }
  for (const input of $('formFields').querySelectorAll('[data-field]')) {
    const [group, key] = input.dataset.field.split('.');
    input.classList.toggle('edited', input.value !== record.description[group][key]);
  }
}
function readRaw() {
  let obj;
  try {
    obj = JSON.parse($('raw').value);
  } catch (err) {
    throw Error('Invalid JSON. ' + err.message);
  }
  const shape = (a, b) =>
    a &&
    typeof a === 'object' &&
    !Array.isArray(a) &&
    Object.keys(a).length === Object.keys(b).length &&
    Object.keys(b).every((k) => Object.hasOwn(a, k));
  if (
    !shape(obj, record.description) ||
    !Object.keys(record.description).every(
      (g) =>
        shape(obj[g], record.description[g]) && Object.values(obj[g]).every((v) => typeof v === 'string'),
    )
  ) {
    throw Error('Keep all sections and fields. Edit only the text inside each field.');
  }
  values = obj;
}
function nextDraft(name) {
  const i = entries.findIndex((x) => x.image === name);
  const next = [...entries.slice(i + 1), ...entries.slice(0, i)].find(
    (x) => x.state === 'draft' && shown.some((y) => y.image === x.image),
  );
  if (next) openImage(next.image);
  else if (!shown.some((x) => x.image === current)) openImage(shown[0]?.image || '');
  else announce('No other unreviewed drafts in the current filter.');
}
async function save(reviewed) {
  if (!record || busy) return;
  if (!dirty && record.reviewed && reviewed) {
    nextDraft(current);
    return;
  }
  try {
    if (mode === 'json') readRaw();
    for (const [group, fields] of Object.entries(values)) {
      for (const [key, text] of Object.entries(fields)) {
        if (!text.trim() || text.length > 1200)
          throw Error(title(group) + ' · ' + title(key) + ' needs 1–1200 characters.');
      }
    }
    busy = true;
    controls();
    announce('Saving…');
    const name = current;
    const response = await api('save', {
      image: name,
      version: record.version,
      sha256: record.sha256,
      reviewed,
      description: values,
    });
    dirty = false;
    record = response;
    values = structuredClone(record.description);
    busy = false;
    const row = entries.find((x) => x.image === name);
    Object.assign(row, {
      state: reviewed ? 'reviewed' : 'draft',
      version: record.version,
      identity: values.quality.identity_reference,
    });
    $('faceSize').classList.toggle('warn', checkFace(row));
    updateBadge(row);
    showVersions(row);
    drawFields();
    shown = filtered();
    thumbs();
    updateCounts();
    announce(reviewed ? 'Reviewed and saved.' : 'Draft saved. Review when ready.');
    if (reviewed) nextDraft(name);
    else if (!shown.some((x) => x.image === name)) openImage(shown[0]?.image || '');
  } catch (e) {
    showError(e);
  } finally {
    busy = false;
    controls();
  }
}
function updateCounts() {
  const reviewed = entries.filter((x) => x.state === 'reviewed').length;
  const ready = entries.filter((x) => x.version).length;
  $('sync').textContent = reviewed + ' / ' + entries.length + ' reviewed';
  $('runBar').style.width = (100 * (running ? ready : reviewed)) / Math.max(entries.length, 1) + '%';
  $('runText').textContent = running
    ? ready + ' / ' + entries.length + ' ready · ' + ($('runText').dataset.stage || 'Working')
    : ready + ' / ' + entries.length + ' ready · ' + reviewed + ' reviewed';
  $('processImages').hidden = !running && ready === entries.length;
  $('processImages').textContent = running ? 'Pause' : 'Generate missing';
  $('download').disabled = !ready;
}
async function refresh() {
  clearTimeout(poll);
  try {
    const status = await api('status');
    if (busy) return;
    running = status.running;
    entries = status.images.map((row) => ({ ...row, sourceName: row.image, image: row.key }));
    for (const option of $('viewFilter').options) {
      option.dataset.label ||= option.text;
      option.text =
        option.dataset.label +
        ' (' +
        entries.filter((x) => !option.value || x.role === option.value || x.kind === option.value).length +
        ')';
    }
    $('runText').dataset.stage = status.stage.split(' · ')[0];
    $('runText').title = [
      status.stage,
      (status.shared_versions ?? status.cache_hits) + ' versions share analysis of identical pixels',
    ]
      .filter(Boolean)
      .join(' · ');
    updateCounts();
    $('processImages').disabled = status.pausing;
    if (status.pausing) $('processImages').textContent = 'Pausing…';
    const failed = entries.filter((x) => x.error).length;
    notice(
      status.error ||
        (failed ? failed + ' failed. Filter by Failed to inspect and retry missing descriptions.' : ''),
    );
    if ($('folder').options.length === 1) {
      for (const group of new Set(entries.map((x) => x.image.split('/')[0])))
        $('folder').add(new Option(group.replace('char-', 'Char '), group));
    }
    shown = filtered();
    const row = shown.find((x) => x.image === current);
    if (!current || (!row && !dirty)) {
      const name =
        shown.find((x) => x.sourceName === requested && versionCode(x) === requestedView)?.image ||
        shown.find((x) => x.sourceName === requested)?.image ||
        shown[0]?.image ||
        '';
      requested = null;
      openImage(name);
    } else if (row?.version && !record && !loading) openImage(current);
    else {
      if (!record && row) updateBadge(row);
      if (row) showVersions(row);
      if (row?.error) $('empty').textContent = row.error;
      thumbs();
    }
  } catch (e) {
    notice(e.message);
  } finally {
    if (running || !entries.length || busy) poll = setTimeout(refresh, 3500);
  }
}
$('processImages').onclick = async () => {
  $('processImages').disabled = true;
  try {
    await api(running ? 'pause' : 'start', {});
    await refresh();
  } catch (e) {
    notice(e.message);
    $('processImages').disabled = false;
  }
};
$('download').onclick = async () => {
  $('download').disabled = true;
  try {
    const docs = await api('export');
    const a = node('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(docs, null, 2)], { type: 'application/json' }));
    a.download = 'pair-studio-descriptions.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) {
    notice(e.message);
  } finally {
    $('download').disabled = false;
  }
};
$('viewFilter').onchange = $('folder').onchange = $('filter').onchange = setFilter;
$('prevImage').onclick = () => step(-1);
$('nextImage').onclick = () => step(1);
$('raw').oninput = changed;
for (const id of ['fields', 'chat', 'json']) $(id).onclick = () => setMode(id);
$('save').onclick = () => save(false);
$('approve').onclick = () => save(true);
$('revert').onclick = () => {
  if (safeToLeave()) openImage(current);
};
$('original').onclick = $('zoom').onclick = () => {
  $('full').src = path(current);
  $('full').className = '';
  $('lightbox').showModal();
};
$('full').onclick = () => $('full').classList.toggle('zoomed');
$('closeZoom').onclick = () => $('lightbox').close();
window.addEventListener('beforeunload', (event) => {
  if (dirty || busy) {
    event.preventDefault();
    event.returnValue = '';
  }
});
document.addEventListener('keydown', (e) => {
  if ($('lightbox').open || e.target === $('question')) return;
  if (e.ctrlKey || e.metaKey) {
    if (e.key.toLowerCase() === 's' || e.key === 'Enter') {
      e.preventDefault();
      if (e.key === 'Enter' || dirty) save(e.key === 'Enter');
    }
    return;
  }
  if (e.target.matches('textarea,select,input')) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    step(e.key === 'ArrowLeft' ? -1 : 1);
  }
});
controls();
refresh();
