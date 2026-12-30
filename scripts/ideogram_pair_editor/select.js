'use strict';
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const x = document.createElement(tag);
  if (text != null) x.textContent = text;
  if (cls) x.className = cls;
  return x;
};
const icon = (d) => {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'),
    path = document.createElementNS(svg.namespaceURI, 'path');
  svg.setAttribute('viewBox', '0 0 24 24');
  path.setAttribute('d', d);
  svg.append(path);
  return svg;
};
const button = (label, handler, cls) => {
  const b = el('button', label, cls);
  b.onclick = handler;
  return b;
};
const base = (n) => n.split('/')[1];
const uri = (n) => n.split('/').map(encodeURIComponent).join('/');
function primaryVersion(c) {
  if (c?.target) return 'target';
  if (c?.subjects?.ref?.enabled) return 'ref';
  if (c?.subjects?.target?.enabled) return 'target';
  if (c?.ref && !c.clean_target) return 'ref';
  return c?.clean_target && (c.role !== 'ref' || !c.clean_ref) ? 'target' : c?.clean_ref ? 'ref' : 'original';
}
function sourceUrl(n, version, unmasked = false) {
  if (!unmasked && data.choices[n]?.subjects?.[version]?.enabled) return imageUrl(n, version) + '&full=true';
  const token = data.choices[n]?.['clean_' + version];
  return token ? cleanUrl(n, token) : '/image/' + uri(n);
}
const imageUrl = (n, side) =>
  side
    ? '/crop/' + side + '/' + uri(n) + '?v=' + (data.choices[n]?.updated || 0)
    : sourceUrl(n, primaryVersion(data.choices[n]));
const sides = ['ref', 'target'],
  roleNames = { ref: 'Reference', target: 'Target', both: 'Both', skip: 'Skipped', unset: 'Unmarked' };
const thumbNames = { ref: 'R', target: 'T', both: 'R+T', skip: '×', unset: '' };
let data,
  all,
  current,
  shortcutSide,
  displayedVersion = 'original',
  choice,
  side,
  rect,
  drag,
  ready = false,
  saving = false,
  advanceAfterSave = false,
  groups,
  job,
  ticker,
  timeout;
const folder = () => current.split('/')[0];
const marked = (r) => r && r !== 'unset';
const role = (n) => data.choices[n]?.role || 'unset';
const has = (r, k) => r === k || r === 'both';
const width = () => $('photo').naturalWidth,
  height = () => $('photo').naturalHeight;
const original = () => [0, 0, width(), height()];
const size = (box) => (box ? box[2] - box[0] + ' × ' + (box[3] - box[1]) : 'Full image');
const count = (files, fn) => files.filter((n) => fn(role(n))).length;
const clamp = (x, l, h) => Math.max(l, Math.min(x, h));
function notify(msg) {
  clearTimeout(timeout);
  $('toast').textContent = msg;
  $('toast').hidden = false;
  timeout = setTimeout(() => ($('toast').hidden = true), 4500);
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
  const v = await res.json();
  if (!res.ok)
    throw Error(typeof v.detail === 'string' ? v.detail : 'Check the selected area and try again.');
  return v;
}
function progress() {
  const n = count(all, marked),
    pct = Math.round((100 * n) / all.length);
  $('done').textContent = n + ' of ' + all.length + ' marked';
  $('percent').textContent = pct + '%';
  $('progress').querySelector('.track div').style.width = pct + '%';
  $('groups').replaceChildren();
  for (const [d, files] of Object.entries(data.images)) {
    const tab = button(
      'Char ' + d.split('-')[1],
      () => go(files.find((n) => !marked(role(n))) || files[0]),
      d === folder() ? 'on' : '',
    );
    tab.title = data.styles[d] + ' · marked / total';
    tab.append(el('small', count(files, marked) + '/' + files.length));
    $('groups').append(tab);
  }
  const list = data.images[folder()];
  $('counts').textContent =
    count(list, (r) => has(r, 'ref')) +
    ' references  ·  ' +
    count(list, (r) => has(r, 'target')) +
    ' targets  ·  ' +
    count(list, (r) => r === 'skip') +
    ' skipped in this folder';
}
function updateThumb(b, n) {
  const r = role(n);
  b.className = r + (current === n ? ' active' : '');
  b.title = base(n) + ' · ' + roleNames[r];
  b.querySelector('b').textContent = thumbNames[r];
  b.querySelector('b').hidden = r === 'unset';
}
function display(n) {
  const list = data.images[n.split('/')[0]],
    changed = !current || folder() !== n.split('/')[0];
  current = n;
  choice = data.choices[n] || {
    name: n,
    role: 'unset',
    ref: null,
    target: null,
    updated: 0,
    clean_ref: null,
    clean_target: null,
    subjects: {},
  };
  shortcutSide = choice.role === 'ref' ? 'ref' : 'target';
  localStorage.setItem('pair-select-current', current);
  $('file').textContent = base(n);
  $('dims').textContent = '';
  $('pos').textContent = list.indexOf(n) + 1 + ' / ' + list.length;
  ready = false;
  showSource(primaryVersion(choice));
  if ($('photo').complete && width()) $('photo').onload();
  if (changed) {
    $('tray').replaceChildren();
    for (const p of list) {
      const b = button(null, () => go(p)),
        img = el('img');
      img.alt = base(p);
      img.loading = 'lazy';
      img.src = imageUrl(p);
      b.append(img, el('b'));
      $('tray').append(b);
    }
  }
  list.forEach((p, i) => updateThumb($('tray').children[i], p));
  $('tray').querySelector('.active')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  progress();
  drawRoles();
}
function go(n) {
  if (!n || saving || !leaveCrop()) return;
  display(n);
}
function advance(by, unmarked = false) {
  const start = all.indexOf(current);
  for (let i = 1; i <= all.length; i++) {
    const p = all[(start + by * i + all.length) % all.length];
    if (!unmarked || !marked(role(p))) {
      if (p !== current) go(p);
      else notify('Choose a role or skip this image first.');
      return;
    }
  }
  location.href = '/descriptions';
}
function idleLabel() {
  $('sync').textContent = job?.running ? 'Batch running' : saving ? 'Saving…' : 'Saved locally';
}
async function save(change) {
  if (saving) return false;
  saving = true;
  let savedOK = false;
  idleLabel();
  try {
    const saved = await api('/selection', { ...choice, ...change });
    if (saved.role !== choice.role) shortcutSide = saved.role === 'ref' ? 'ref' : 'target';
    choice = saved;
    data.choices[current] = saved;
    if (!has(saved.role, 'ref') && data.fixed[folder()] === current) delete data.fixed[folder()];
    if (!editing()) fit();
    progress();
    drawRoles();
    updateThumb($('tray').querySelector('.active'), current);
    savedOK = true;
    return true;
  } catch (e) {
    notify(e.message);
    return false;
  } finally {
    saving = false;
    idleLabel();
    const proceed = advanceAfterSave;
    advanceAfterSave = false;
    if (proceed && savedOK && !editing() && !$('curate').hidden) advance(1, true);
  }
}
function toggle(k) {
  if (!leaveCrop()) return;
  const r = choice.role,
    other = k === 'ref' ? 'target' : 'ref';
  save({ role: has(r, k) ? (r === 'both' ? other : 'unset') : r === other ? 'both' : k });
}
const usesClean = (k) => !!choice['clean_' + k];
const hasCleanup = () => usesClean('ref') || usesClean('target');
function showSource(version) {
  const src = sourceUrl(current, version, erasing || !!sam);
  if ($('photo').getAttribute('src') !== src) $('photo').src = src;
  displayedVersion = version;
  const params = new URLSearchParams({ image: current });
  if (sides.includes(version)) {
    const masked = !erasing && !sam && choice.subjects?.[version]?.enabled;
    if (masked || usesClean(version) || choice[version]) {
      params.set('view', version + (masked ? '-cutout' : '-scene'));
    }
  }
  document.querySelectorAll('.descriptionLink').forEach((a) => {
    a.href = '/descriptions?' + params;
  });
  fit();
  for (const b of $('compareClean').children) {
    const active = b.dataset.version === version;
    b.classList.toggle('on', active);
    b.setAttribute('aria-pressed', active);
    b.onclick = () => {
      if (sides.includes(b.dataset.version)) {
        shortcutSide = b.dataset.version;
        drawRoles();
      }
      showSource(b.dataset.version);
    };
  }
}
function addScope(parent, scope, handler) {
  const label = el('label', 'Use cleaned image for', 'scopeLabel');
  const sel = el('select');
  for (const [value, name] of [
    ['target', 'Target only'],
    ['ref', 'Reference only'],
    ['both', 'Both roles'],
  ])
    sel.add(new Option(name, value));
  sel.value = scope;
  sel.onchange = () => handler(sel);
  label.append(sel);
  $(parent).replaceChildren(label);
}
const alternateSide = () => (shortcutSide === 'ref' ? 'target' : 'ref');
const acceptHint = el('div', null, 'acceptHint');
const acceptLabel = el('span');
acceptHint.append(el('kbd', 'Space'), acceptLabel);
$('next').before(acceptHint);
const keyHint = el('div', null, 'toolKeys');
const keyRole = button(
  '',
  () => {
    shortcutSide = alternateSide();
    drawRoles();
    showSource(shortcutSide);
  },
  'link',
);
keyHint.append(
  el('kbd', 'E'),
  el('span', 'Erase'),
  el('kbd', 'W'),
  el('span', 'Crop'),
  el('span', null, 'grow'),
  keyRole,
);
$('roleCards').before(keyHint);
function drawRoles() {
  $('samOpen').disabled = !ready;
  $('samOpen').title = 'Select on the ' + roleNames[shortcutSide].toLowerCase() + ' image';
  acceptLabel.textContent =
    choice.role === 'unset'
      ? 'Accept as both and advance'
      : choice.role === 'skip'
        ? 'Keep skipped and advance'
        : 'Keep ' + roleNames[choice.role].toLowerCase() + ' and advance';

  keyRole.textContent = roleNames[shortcutSide] + ' ⇄';
  keyRole.title = 'Switch shortcuts to ' + roleNames[alternateSide()] + ' or hold Shift for the other role';
  keyRole.setAttribute(
    'aria-label',
    'Editing shortcuts for ' + roleNames[shortcutSide] + '. Switch to ' + roleNames[alternateSide()],
  );
  const r = choice.role;
  const separate = choice.clean_ref && choice.clean_target && choice.clean_ref !== choice.clean_target;
  $('savedScope').hidden = !hasCleanup();
  if (separate) {
    $('savedScope').replaceChildren(el('p', 'Reference and target have separate cleanups.', 'separate'));
  } else if (hasCleanup()) {
    const shared = choice.clean_ref || choice.clean_target;
    const scope = choice.clean_ref && choice.clean_target ? 'both' : choice.clean_ref ? 'ref' : 'target';
    addScope('savedScope', scope, async (sel) => {
      sel.disabled = true;
      if (
        await save({
          clean_ref: has(sel.value, 'ref') ? shared : null,
          clean_target: has(sel.value, 'target') ? shared : null,
        })
      ) {
        showSource(primaryVersion(choice));
        notify('Updated which roles use this cleanup.');
      } else drawRoles();
    });
  }
  $('roleCards').replaceChildren();
  for (const k of sides) {
    const isRef = k === 'ref',
      selected = has(r, k);
    const card = el('div', null, 'roleCard ' + k + (selected ? ' selected' : '')),
      top = button(null, () => toggle(k), 'toggle');
    top.setAttribute('aria-pressed', selected);
    top.setAttribute('aria-label', roleNames[k]);
    const label = el('div', null, 'label');
    label.append(
      el('strong', roleNames[k]),
      el(
        'small',
        isRef
          ? 'Shows who the character is. Choose a clear, recognizable view.'
          : 'Shows the result to learn. Choose a useful pose, outfit or setting.',
      ),
    );
    if (hasCleanup())
      label.querySelector('strong').append(el('span', usesClean(k) ? 'Cleaned' : 'Original', 'versionTag'));
    top.append(
      icon(
        isRef
          ? 'M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM7 18c0-5 10-5 10 0'
          : 'M3 5h18v14H3zM3 16l5-5 4 4 3-3 6 6M17 9a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
      ),
      label,
      el('span', null, 'box'),
    );
    const row = el('div', null, 'row under'),
      crop = button(choice[k] ? 'Edit crop' : 'Crop', () => startCrop(k));
    crop.prepend(icon('M6 2v14q0 2 2 2h14M2 6h14q2 0 2 2v14'));
    crop.setAttribute('aria-label', 'Crop ' + roleNames[k].toLowerCase());
    crop.disabled = !ready || side === k;
    if (!selected) crop.title = 'Applying a crop also selects this role';
    const erase = button('Erase', () => startErase(k), 'eraseRole');
    erase.prepend(icon('M4 15 14 4l6 6-9 10H8zM8 11l6 6m-3 3h10'));
    erase.setAttribute('aria-label', 'Erase ' + roleNames[k].toLowerCase());
    erase.title = 'Erase on both roles or just the ' + roleNames[k].toLowerCase();
    erase.disabled = !ready || !!side;
    for (const [action, key] of [
      [crop, 'W'],
      [erase, 'E'],
    ]) {
      const shortcut = (k === shortcutSide ? '' : 'Shift+') + key;
      action.setAttribute('aria-keyshortcuts', shortcut);
      action.title = (action.title || action.getAttribute('aria-label')) + ' (' + shortcut + ')';
    }
    row.append(crop, erase, el('span', null, 'grow'));
    if (choice[k] || hasCleanup() || choice.subjects?.[k]?.enabled) {
      const pic = el('img', null, 'cropSample');
      pic.alt = roleNames[k] + ' preview';
      pic.title = roleNames[k] + ' · ' + size(choice[k]);
      pic.src = imageUrl(current, k);
      row.append(pic);
    }
    row.append(el('kbd', k[0].toUpperCase()));
    card.append(top, row);
    drawSubjectControls(card, k, selected);
    $('roleCards').append(card);
  }
  if (sides.some((k) => choice.subjects?.[k]?.both && has(r, k))) {
    const note =
      r === 'both'
        ? 'Each version gets its own draft, including background edits of this image.'
        : 'Drafts with and without the background are reviewed separately.';
    $('roleCards').append(el('p', note, 'intro'));
  }
  $('skip').classList.toggle('selected', r === 'skip');
  $('skip').setAttribute('aria-pressed', r === 'skip');
  $('next').textContent = all.every((n) => marked(role(n))) ? 'Review descriptions →' : 'Next unmarked image →';
  $('clear').disabled = r === 'unset' && !choice.ref && !choice.target;
}
$('skip').onclick = () => {
  if (leaveCrop()) save({ role: choice.role === 'skip' ? 'unset' : 'skip' });
};
$('clear').onclick = () => {
  if (!leaveCrop()) return;
  if ((choice.ref || choice.target) && !confirm('Clear both crops and roles for this image?')) return;
  save({ role: 'unset', ref: null, target: null });
};
$('prev').onclick = () => advance(-1);
$('forward').onclick = () => advance(1);
$('next').onclick = () => advance(1, true);
// Keep the view center in image fractions. The saved rectangle and mask never
// leave source coordinates, including across resizes and preview swaps.
const viewport = $('viewport');
const camera = { zoom: 1, x: 0.5, y: 0.5 };
let pan = null,
  hand = false,
  space = false,
  pendingTap = null;
let sam = null;
const editing = () => Boolean(side || erasing || sam);
const maxZoom = 16;
function updateHand() {
  viewport.classList.toggle('canPan', hand || space);
  viewport.classList.toggle('panning', !!pan);
  $('panMode').setAttribute('aria-pressed', String(hand));
  if (hand || space || pan) $('brushRing').hidden = true;
}
function fit() {
  if (!ready || $('curate').hidden || !width() || !height()) return;
  const vw = viewport.clientWidth,
    vh = viewport.clientHeight,
    padding = side ? 32 : 0;
  if (vw <= padding || vh <= padding) return;
  // Clip the full source to the saved rectangle only while comparing versions.
  // Intrinsic image dimensions always remain the coordinate system for editing.
  const box = !editing() && sides.includes(displayedVersion) && choice[displayedVersion];
  const [left, top, right, bottom] = box || original();
  const cw = right - left,
    ch = bottom - top;
  const scale = Math.min((vw - padding) / cw, (vh - padding) / ch) * camera.zoom;
  const w = cw * scale,
    h = ch * scale;
  $('frame').style.overflow = box ? 'hidden' : 'visible';
  Object.assign($('photo').style, {
    width: width() * scale + 'px',
    height: height() * scale + 'px',
    left: -left * scale + 'px',
    top: -top * scale + 'px',
  });
  $('dims').textContent = size(box || original());
  // Limit panning so at least the original fit area stays covered by the image.
  const edge = 0.5 / camera.zoom;
  camera.x = clamp(camera.x, edge, 1 - edge);
  camera.y = clamp(camera.y, edge, 1 - edge);
  Object.assign($('frame').style, {
    width: w + 'px',
    height: h + 'px',
    left: vw / 2 - camera.x * w + 'px',
    top: vh / 2 - camera.y * h + 'px',
  });
  $('magnification').textContent = Math.round(camera.zoom * 100) + '%';
  $('zoomOut').disabled = $('panMode').disabled = camera.zoom === 1;
  $('zoomIn').disabled = camera.zoom === maxZoom;
  if (side) paint();
  if (erasing) updateBrushSize();
}
function resetView() {
  camera.zoom = 1;
  camera.x = camera.y = 0.5;
  hand = space = false;
  pendingTap = null;
  if (pan && viewport.hasPointerCapture(pan.id)) viewport.releasePointerCapture(pan.id);
  pan = null;
  $('brushRing').hidden = true;
  updateHand();
  fit();
}
function magnify(factor, e) {
  if (!editing() || !ready || drag || drawing || pan) return;
  const z = clamp(camera.zoom * factor, 1, maxZoom);
  if (z <= 1.001) return resetView();
  if (e) {
    const f = $('frame').getBoundingClientRect();
    const ax = clamp((e.clientX - f.left) / f.width, 0, 1);
    const ay = clamp((e.clientY - f.top) / f.height, 0, 1);
    const shift = 1 - camera.zoom / z;
    camera.x += (ax - camera.x) * shift;
    camera.y += (ay - camera.y) * shift;
  }
  camera.zoom = z;
  $('brushRing').hidden = true;
  fit();
}
$('zoomIn').onclick = () => magnify(1.5);
$('zoomOut').onclick = () => magnify(1 / 1.5);
$('fitImage').onclick = resetView;
$('panMode').onclick = () => {
  hand = !hand;
  updateHand();
};
viewport.addEventListener(
  'wheel',
  (e) => {
    if (!editing()) return;
    e.preventDefault();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? viewport.clientHeight : 1);
    magnify(Math.exp(clamp(-delta * (e.ctrlKey ? 0.012 : 0.003), -0.7, 0.7)), e);
  },
  { passive: false },
);
// Capture pan gestures before the crop handles or paint canvas see a press.
viewport.addEventListener(
  'pointerdown',
  (e) => {
    if (!editing() || !(e.button === 1 || (e.button === 0 && (hand || space)))) return;
    e.preventDefault();
    e.stopPropagation();
    if (pan || drag || drawing || !e.isPrimary) return;
    viewport.setPointerCapture(e.pointerId);
    const f = $('frame').getBoundingClientRect();
    pan = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      cx: camera.x,
      cy: camera.y,
      w: f.width,
      h: f.height,
    };
    updateHand();
  },
  true,
);
viewport.addEventListener(
  'pointermove',
  (e) => {
    if (!editing()) return;
    if (!pan) {
      if ((hand || space) && !drawing && !drag) e.stopPropagation();
      return;
    }
    e.stopPropagation();
    if (e.pointerId !== pan.id) return;
    camera.x = pan.cx - (e.clientX - pan.x) / pan.w;
    camera.y = pan.cy - (e.clientY - pan.y) / pan.h;
    fit();
  },
  true,
);
function finishPan(e) {
  if (pan?.id === e.pointerId) {
    pan = null;
    updateHand();
  }
}
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'])
  viewport.addEventListener(type, finishPan);
viewport.onauxclick = (e) => {
  if (editing() && e.button === 1) e.preventDefault();
};
// Commit on release only if the same action was ready when the tap began.
// A preview completing during a hold must never turn that hold into approval.
function tapAction() {
  if (!editing() || processing || saving || drawing || drag || pan || !ready || $('curate').hidden)
    return null;
  const button = sam ? $('samApply') : side ? $('applyCrop') : $('repair');
  return button.disabled ? null : button;
}
function releaseSpace() {
  pendingTap = null;
  space = false;
  updateHand();
}
function cancelTap() {
  pendingTap = null;
}
window.addEventListener('pointerdown', cancelTap, true);
window.addEventListener('wheel', cancelTap, { capture: true, passive: true });
window.addEventListener(
  'keyup',
  (e) => {
    if (e.code !== 'Space' || !space) return;
    e.preventDefault();
    const tap = pendingTap;
    releaseSpace();
    if (tap && tap.button === tapAction() && tap.preview === preview && e.timeStamp - tap.time < 600)
      tap.button.click();
  },
  true,
);
window.addEventListener('blur', () => {
  pan = null;
  releaseSpace();
});
window.addEventListener(
  'keydown',
  (e) => {
    if (
      !editing() ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.isComposing ||
      e.target.isContentEditable ||
      e.target.matches('select,textarea,input:not([type=range]):not([type=checkbox])')
    )
      return;
    if (e.code !== 'Space') cancelTap();
    if (e.code === 'Space') {
      e.preventDefault();
      if (e.repeat || space) return;
      const button = tapAction();
      pendingTap = button ? { button, preview, time: e.timeStamp } : null;
      space = true;
      updateHand();
    } else if (e.key === '+' || e.key === '=') magnify(1.5);
    else if (e.key === '-') magnify(1 / 1.5);
    else if (e.key === '0' && !drag && !drawing) resetView();
    else return;
    e.preventDefault();
  },
  true,
);
$('photo').onload = () => {
  ready = true;
  fit();
  drawRoles();
};
$('photo').onerror = () => notify('Cannot display this image.');
new ResizeObserver(fit).observe($('viewport'));
function startCrop(k) {
  if (saving || !ready || !leaveCrop()) return;
  side = k;
  rect = choice[k] || original();
  showSource(k);
  $('layout').classList.add('cropping');
  $('layout').style.setProperty('--accent', k === 'ref' ? 'var(--teal)' : 'var(--violet)');
  $('cropBadge').hidden = $('cropBox').hidden = $('cropTools').hidden = false;
  $('cropName').textContent = roleNames[k] + ' crop';
  $('bothCrops').checked = true;
  cropHelp();
  $('copyCrop').disabled = !choice[k === 'ref' ? 'target' : 'ref'];
  $('copyCrop').textContent = k === 'ref' ? 'Copy target' : 'Copy reference';
  drawRoles();
  resetView();
  $('cropTools').scrollIntoView({ block: 'nearest' });
}
function leaveCrop(force = false) {
  if (sam && !closeSam(force)) return false;
  if (erasing) return leaveErase(force);
  if (!side) return true;
  if (
    !force &&
    JSON.stringify(rect) !== JSON.stringify(choice[side] || original()) &&
    !confirm('Discard this crop?')
  )
    return false;
  side = null;
  drag = null;
  $('layout').classList.remove('cropping');
  $('cropBox').hidden = $('cropTools').hidden = $('cropBadge').hidden = true;
  drawRoles();
  resetView();
  return true;
}
function paint() {
  const [l, t, r, b] = rect;
  Object.assign($('cropBox').style, {
    left: (l / width()) * 100 + '%',
    top: (t / height()) * 100 + '%',
    width: ((r - l) / width()) * 100 + '%',
    height: ((b - t) / height()) * 100 + '%',
  });
  $('cropBadge').textContent = size(rect) + ' px' + (Math.min(r - l, b - t) < 256 ? ' · Small crop' : '');
  $('applyCrop').disabled = Math.min(r - l, b - t) < 32;
}
for (const [dir, x, y] of [
  ['nw', 0, 0],
  ['ne', 100, 0],
  ['sw', 0, 100],
  ['se', 100, 100],
  ['n', 50, 0],
  ['e', 100, 50],
  ['s', 50, 100],
  ['w', 0, 50],
]) {
  const handle = el('span');
  handle.dataset.dir = dir;
  Object.assign(handle.style, { left: x + '%', top: y + '%', cursor: dir + '-resize' });
  $('cropBox').append(handle);
}
function point(e) {
  const f = $('frame').getBoundingClientRect();
  return [
    clamp(Math.round(((e.clientX - f.left) * width()) / f.width), 0, width()),
    clamp(Math.round(((e.clientY - f.top) * height()) / f.height), 0, height()),
  ];
}
$('frame').onpointerdown = (e) => {
  if (!side || !e.isPrimary || e.button !== 0 || pan) return;
  e.preventDefault();
  $('frame').setPointerCapture(e.pointerId);
  const full = JSON.stringify(rect) === JSON.stringify(original());
  const dir = e.target.dataset.dir || (e.target === $('cropBox') && !full ? 'move' : 'new');
  drag = { p: point(e), dir, rect };
};
$('frame').onpointermove = (e) => {
  if (!drag || !e.isPrimary) return;
  const [x, y] = point(e),
    [a, b] = drag.p,
    d = drag.dir;
  let [l, t, r, h] = drag.rect;
  if (d === 'new') rect = [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)];
  else if (d === 'move') {
    const dx = clamp(x - a, -l, width() - r),
      dy = clamp(y - b, -t, height() - h);
    rect = [l + dx, t + dy, r + dx, h + dy];
  } else {
    if (d.includes('w')) l = Math.min(x, r - 32);
    if (d.includes('e')) r = Math.max(x, l + 32);
    if (d.includes('n')) t = Math.min(y, h - 32);
    if (d.includes('s')) h = Math.max(y, t + 32);
    rect = [l, t, r, h];
  }
  paint();
};
$('frame').onlostpointercapture = () => {
  if (drag) {
    if ($('applyCrop').disabled) {
      rect = drag.rect;
      paint();
      notify('Select at least 32 × 32 pixels.');
    }
    drag = null;
  }
};
$('resetCrop').onclick = () => {
  rect = original();
  resetView();
};
$('copyCrop').onclick = () => {
  rect = choice[side === 'ref' ? 'target' : 'ref'];
  resetView();
};
$('cancelCrop').onclick = () => leaveCrop(true);
function cropHelp() {
  const both = $('bothCrops').checked;
  $('applyCrop').textContent = both ? 'Apply to both' : 'Apply';
  $('tapAction').textContent = both ? 'Apply to both' : 'Apply crop';
  $('cropHelp').textContent = both
    ? 'Selects both roles and uses the same area. Each keeps its own cleanup.'
    : 'Selects the ' + roleNames[side].toLowerCase() + ' role and saves its crop.';
}
$('bothCrops').onchange = cropHelp;
$('applyCrop').onclick = async () => {
  if (!side || saving || drag || pan) return;
  const both = $('bothCrops').checked;
  const other = side === 'ref' ? 'target' : 'ref';
  const box = JSON.stringify(rect) === JSON.stringify(original()) ? null : rect;
  if (
    both &&
    choice[other] &&
    JSON.stringify(choice[other]) !== JSON.stringify(box) &&
    !confirm(
      'Replace the saved ' + roleNames[other].toLowerCase() + ' crop too? Both cleanups will stay unchanged.',
    )
  )
    return;
  const role = has(choice.role, side) ? choice.role : sides.includes(choice.role) ? 'both' : side;
  const patch = both ? { role: 'both', ref: box, target: box } : { role, [side]: box };
  if (await save(patch)) {
    shortcutSide = 'target';
    leaveCrop(true);
    showSource('target');
    notify(both ? 'Crop saved for both roles.' : 'Crop saved. Showing Target.');
  }
};
async function acceptAndAdvance() {
  if (!choice || !ready) return;
  if (saving) {
    advanceAfterSave = true;
    return;
  }
  if (choice.role === 'unset' && !(await save({ role: 'both' }))) return;
  if (!$('curate').hidden && !editing()) advance(1, true);
}
document.onkeydown = (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || $('curate').hidden) return;
  if (
    e.defaultPrevented ||
    e.isComposing ||
    e.target.isContentEditable ||
    e.target.matches('select,textarea,input:not([type=checkbox]):not([type=range])')
  )
    return;
  if (e.code === 'Space' && !editing() && !e.shiftKey) {
    e.preventDefault();
    if (!e.repeat) acceptAndAdvance();
    return;
  }
  if (e.repeat || saving) return;
  const k = e.key.toLowerCase();
  if (sam) {
    if (k === 'escape') closeSam(true);
    return;
  }
  if (erasing) {
    if (k === 'escape') leaveErase(true);
    if (k === 's' && !e.repeat) $('samErase').click();
    return;
  }
  if (side) {
    if (k === 'escape') leaveCrop(true);
    return;
  }
  if (k === 'e' || k === 'w' || k === 's') {
    if (!ready || !choice) return;
    e.preventDefault();
    const role = e.shiftKey ? alternateSide() : shortcutSide;
    if (k === 's') openSam(role);
    else if (k === 'e') startErase(role);
    else startCrop(role);
    return;
  }
  if (k === 'arrowright' || k === 'arrowleft') {
    e.preventDefault();
    advance(k === 'arrowright' ? 1 : -1);
  } else if (k === 'r' || k === 't') toggle(k === 'r' ? 'ref' : 'target');
  else if (k === 'x') $('skip').click();
  else if (k === 'b') save({ role: 'both' });
  else if (k === 'n') advance(1, true);
};
function viewNames(p) {
  return JSON.parse(p.variant).map((v) => (v?.cutout ? 'Cutout' : 'Scene'));
}
function destUrl(p) {
  return (
    '/editor?' +
    new URLSearchParams({
      ref: p.ref,
      target: p.target,
      focus: p.focus || 'auto',
      views: viewNames(p).join('-').toLowerCase(),
      queue: 1,
    })
  );
}
const focusLabels = {
  auto: 'Compare all',
  subtle: 'Expression & hands',
  pose: 'Pose',
  outfit: 'Outfit',
  camera: 'Camera & framing',
  scene: 'Background',
  variety: 'Combined changes',
};
const batchOptions = () => ({ count: Number($('matchCount').value), folder: $('batchFolder').value });
const scanCount = () => groups.reduce((n, g) => n + (g.scan?.length || 0), 0);
function renderQueue() {
  const missing = scanCount();
  const scanning = job.action === 'scan';
  const scoped = groups.reduce((n, g) => n + g.total, 0);
  $('magicPrompt').disabled = $('matchCount').disabled = $('batchFolder').disabled = job.running;
  $('matchHint').textContent =
    batchOptions().count === 1
      ? 'Cycle through available references. Pinned references take priority.'
      : 'Look for small gestures, pose, outfit, camera and scene differences. A pinned reference overrides visual matching.';
  const entries = groups.flatMap((g) => g.entries);
  const todo = entries.filter((p) => p.state === 'new').length;
  const saved = entries.filter((p) => p.state === 'saved').length;
  const blocked = entries.length - todo - saved;
  const unset = groups.reduce((n, g) => n + g.unset, 0);
  const skipped = groups.reduce((n, g) => n + g.skipped, 0);
  $('summary').replaceChildren();
  for (const [label, n] of [
    missing ? ['Views to analyze', missing] : ['New drafts', todo],
    ['Already saved', saved],
    ['Need a reference', blocked],
    ['Unmarked or skipped', unset + skipped],
  ]) {
    const tile = el('div', label);
    tile.prepend(el('strong', n));
    $('summary').append(tile);
  }
  $('reviewed').textContent = scoped - unset + ' / ' + scoped + ' marked';
  const results = $('results');
  const signature = JSON.stringify(groups);
  if (results.dataset.signature !== signature) {
    results.dataset.signature = signature;
    const open = [...results.querySelectorAll('details[open]')].map((d) => d.id);
    const first = !results.children.length || !open.length;
    results.replaceChildren();
    for (const g of groups) {
      const d = el('details'),
        summary = el('summary');
      d.id = 'detail' + g.folder;
      d.open =
        open.includes(d.id) ||
        (first && g.targets > 0 && !groups.slice(0, groups.indexOf(g)).some((x) => x.targets));
      summary.append(
        el('strong', 'Character ' + g.folder.split('-')[1] + ' · ' + data.styles[g.folder]),
        el(
          'span',
          g.references +
            (g.references === 1 ? ' ref' : ' refs') +
            ' · ' +
            g.targets +
            (g.targets === 1 ? ' target' : ' targets'),
        ),
      );
      d.append(summary);
      if (g.fixed)
        d.append(el('p', 'Pinned reference · ' + base(g.fixed) + ' for all other targets', 'fixedNote'));
      const omitted = el('div', null, 'muted omitted');
      omitted.append(el('span', g.skipped + ' skipped · ' + g.unset + ' unmarked'));
      const adjust = el('a', 'Edit selections →');
      const dest = data.images[g.folder].find((n) => !marked(role(n))) || data.images[g.folder][0];
      if (dest) {
        adjust.href = '/ideogram?' + new URLSearchParams({ image: dest });
        omitted.append(adjust);
      }
      d.append(omitted);
      if (g.scan?.length)
        d.append(
          el(
            'p',
            g.scan.length +
              ' image views still need visual analysis. Matching crops and edits share one scan.',
          ),
        );
      if (!g.targets) d.append(el('p', 'Mark a target in this folder to create a pair.'));
      for (const p of g.entries) {
        const row = el('div', null, 'row');
        for (const k of ['ref', 'target']) {
          const im = el('img');
          if (p[k]) {
            im.loading = 'lazy';
            const mode = p.ref ? viewNames(p)[k === 'ref' ? 0 : 1] : null;
            im.src = imageUrl(p[k], k) + (mode ? '&cutout=' + (mode === 'Cutout') : '');
            im.alt = base(p[k]);
            im.title = roleNames[k] + ' · ' + (mode || '') + ' · ' + base(p[k]);
            const link = el('a');
            link.href = '/ideogram?' + new URLSearchParams({ image: p[k] });
            link.append(im);
            row.append(link);
          }
          if (k === 'ref' && p[k]) row.append(el('span', '→', 'muted'));
        }
        const text = el('span', p.ref ? base(p.ref) + ' → ' + base(p.target) : base(p.target), 'filename');
        const meta = el('div', null, 'pairMeta');
        if (p.ref) {
          const kind =
            p.ref === p.target
              ? viewNames(p)[0] === 'Scene'
                ? 'Remove background'
                : 'Restore background'
              : focusLabels[p.focus || 'auto'];
          meta.append(el('strong', viewNames(p).join(' → ')), el('span', kind, 'muted'));
        }
        meta.append(text);
        row.append(meta, el('span', null, 'grow'));
        if (!p.ref) row.append(el('span', 'Needs another reference', 'warning'));
        else if (p.state === 'saved') {
          const link = el('a', p.approved ? 'Approved ✓' : 'Review →', 'result');
          link.href = destUrl(p);
          row.append(link);
        } else {
          const link = el('a', 'Edit →', 'result');
          link.href = destUrl(p);
          row.append(link);
        }
        d.append(row);
      }
      if (g.entries.some((p) => !p.ref))
        d.append(
          el('p', 'Choose a different reference or enable a scene and a cutout for this image.', 'warning'),
        );
      results.append(d);
    }
  }
  const done = job.entries.filter(
    (p) => p.state === 'draft' || p.state === 'saved' || p.state === 'analyzed',
  ).length;
  const failed = job.entries.filter((p) => p.state === 'failed');
  const w = job.entries.find((p) => p.state === 'working');
  const info = $('runInfo');
  info.replaceChildren();
  if (job.running) {
    const track = el('div', null, 'track'),
      bar = el('div');
    bar.style.width = (100 * (done + failed.length)) / job.entries.length + '%';
    track.append(bar);
    info.append(
      el(
        'strong',
        job.stopping
          ? 'Pausing after this item…'
          : done + ' of ' + job.entries.length + (scanning ? ' analyzed' : ' saved'),
      ),
      track,
      el('span', w ? (job.stage || 'Working') + ' · ' + w.target : 'Preparing Muse…'),
    );
    const cache = job.analysis_cache;
    if (!scanning && cache && (cache.muse.hits || cache.sapiens?.hits)) {
      info.append(el('div', `Reused results · Muse ${cache.muse.hits} · Sapiens2 ${cache.sapiens?.hits || 0}`));
    }
  } else {
    if (job.entries.length && job.folder === batchOptions().folder)
      info.append(
        el(
          'p',
          scanning
            ? done + ' views analyzed in the last run.'
            : done + (done === 1 ? ' draft' : ' drafts') + ' saved in the last run.',
        ),
      );
    if (missing)
      info.append(
        el('p', 'Analyze the selected views once to preview matches. This step creates no drafts.'),
      );
    if (job.error) info.append(el('div', job.error, 'warning'));
    if (!todo && !missing)
      info.append(
        el(
          'div',
          saved
            ? 'All eligible pairs have prompts.'
            : 'Select at least one reference and a different target in the same folder.',
        ),
      );
    if (unset) info.append(el('div', unset + ' unmarked images will be left out.'));
  }
  if (failed.length) {
    const errors = el('details');
    errors.append(el('summary', failed.length + ' failed · retry by generating again'));
    for (const p of failed) errors.append(el('p', p.target + ' — ' + p.error));
    info.append(errors);
  }
  $('start').textContent = job.running
    ? scanning
      ? 'Pause after this view'
      : 'Pause after this pair'
    : missing
      ? 'Analyze ' + missing + ' views'
      : 'Generate ' + todo + (todo === 1 ? ' draft' : ' drafts');
  $('start').disabled = job.running ? job.stopping : !(todo || missing);
  $('pilot').hidden = job.running || !!missing || todo <= 5;
  $('pilot').disabled = false;
  $('guidance').disabled = job.running;
  $('reviewDrafts').hidden = !saved;
  const review =
    entries.find((p) => p.state === 'saved' && !p.approved) || entries.find((p) => p.state === 'saved');
  $('reviewDrafts').href = review ? destUrl(review) : '/editor?queue=1';
  idleLabel();
}
let refreshVersion = 0;
async function refresh() {
  const version = ++refreshVersion;
  clearTimeout(ticker);
  try {
    const was = job?.running;
    const status = await api('/batch/status');
    if (version !== refreshVersion) return;
    job = status;
    if (job.running) {
      $('batchFolder').value = job.folder;
      $('matchCount').value = String(job.count);
      $('magicPrompt').checked = job.magic_prompt !== false;
    }
    idleLabel();
    if (!$('batch').hidden) {
      if (!groups) {
        const updated = await api('/state');
        if (JSON.stringify(data.choices) !== JSON.stringify(updated.choices)) {
          location.reload();
          return;
        }
      }
      if (!groups || (was && !job.running) || (job.running && job.action !== 'scan')) {
        const result = await api('/batch/preview?' + new URLSearchParams(batchOptions()));
        if (version !== refreshVersion) return;
        groups = result;
      }
      renderQueue();
    }
    if (job.running) ticker = setTimeout(refresh, 2500);
  } catch (e) {
    notify(e.message);
    ticker = setTimeout(refresh, 5000);
  }
}
$('batchFolder').onchange = $('matchCount').onchange = () => {
  localStorage.setItem('pair-batch-options', JSON.stringify(batchOptions()));
  groups = null;
  $('start').disabled = $('pilot').disabled = true;
  refresh();
};
$('pilot').onclick = () => runBatch('pilot');
$('start').onclick = () => runBatch(groups && scanCount() ? 'scan' : 'drafts');
async function runBatch(action) {
  $('start').disabled = $('pilot').disabled = $('batchFolder').disabled = $('matchCount').disabled = true;
  $('magicPrompt').disabled = true;
  try {
    job = job.running
      ? await api('/batch/pause', {})
      : await api('/batch/start', {
          ...batchOptions(),
          magic_prompt: $('magicPrompt').checked,
          action,
          preview: groups,
          note: $('guidance').value.trim(),
        });
  } catch (e) {
    notify(e.message);
  }
  groups = null;
  await refresh();
}
function show() {
  const run = location.hash === '#batch';
  if (run && (saving || !leaveCrop())) {
    history.replaceState(null, '', '/ideogram');
    return;
  }
  $('start').disabled = true;
  $('curate').hidden = run;
  $('batch').hidden = !run;
  $('nav1').classList.toggle('active', !run);
  $('nav2').classList.toggle('active', run);
  document.title = 'Pair Studio · ' + (run ? 'Generate drafts' : 'Select images');
  if (!run) fit();
  groups = null;
  refresh();
}
window.onbeforeunload = (e) => {
  if (
    saving ||
    sam?.points.length ||
    sam?.box ||
    (erasing && strokes.length) ||
    (side && JSON.stringify(rect) !== JSON.stringify(choice[side] || original()))
  ) {
    e.preventDefault();
    e.returnValue = '';
  }
};
window.onhashchange = show;
window.onpageshow = (e) => {
  if (e.persisted) location.reload();
};
async function init() {
  data = await api('/state');
  all = Object.values(data.images).flat();
  for (const d of Object.keys(data.images))
    $('batchFolder').add(new Option('Char ' + d.split('-')[1] + ' · ' + data.styles[d], d));
  const opts = JSON.parse(localStorage.getItem('pair-batch-options') || '{}');
  if (opts.folder in data.images) $('batchFolder').value = opts.folder;
  if ([1, 4, 5, 6].includes(opts.count)) $('matchCount').value = String(opts.count);
  const scope = new URLSearchParams(location.search).get('folder');
  if (scope && Object.hasOwn(data.images, scope)) {
    $('batchFolder').value = scope;
    $('matchCount').value = '5';
    history.replaceState(null, '', '/ideogram' + location.hash);
  }
  const saved = localStorage.getItem('pair-select-current');
  const params = new URLSearchParams(location.search);
  const requested = params.get('image');
  const start = [
    requested,
    saved,
    data.pairs.find((p) => p.target.endsWith('/13855145.jpg'))?.target,
    all[0],
  ].find((p) => all.includes(p));
  if (requested) history.replaceState(null, '', '/ideogram' + location.hash);
  display(start);
  show();
  const maskSide = params.get('mask');
  if (start === requested && sides.includes(maskSide) && $('batch').hidden) {
    if (all.includes(params.get('ref')) && all.includes(params.get('target'))) {
      const back = new URLSearchParams({
        ref: params.get('ref'),
        target: params.get('target'),
        views: params.get('views') || '',
      });
      document.querySelector('a[href="/editor"]').href = '/editor?' + back;
    }
    await $('photo').decode();
    if (current === start && !editing() && !saving) {
      shortcutSide = maskSide;
      openSam(maskSide);
    }
  }
}
const cleanUrl = (n, token) => '/clean/' + token + '/' + uri(n);
let eraseScope,
  erasing = false,
  processing = false,
  preview = null,
  strokes = [],
  drawing = false;
const canvas = $('mask'),
  ctx = canvas.getContext('2d');
function toolState() {
  const locked = processing || !!preview;
  const both = $('bothCleanups').checked;
  const applyLabel = both ? 'Apply to both' : 'Apply to ' + roleNames[eraseScope].toLowerCase();
  $('eraseHint').textContent = both
    ? 'Selects both roles and saves this preview to each. Each keeps its own crop.'
    : 'Only the ' + roleNames[eraseScope].toLowerCase() + ' cleanup will change.';
  $('cleanTools').inert = processing;
  $('brush').disabled = locked;
  $('samErase').disabled = locked;
  $('undo').disabled = $('wipe').disabled = locked || !strokes.length;
  $('repair').disabled = !strokes.length || processing;
  $('repair').textContent = processing ? 'Running LaMa…' : preview ? applyLabel : 'Preview removal';
  $('tapAction').textContent = $('repair').textContent;
  $('eraseBase').disabled = locked || !!strokes.length;
  $('eraseInfo').textContent = preview
    ? 'Check the repaired area before applying.'
    : 'Paint just beyond the edges of the object.';
  $('backToMask').hidden = !preview;
  $('restore').hidden = !usesClean(eraseScope);
  updateBrushSize();
  canvas.hidden = !erasing || locked;
  $('brushRing').hidden = true;
}
function brushDiameter() {
  return Math.max(1, (+$('brush').value * width()) / $('frame').getBoundingClientRect().width);
}
function updateBrushSize() {
  if (width() && $('frame').getBoundingClientRect().width)
    $('brushSize').textContent = Math.round(brushDiameter()) + ' image px';
}
function stroke(points, diameter) {
  ctx.lineWidth = diameter;
  ctx.lineJoin = ctx.lineCap = 'round';
  ctx.strokeStyle = ctx.fillStyle = '#ff567d';
  const [x, y] = points[0];
  ctx.beginPath();
  ctx.arc(x, y, diameter / 2, 0, 2 * Math.PI);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x, y);
  for (const [px, py] of points.slice(1)) ctx.lineTo(px, py);
  ctx.stroke();
}
function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const s of strokes) {
    if (s.selection) ctx.drawImage(s.selection, 0, 0);
    else stroke(s.points, s.diameter);
  }
  toolState();
}
$('brush').oninput = toolState;
$('bothCleanups').onchange = toolState;
function showEraseBase() {
  showSource($('eraseBase').value === 'original' ? 'original' : eraseScope);
}
$('eraseBase').onchange = showEraseBase;
function startErase(k) {
  if (saving || !ready || erasing || !leaveCrop()) return;
  eraseScope = k;
  erasing = true;
  $('eraseTitle').textContent = 'Erase · ' + roleNames[k];
  $('bothCleanups').checked = true;
  $('restore').textContent = 'Restore original for ' + roleNames[k].toLowerCase();
  $('baseChoice').hidden = !usesClean(k);
  $('eraseBase').value = usesClean(k) ? 'current' : 'original';
  preview = null;
  strokes = [];
  $('layout').classList.add('erasing');
  $('cleanTools').hidden = false;
  canvas.width = width();
  canvas.height = height();
  showEraseBase();
  resetView();
  toolState();
  $('roles').scrollTop = 0;
}
canvas.onpointerdown = (e) => {
  if (!e.isPrimary || e.button !== 0 || pan) return;
  drawing = true;
  canvas.setPointerCapture(e.pointerId);
  const s = {
    points: [point(e)],
    diameter: brushDiameter(),
  };
  strokes.push(s);
  stroke(s.points, s.diameter);
  toolState();
};
canvas.onpointermove = (e) => {
  if (!e.isPrimary) return;
  const [x, y] = point(e);
  const size = (brushDiameter() * canvas.getBoundingClientRect().width) / width();
  $('brushRing').hidden = false;
  Object.assign($('brushRing').style, {
    left: (x / width()) * 100 + '%',
    top: (y / height()) * 100 + '%',
    width: size + 'px',
    height: size + 'px',
  });
  if (!drawing) return;
  const s = strokes.at(-1);
  stroke([s.points.at(-1), [x, y]], s.diameter);
  s.points.push([x, y]);
};
canvas.onlostpointercapture = () => (drawing = false);
canvas.onpointerleave = () => ($('brushRing').hidden = true);
$('wipe').onclick = () => {
  strokes = [];
  redraw();
};
$('undo').onclick = () => {
  strokes.pop();
  redraw();
};
function leaveErase(force) {
  if (processing || saving) return false;
  if (!force && strokes.length && !confirm('Discard the cleanup preview and mask?')) return false;
  erasing = false;
  drawing = false;
  strokes = [];
  preview = null;
  $('cleanTools').hidden = canvas.hidden = $('brushRing').hidden = true;
  $('layout').classList.remove('erasing');
  showSource(eraseScope);
  $('tray').querySelector('.active img').src = imageUrl(current);
  canvas.width = canvas.height = 0;
  resetView();
  return true;
}
$('stopErase').onclick = () => leaveErase(true);
$('restore').onclick = async () => {
  const role = roleNames[eraseScope].toLowerCase();
  if (
    confirm(
      'Restore the original for the ' + role + ' only? Both crops and the other role stay unchanged.',
    ) &&
    (await save({ ['clean_' + eraseScope]: null }))
  ) {
    leaveErase(true);
    notify('Restored the original for the ' + role + '.');
  }
};
$('backToMask').onclick = () => {
  preview = null;
  showEraseBase();
  toolState();
};
$('repair').onclick = async () => {
  if (!erasing || processing || saving || drawing || pan || !strokes.length) return;
  if (preview) {
    const both = $('bothCleanups').checked;
    const other = eraseScope === 'ref' ? 'target' : 'ref';
    const base = $('eraseBase').value === 'original' ? null : choice['clean_' + eraseScope];
    if (
      both &&
      usesClean(other) &&
      choice['clean_' + other] !== base &&
      !confirm(
        'Replace the saved ' +
          roleNames[other].toLowerCase() +
          ' cleanup with this preview? Both crops will stay unchanged.',
      )
    )
      return;
    const patch = both
      ? { role: 'both', clean_ref: preview, clean_target: preview }
      : { ['clean_' + eraseScope]: preview };
    if (await save(patch)) {
      leaveErase(true);
      notify(
        both
          ? 'Cleanup saved for both roles.'
          : 'Cleanup saved for the ' + roleNames[eraseScope].toLowerCase() + ' only.',
      );
    }
    return;
  }
  processing = true;
  toolState();
  try {
    const res = await api('/erase', {
      name: current,
      updated: choice.updated,
      side: eraseScope,
      from_original: $('eraseBase').value === 'original',
      png: canvas.toDataURL().split(',')[1],
    });
    const url = cleanUrl(current, res.clean);
    const im = new Image();
    im.src = url;
    await im.decode();
    preview = res.clean;
    $('photo').src = url;
  } catch (e) {
    notify(e.message);
  } finally {
    processing = false;
    toolState();
  }
};
window.addEventListener('DOMContentLoaded', () => init().catch((e) => notify(e.message)));
