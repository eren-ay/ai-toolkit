'use strict';
// Both tools prompt SAM on the full, oriented source grid.
function drawSubjectControls(card, k, selected) {
  const subject = choice.subjects?.[k];
  if (subject) {
    const versions = el('div', null, 'versionOptions');
    versions.setAttribute('role', 'group');
    versions.setAttribute('aria-label', roleNames[k] + ' versions');
    for (const mode of ['Scene', 'Cutout', 'Both']) {
      const active = mode === (subject.both ? 'Both' : subject.enabled ? 'Cutout' : 'Scene');
      const b = button(mode, async () => {
        if (saving || editing() || active) return;
        const source = current;
        const subjects = {
          ...choice.subjects,
          [k]: { ...subject, enabled: mode !== 'Scene', both: mode === 'Both' },
        };
        if ((await save({ subjects })) && source === current) {
          shortcutSide = k;
          showSource(k);
          $('tray').querySelector('.active img').src = imageUrl(current);
          drawRoles();
        }
      });
      b.setAttribute('aria-pressed', active);
      b.title =
        mode === 'Both'
          ? 'Draft the scene and cutout separately'
          : mode === 'Scene'
            ? 'Use the background and keep the mask saved'
            : 'Use only the isolated character';
      versions.append(b);
    }
    card.append(versions);
    const remove = button(
      'Remove mask',
      async () => {
        if (saving || editing()) return;
        const name = roleNames[k];
        if (
          !confirm(
            'Remove the ' +
              name +
              ' mask? The source image, crops, cleanup and other role will stay unchanged.',
          )
        )
          return;
        const subjects = { ...choice.subjects };
        delete subjects[k];
        const source = current;
        if ((await save({ subjects })) && source === current) {
          shortcutSide = k;
          showSource(k);
          $('tray').querySelector('.active img').src = imageUrl(current);
          drawRoles();
          notify(name + ' mask removed.');
        }
      },
      'subjectToggle removeMask',
    );
    remove.setAttribute('aria-label', 'Remove mask for ' + roleNames[k]);
    card.append(remove);
  }
  if (k === 'ref' && selected) {
    const fixed = data.fixed[folder()];
    const pin = button(
      fixed === current ? 'Unpin reference' : 'Pin for all targets',
      async () => {
        if (saving || editing()) return;
        if (
          fixed &&
          fixed !== current &&
          !confirm('Replace ' + base(fixed) + ' as the pinned reference for this character?')
        )
          return;
        saving = true;
        idleLabel();
        try {
          data.fixed = await api('/fixed', { name: current, enabled: fixed !== current });
          drawRoles();
          notify(
            fixed === current
              ? 'References will rotate again.'
              : 'Pinned for all other targets in this folder.',
          );
        } catch (e) {
          notify(e.message);
        } finally {
          saving = false;
          idleLabel();
        }
      },
      'subjectToggle',
    );
    pin.title = 'Use this reference for every other target in this character folder when generating drafts.';
    card.append(pin);
  }
}
const overlay = $('samOverlay');
const samContext = overlay.getContext('2d', { willReadFrequently: true });
const destinations = () => sides.filter((k) => $(k === 'ref' ? 'samRef' : 'samTarget').checked);
$('samOpen').onclick = () => openSam(shortcutSide);
$('samErase').onclick = () => openSam(eraseScope);
function openSam(k) {
  if (sam || side || processing || preview || saving || !ready || drawing || pan) return;
  const prior = choice.subjects?.[k] || choice.subjects?.[k === 'ref' ? 'target' : 'ref'];
  sam = {
    side: k,
    previous: displayedVersion,
    points: [],
    box: null,
    gesture: null,
    history: [],
    include: true,
    tokens: [],
    scores: [],
    threshold: 50,
    index: 0,
    busy: false,
    cutout: false,
  };
  $('layout').classList.add('selecting');
  $('samLayer').hidden = $('samTools').hidden = false;
  $('cleanTools').hidden = true;
  $('brushRing').hidden = true;
  $('samTitle').textContent = erasing ? 'Select area to erase' : 'Select character';
  $('samIntro').textContent = erasing
    ? 'Drag a rectangle around the object to erase. Click to include, right-click to exclude.'
    : 'Drag a rectangle around the character. Click to include, right-click to exclude.';
  $('samDest').hidden = erasing;
  $('samGrow').hidden = !erasing;
  if (!erasing) {
    $('samRef').checked = true;
    $('samTarget').checked = true;
    $('samBoth').checked = true;
  }
  $('samApply').textContent = $('tapAction').textContent = erasing ? 'Add to erase mask' : 'Apply cutout';
  overlay.width = width();
  overlay.height = height();
  $('roles').scrollTop = 0;
  if (!erasing) {
    showSource(k);
    resetView();
  }
  includePoint(true);
  samState();
  if (!erasing && prior) {
    sam.tokens = [prior.token];
    sam.threshold = prior.threshold ?? 50;
    loadCandidate(0);
  }
}
function closeSam(force = false) {
  if (saving || (!force && (sam.points.length || sam.box) && !confirm('Discard this selection?')))
    return false;
  cancelSamGesture();
  const previous = sam.previous;
  sam = null;
  $('layout').classList.remove('selecting');
  $('samTools').hidden = $('samLayer').hidden = true;
  overlay.width = overlay.height = 0;
  $('samPoints').replaceChildren();
  if (erasing) {
    $('cleanTools').hidden = false;
    toolState();
  } else {
    showSource(previous);
    resetView();
  }
  return true;
}
$('samCancel').onclick = () => closeSam(true);
function includePoint(positive) {
  sam.include = positive;
  for (const id of ['samAdd', 'samExclude']) {
    const active = (id === 'samAdd') === positive;
    $(id).classList.toggle('on', active);
    $(id).setAttribute('aria-pressed', active);
  }
}
$('samAdd').onclick = () => includePoint(true);
$('samExclude').onclick = () => includePoint(false);
function samState(message) {
  $('samStatus').textContent =
    message ||
    (sam.busy
      ? 'Selecting… The first selection loads SAM 3.1 with studio-378.'
      : sam.legacy && sam.bitmap
        ? 'Older mask. Click or draw a box to enable scores and tuning.'
        : sam.empty && sam.bitmap
          ? 'No pixels selected. Lower the probability.'
          : sam.bitmap
            ? sam.points.length || sam.box
              ? 'Check the edges. Try another outline or click to refine.'
              : 'Saved selection. Drag or click to start a new one.'
            : 'Draw a box or click inside the area to start.');
  $('samUndo').textContent = sam.points.length ? 'Undo point' : sam.box ? 'Undo box' : 'Undo';
  $('samUndo').disabled = sam.busy || !sam.history.length;
  $('samClear').disabled = sam.busy || !(sam.box || sam.points.length || sam.bitmap);
  $('samView').disabled = !sam.bitmap || sam.busy;
  $('samView').textContent = sam.cutout ? 'Show selection' : 'Preview cutout';
  $('samApply').disabled = sam.busy || !sam.bitmap || !!sam.empty || (!erasing && !destinations().length);
  $('samTuning').hidden = !sam.tokens.length || !!sam.legacy || !sam.scores.length;
  $('samThreshold').disabled = sam.busy || saving;
  $('samThreshold').value = sam.threshold;
  $('samThreshold').setAttribute('aria-valuetext', sam.threshold + ' percent');
  $('samValue').textContent = sam.threshold + '%';
  $('samDefault').disabled = sam.busy || saving || sam.threshold === 50;
  $('samOptions').replaceChildren(
    ...sam.tokens.map((token, i) => {
      const b = button(sam.points.length || sam.box ? 'Mask ' + (i + 1) : 'Saved mask', () =>
        loadCandidate(i),
      );
      const score = sam.scores[i];
      if (Number.isFinite(score)) {
        b.append(el('strong', score.toFixed(3)));
        b.title = 'SAM quality score at the original threshold. Compare within this selection.';
      }
      b.disabled = sam.busy || saving;
      b.setAttribute('aria-pressed', sam.index === i);
      return b;
    }),
  );
  $('samPoints').hidden = sam.cutout;
  drawSamBox(sam.cutout ? null : sam.box);
  $('samPoints').replaceChildren(
    ...sam.points.map(([x, y, label]) => {
      const p = el('span', label ? '+' : '−', label ? 'positive' : 'negative');
      p.style.left = (100 * x) / overlay.width + '%';
      p.style.top = (100 * y) / overlay.height + '%';
      return p;
    }),
  );
}
$('samRef').onchange = $('samTarget').onchange = () => samState();
function paintSubject() {
  samContext.clearRect(0, 0, overlay.width, overlay.height);
  if (!sam.bitmap) return;
  samContext.drawImage(erasing ? eraseBitmap() : sam.bitmap, 0, 0);
  samContext.globalCompositeOperation = sam.cutout ? 'source-out' : 'source-in';
  samContext.fillStyle = sam.cutout ? '#c0c0c0' : erasing ? 'rgba(255,86,125,0.6)' : 'rgba(25,223,177,0.44)';
  samContext.fillRect(0, 0, overlay.width, overlay.height);
  samContext.globalCompositeOperation = 'source-over';
}
$('samView').onclick = () => {
  sam.cutout = !sam.cutout;
  paintSubject();
  samState();
};
function thresholdMask() {
  if (!sam?.pixels) return;
  const { pixels, rgba, bitmap, threshold } = sam;
  let count = 0;
  for (let i = 0; i < pixels.length; ++i) {
    const inside = pixels[i] >= threshold;
    if (inside) count++;
    rgba.data[4 * i + 3] = inside ? 255 : 0;
  }
  bitmap.getContext('2d').putImageData(rgba, 0, 0);
  sam.empty = count === 0;
  sam.padded = null;
  $('samCoverage').textContent =
    ((100 * count) / pixels.length).toFixed(1) + (erasing ? '% before padding' : '% of image');
  paintSubject();
  samState();
}
function adjustThreshold(value) {
  if (!sam?.pixels || sam.busy || saving || sam.legacy) return;
  sam.threshold = value;
  thresholdMask();
}
$('samThreshold').oninput = (e) => adjustThreshold(e.target.valueAsNumber);
$('samDefault').onclick = () => adjustThreshold(50);
$('samPadding').onchange = () => {
  $('samPadding').blur();
  if (sam) {
    sam.padded = null;
    paintSubject();
  }
};
// Show the same extended edges that Add to erase mask will use.
function eraseBitmap() {
  const radius = Number($('samPadding').value);
  if (!radius) return sam.bitmap;
  if (sam.padded) return sam.padded;
  const selection = el('canvas');
  selection.width = overlay.width;
  selection.height = overlay.height;
  const g = selection.getContext('2d');
  for (let y = -radius; y <= radius; y++) {
    const dx = Math.round(Math.sqrt(radius * radius - y * y));
    g.drawImage(sam.bitmap, -dx, y);
    if (dx) g.drawImage(sam.bitmap, dx, y);
  }
  g.drawImage(sam.bitmap, 0, 0);
  sam.padded = selection;
  return selection;
}
async function loadCandidate(index) {
  const state = sam;
  sam.index = index;
  sam.busy = true;
  samState();
  try {
    const response = await fetch('/subject-map/' + sam.tokens[index] + '/' + uri(current));
    if (!response.ok) throw Error();
    const pixels = new Uint8Array(await response.arrayBuffer());
    if (sam !== state) return;
    if (
      response.headers.get('X-Mask-Size') !== overlay.width + 'x' + overlay.height ||
      pixels.length !== overlay.width * overlay.height
    )
      throw Error();
    const score = response.headers.get('X-SAM-IoU');
    sam.legacy = score === null;
    if (!sam.legacy) sam.scores[index] = Number(score);
    const bitmap = el('canvas');
    bitmap.width = overlay.width;
    bitmap.height = overlay.height;
    sam.bitmap = bitmap;
    sam.pixels = pixels;
    sam.rgba = bitmap.getContext('2d').createImageData(bitmap.width, bitmap.height);
    sam.busy = false;
    thresholdMask();
  } catch {
    if (sam !== state) return;
    sam.bitmap = sam.pixels = sam.rgba = sam.padded = null;
    sam.busy = false;
    paintSubject();
    samState('Preview unavailable. Clear the selection and try again.');
  }
}
async function selectPrompt(points, box) {
  const state = sam;
  sam.points = points;
  sam.box = box;
  sam.bitmap = sam.pixels = sam.rgba = sam.padded = null;
  sam.legacy = sam.empty = false;
  sam.index = 0;
  sam.scores = [];
  sam.tokens = [];
  sam.cutout = false;
  sam.busy = points.length > 0 || !!box;
  paintSubject();
  samState();
  if (!sam.busy) {
    includePoint(true);
    return;
  }
  try {
    const result = await api('/subject', {
      name: current,
      updated: choice.updated,
      side: sam.side,
      from_original: erasing && $('eraseBase').value === 'original',
      points,
      box,
    });
    if (sam !== state) return;
    sam.tokens = result.masks;
    sam.scores = result.scores;
    await loadCandidate(0);
  } catch (e) {
    if (sam !== state) return;
    sam.busy = false;
    samState(e.message);
  }
}
const samLayer = $('samLayer');
function drawSamBox(box, active = false) {
  const node = $('samBox');
  node.hidden = !box;
  if (!box) return;
  const [l, t, r, b] = box;
  node.classList.toggle('drawing', active);
  Object.assign(node.style, {
    left: (100 * l) / overlay.width + '%',
    top: (100 * t) / overlay.height + '%',
    width: (100 * (r - l)) / overlay.width + '%',
    height: (100 * (b - t)) / overlay.height + '%',
  });
}
function dragBox(e) {
  const {
    start: [a, b],
    clientX,
    clientY,
    canBox,
  } = sam.gesture;
  if (!canBox || Math.hypot(e.clientX - clientX, e.clientY - clientY) < 5) return null;
  const [x, y] = point(e);
  return [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)];
}
function cancelSamGesture() {
  if (!sam?.gesture) return;
  const { id } = sam.gesture;
  sam.gesture = null;
  drawing = false;
  if (samLayer.hasPointerCapture(id)) samLayer.releasePointerCapture(id);
  drawSamBox(sam.cutout ? null : sam.box);
}
samLayer.oncontextmenu = (e) => e.preventDefault();
samLayer.onpointerdown = (e) => {
  if (!sam || !e.isPrimary || ![0, 2].includes(e.button) || sam.busy || saving || drawing || pan || !ready)
    return;
  e.preventDefault();
  const canBox = e.button === 0 && !e.shiftKey;
  sam.gesture = {
    id: e.pointerId,
    start: point(e),
    clientX: e.clientX,
    clientY: e.clientY,
    canBox,
    label: Number(sam.include && canBox),
  };
  drawing = true;
  samLayer.setPointerCapture(e.pointerId);
};
samLayer.onpointermove = (e) => {
  if (sam?.gesture?.id !== e.pointerId) return;
  const box = dragBox(e);
  drawSamBox(box || (sam.cutout ? null : sam.box), !!box);
};
samLayer.onpointercancel = samLayer.onlostpointercapture = (e) => {
  if (sam?.gesture?.id === e.pointerId) cancelSamGesture();
};
window.addEventListener('blur', cancelSamGesture);
samLayer.onpointerup = (e) => {
  if (sam?.gesture?.id !== e.pointerId) return;
  const {
    start: [x, y],
    label,
  } = sam.gesture;
  const box = dragBox(e);
  cancelSamGesture();
  if (box) {
    if (box[0] === box[2] || box[1] === box[3]) return notify('Drag diagonally to draw a rectangle.');
    sam.history.push({ points: sam.points, box: sam.box });
    includePoint(true);
    return selectPrompt([], box);
  }
  if (!label && !sam.box && !sam.points.length) return notify('Draw a box or start with an Include point.');
  if (sam.points.length >= 64) return notify('Undo or clear some points first.');
  sam.history.push({ points: sam.points, box: sam.box });
  selectPrompt([...sam.points, [Math.min(x, width() - 1), Math.min(y, height() - 1), label]], sam.box);
};
$('samUndo').onclick = () => {
  const previous = sam.history.pop();
  if (previous) selectPrompt(previous.points, previous.box);
};
$('samClear').onclick = () => {
  sam.history = [];
  selectPrompt([], null);
};
$('samApply').onclick = async () => {
  if (!sam || sam.busy || saving || !sam.bitmap || sam.empty || pan) return;
  if (erasing) {
    const selection = el('canvas');
    selection.width = overlay.width;
    selection.height = overlay.height;
    const g = selection.getContext('2d');
    g.drawImage(eraseBitmap(), 0, 0);
    g.globalCompositeOperation = 'source-in';
    g.fillStyle = '#ff567d';
    g.fillRect(0, 0, selection.width, selection.height);
    strokes.push({ selection });
    closeSam(true);
    redraw();
    notify('Mask added. Press S for another area.');
    return;
  }
  const keys = destinations();
  if (!keys.length) return;
  const token = sam.tokens[sam.index];
  const subjects = { ...choice.subjects };
  if (
    keys.some(
      (k) => subjects[k] && (subjects[k].token !== token || (subjects[k].threshold ?? 50) !== sam.threshold),
    ) &&
    !confirm('Replace the saved character selection for the checked roles?')
  )
    return;
  for (const k of keys)
    subjects[k] = { token, enabled: true, both: $('samBoth').checked, threshold: sam.threshold };
  const role =
    keys.length === 2 || sides.some((k) => !keys.includes(k) && has(choice.role, k)) ? 'both' : keys[0];
  if (await save({ subjects, role })) {
    closeSam(true);
    shortcutSide = keys[0];
    showSource(shortcutSide);
    drawRoles();
    $('tray').querySelector('.active img').src = imageUrl(current);
    notify('Mask saved. Choose Scene, Cutout or Both on each role.');
  }
};
