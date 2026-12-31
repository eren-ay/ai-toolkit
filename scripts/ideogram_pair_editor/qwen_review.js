'use strict';
const $ = (id) => document.getElementById(id);
const base = '/qwen/review';
let items = [],
  current,
  review,
  navigating = false,
  polling = false;
let changed = 0,
  saved = 0,
  pending,
  timer;
const slotNames = ['A', 'B', 'C'];

async function api(path, body) {
  const options = body
    ? {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Pair-Editor': '1' },
        body: JSON.stringify(body),
      }
    : {};
  const res = await fetch(base + '/' + path, options);
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    throw Error(typeof detail === 'string' ? detail : 'Request failed (' + res.status + ').');
  }
  return res.json();
}
function fail(error) {
  $('error').textContent = error.message || String(error);
}
function element(tag, text, cls) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function button(text, label, action, cls) {
  const b = element('button', text, cls);
  b.setAttribute('aria-label', label);
  b.onclick = action;
  return b;
}
function src(name) {
  return '/image/char-5/' + encodeURIComponent(name);
}
function picture(path, alt) {
  const img = element('img');
  img.alt = alt;
  img.src = path;
  img.draggable = false;
  img.onerror = () => fail(Error('Could not load ' + alt + '. Reload to retry.'));
  return img;
}

// All four views share one center and scale in normalized image coordinates.
let x = 0.5,
  y = 0.5,
  z = 1,
  drag;
function zoom(level, cx = x, cy = y) {
  z = Math.max(1, Math.min(6, level));
  const bound = (v) => Math.min(1 - 0.5 / z, Math.max(0.5 / z, v));
  x = bound(cx);
  y = bound(cy);
  $('scale').value = z;
  $('fit').textContent = z === 1 ? 'Fit' : z.toFixed(1) + '× · Fit';
  for (const viewport of document.querySelectorAll('.window')) {
    viewport.classList.toggle('move', z > 1);
    viewport.firstChild.style.transform =
      'translate(' + (0.5 - x) * z * 100 + '%,' + (0.5 - y) * z * 100 + '%) scale(' + z + ')';
  }
}
function viewport(path, label) {
  const view = element('div', '', 'window');
  view.append(picture(path, label));
  const around = (e, next) => {
    const rect = view.getBoundingClientRect();
    const delta = 1 / z - 1 / next;
    zoom(
      next,
      x + ((e.clientX - rect.left) / rect.width - 0.5) * delta,
      y + ((e.clientY - rect.top) / rect.height - 0.5) * delta,
    );
  };
  view.onwheel = (e) => {
    if (e.ctrlKey) return;
    e.preventDefault();
    around(e, Math.max(1, Math.min(6, z * (e.deltaY < 0 ? 1.2 : 1 / 1.2))));
  };
  view.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    view.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x, y, px: e.clientX, py: e.clientY, moved: false };
  };
  view.onpointermove = (e) => {
    if (drag?.id !== e.pointerId) return;
    const dx = e.clientX - drag.px,
      dy = e.clientY - drag.py;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved) zoom(z, drag.x - dx / z / view.clientWidth, drag.y - dy / z / view.clientHeight);
  };
  view.onpointerup = (e) => {
    if (drag?.id !== e.pointerId) return;
    if (!drag.moved) around(e, z === 1 ? 2.5 : 1);
    drag = null;
  };
  view.onpointercancel = () => (drag = null);
  return view;
}
$('fit').onclick = () => zoom(1);
$('scale').oninput = () => zoom(+$('scale').value);

function controls(i) {
  const panel = element('div', '', 'rate'),
    stars = element('div', '', 'stars'),
    choices = element('div', '', 'choices');
  const vote = review.votes[i],
    name = slotNames[i];
  for (let n = 1; n <= 5; n++)
    stars.append(
      button('★', name + ' · ' + n + ' stars', () => {
        vote.stars = vote.stars === n ? 0 : n;
        edit();
      }),
    );
  for (const value of ['accept', 'reject']) {
    const label = value[0].toUpperCase() + value.slice(1);
    choices.append(
      button(
        label,
        label + ' ' + name,
        () => {
          vote.decision = vote.decision === value ? '' : value;
          edit();
        },
        value,
      ),
    );
  }
  const note = element('textarea');
  note.value = vote.note;
  note.maxLength = 1500;
  note.placeholder = 'Optional notes';
  note.setAttribute('aria-label', 'Notes for ' + name);
  note.oninput = () => {
    vote.note = note.value;
    edit(400);
  };
  panel.append(stars, choices, note);
  return panel;
}
function draw() {
  $('texts').hidden = true;
  $('texts').replaceChildren();
  $('candidates').replaceChildren();
  $('meta').textContent = ' · 8 steps · Seed ' + current.seed + ' · ' + current.size.join(' × ');
  for (let i = -1; i < 3; i++) {
    const truth = i < 0;
    const label = truth ? 'Ground truth' : 'Candidate ' + slotNames[i];
    const card = element('article', '', truth ? 'card truth' : 'card');
    const cap = element('div', label, 'cap');
    if (truth) cap.append(element('small', current.target));
    const path = truth ? src(current.target) : base + '/' + current.key + '/image/' + i;
    card.append(cap, viewport(path, label));
    if (truth) {
      const support = element('div', '', 'support');
      const refs = element('div', '', 'refs');
      current.refs.forEach((name, n) => {
        const path =
          n === 0 && current.portrait ? '/qwen/' + current.key + '/asset/portrait' : src(name);
        const b = button('', 'View reference ' + (n + 1), () => {
          $('referencePreview').querySelector('img').src = path;
          $('referencePreview').showModal();
        });
        b.append(picture(path, name));
        refs.append(b);
      });
      support.append(
        element('small', 'References · ' + current.refs.length),
        refs,
        element('small', 'Click to zoom. Drag to pan all four images.'),
      );
      card.append(support);
    } else card.append(controls(i));
    $('candidates').append(card);
  }
  zoom(1);
  refresh();
}
$('close').onclick = () => $('referencePreview').close();
function refresh() {
  document.querySelectorAll('.rate').forEach((panel, i) => {
    const vote = review.votes[i];
    panel.querySelectorAll('.stars button').forEach((b, j) => {
      b.classList.toggle('on', j < vote.stars);
      b.setAttribute('aria-pressed', vote.stars === j + 1);
    });
    panel
      .querySelectorAll('.choices button')
      .forEach((b) => b.setAttribute('aria-pressed', vote.decision === b.className));
  });
  const decided = review.votes.every((v) => v.decision);
  $('finish').disabled = !decided || review.finished;
  $('advance').disabled =
    !decided || !items.some((a) => a.ready && !a.finished && a.key !== current.key);
  $('prompts').disabled = !review.finished || changed !== saved;
  $('prompts').textContent = $('texts').hidden ? 'Reveal prompts' : 'Hide prompts';
  $('saved').textContent =
    changed !== saved
      ? 'Saving…'
      : review.finished
        ? 'Review saved'
        : review.version
          ? 'Draft saved'
          : 'Unrated';
}
function edit(delay = 0) {
  clearTimeout(timer);
  review.finished = false;
  $('texts').hidden = true;
  changed++;
  refresh();
  timer = setTimeout(() => flush().catch(fail), delay);
}
// Serialize rapid edits so a delayed response cannot overwrite a newer choice.
async function flush() {
  clearTimeout(timer);
  while (pending) await pending;
  if (saved === changed) return;
  const revision = changed;
  pending = api(current.key, review)
    .then((result) => {
      review.version = result.version;
      current.finished = result.finished;
      const item = items.find((a) => a.key === current.key);
      if (item) item.finished = result.finished;
      saved = revision;
      $('error').textContent = '';
      options();
      refresh();
    })
    .catch((err) => {
      $('saved').textContent = 'Unsaved';
      throw err;
    })
    .finally(() => {
      pending = null;
    });
  await pending;
  if (saved !== changed) await flush();
}
window.addEventListener('beforeunload', (e) => {
  if (changed !== saved) {
    e.preventDefault();
    e.returnValue = '';
  }
});
function following(unrated = false, dir = 1) {
  const index = items.findIndex((a) => a.key === current?.key);
  for (let n = 1; n < items.length; n++) {
    const item = items[(index + n * dir + items.length) % items.length];
    if (item.ready && (!unrated || !item.finished)) return item;
  }
}
function options() {
  const rated = items.filter((a) => a.finished).length;
  const available = items.filter((a) => a.ready).length;
  $('count').textContent = rated + ' / ' + items.length + ' rated';
  const opts = items.map((a, i) => {
    const opt = new Option(
      i +
        1 +
        ' · ' +
        a.target.split('.')[0] +
        ' · ' +
        a.refs.length +
        ' refs' +
        (a.finished ? ' ✓' : a.ready ? '' : ' · Pending'),
      a.key,
    );
    opt.disabled = !a.ready;
    return opt;
  });
  // Keep an open native picker stable while the generation status updates.
  if (
    document.activeElement !== $('sets') ||
    $('sets').length !== opts.length ||
    opts.some((o, i) => o.disabled !== $('sets').options[i].disabled)
  )
    $('sets').replaceChildren(...opts);
  if (current) $('sets').value = current.key;
  $('empty').hidden = available > 0;
  $('sets').disabled = !available;
  $('next').disabled = $('prev').disabled = available <= 1;
  $('todo').disabled = !following(true);
}
async function navigate(item) {
  if (!item || navigating) return;
  navigating = true;
  $('workspace').inert = true;
  try {
    await flush();
    const data = await api(item.key);
    current = item;
    review = data;
    changed = saved = 0;
    $('workspace').hidden = false;
    $('error').textContent = '';
    history.replaceState(null, '', '#' + item.key);
    draw();
    window.scrollTo(0, 0);
  } catch (e) {
    fail(e);
  } finally {
    navigating = false;
    $('workspace').inert = false;
    options();
  }
}
async function finish(next) {
  if (navigating) return;
  navigating = true;
  review.finished = true;
  changed++;
  refresh();
  $('workspace').inert = true;
  try {
    await flush();
    navigating = false;
    if (next) await navigate(following(true));
  } catch (e) {
    review.finished = false;
    refresh();
    $('saved').textContent = 'Unsaved';
    fail(e);
  } finally {
    navigating = false;
    $('workspace').inert = false;
  }
}
$('finish').onclick = () => finish(false);
$('advance').onclick = () => finish(true);
$('reject').onclick = () => {
  for (const v of review.votes) v.decision = 'reject';
  edit();
};
$('prev').onclick = () => navigate(following(false, -1));
$('next').onclick = () => navigate(following());
$('todo').onclick = () => navigate(following(true));
$('sets').onchange = () => navigate(items.find((a) => a.key === $('sets').value));
$('prompts').onclick = async () => {
  const texts = $('texts');
  if (!texts.hidden) {
    texts.hidden = true;
    refresh();
    return;
  }
  const key = current.key;
  try {
    const result = await api(key + '/prompts');
    if (current.key !== key || !review.finished) return;
    texts.replaceChildren(
      ...result.map((a, i) => {
        const article = element('article');
        article.append(element('h3', slotNames[i] + ' · ' + a.strategy), element('p', a.caption));
        return article;
      }),
    );
    texts.hidden = false;
    refresh();
    texts.scrollIntoView({ block: 'nearest' });
  } catch (e) {
    fail(e);
  }
};
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const data = await api('list');
    items = data.items;
    if (current) current = items.find((a) => a.key === current.key) || current;
    const { status = '', seconds } = data.progress;
    const done = items.filter((a) => a.ready).length;
    const active = data.busy;
    $('run').hidden = active || (items.length > 0 && done === items.length && !data.more);
    $('progress').classList.toggle('busy', active);
    $('progress').textContent =
      done === items.length && done
        ? done + ' sets ready'
        : (status || 'Ready to start') +
          (active && seconds ? ' · ' + seconds.toFixed(1) + ' s last image' : '');
    options();
    if (!current && done) {
      const key = location.hash.slice(1);
      await navigate(
        items.find((a) => a.key === key && a.ready) ||
          items.find((a) => a.ready && !a.finished) ||
          items.find((a) => a.ready),
      );
    } else if (current && saved === changed) refresh();
  } catch (e) {
    fail(e);
  } finally {
    polling = false;
  }
}
$('run').onclick = async () => {
  $('run').disabled = true;
  try {
    await api('run', {});
    await poll();
  } catch (e) {
    fail(e);
  } finally {
    $('run').disabled = false;
  }
};
poll();
setInterval(() => {
  if (!document.hidden) poll();
}, 4000);
