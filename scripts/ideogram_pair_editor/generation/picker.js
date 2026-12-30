let selected = [],
  draft = [],
  slot = 0,
  uploading = false,
  exampleKey = 'garden_r3';
const slotsFor = (keys) => Array.from({ length: Math.min(setup.maxRefs, keys.length + 1) }, (_, i) => i);
const isEdit = () => $('task').value === 'edit';
const uploadRoute = () => (isEdit() ? '/edit-upload' : '/upload');
const labelFor = (k) => (/^[ue]/.test(k) ? '↑ ' + k.slice(1, 6) : k);
function button(text, title, action) {
  const b = document.createElement('button');
  b.textContent = text;
  b.title = title;
  b.setAttribute('aria-label', title);
  b.onclick = action;
  return b;
}
function tile(key, title, action, badge) {
  const b = button('', title, action);
  b.className = 'tile';
  if (key) {
    const im = new Image();
    im.src = '/ref/' + key;
    im.alt = '';
    b.append(im);
  } else b.textContent = '+ Add';
  const tag = document.createElement('span');
  tag.textContent = badge;
  b.append(tag);
  return b;
}
function refs() {
  $('refCount').textContent =
    (isEdit() ? 'Source + references' : 'Reference photos') + ' · ' + selected.length + '/' + setup.maxRefs;
  const match = Object.keys(setup.presets).find((k) => setup.presets[k].refs.join() === selected.join());
  $('set').querySelector('[value="current"]').textContent = 'Custom · ' + selected.map(labelFor).join(' + ');
  $('set').value = match || 'current';
  if (match) exampleKey = match;
  $('refs').replaceChildren(
    ...slotsFor(selected).map((i) => {
      const k = selected[i];
      return tile(
        k,
        k ? 'Replace ' + labelFor(k) : 'Add photo',
        () => openPicker(i),
        k ? i + 1 + ' · ' + labelFor(k) : String(i + 1),
      );
    }),
  );
}
function openPicker(i, initial = selected) {
  draft = initial.slice();
  slot = Math.min(i, draft.length, setup.maxRefs - 1);
  $('tip').textContent = isEdit()
    ? 'Photo 1 is the source to edit. Add optional references and describe what to change.'
    : 'Choose up to ' + setup.maxRefs + ' photos of one person. Put the main face first.';
  $('feedback').textContent = '';
  drawPicker();
  $('picker').showModal();
}
function choose(k) {
  const at = draft.indexOf(k);
  if (at >= 0) {
    if (slot < draft.length) [draft[slot], draft[at]] = [draft[at], draft[slot]];
    else slot = at;
  } else {
    draft[slot] = k;
    if (draft.length < setup.maxRefs) slot = draft.length;
    else slot = (slot + 1) % setup.maxRefs;
  }
  $('feedback').textContent = '';
  drawPicker();
}
function drawPicker() {
  const slots = slotsFor(draft).map((i) => {
    const k = draft[i],
      group = document.createElement('div');
    const pick = tile(
      k,
      'Select slot ' + (i + 1),
      () => {
        slot = Math.min(i, draft.length);
        drawPicker();
      },
      k ? i + 1 + ' · ' + labelFor(k) : String(i + 1),
    );
    pick.setAttribute('aria-pressed', String(slot === i));
    group.append(pick);
    if (k) {
      const tools = document.createElement('div');
      for (const d of [-1, 1]) {
        const b = button(d < 0 ? '←' : '→', 'Move ' + labelFor(k) + (d < 0 ? ' left' : ' right'), () => {
          slot = i + d;
          [draft[slot], draft[i]] = [draft[i], draft[slot]];
          drawPicker();
        });
        b.disabled = !draft[i + d];
        tools.append(b);
      }
      tools.append(
        button('×', 'Remove ' + labelFor(k), () => {
          draft.splice(i, 1);
          slot = draft.length;
          drawPicker();
        }),
      );
      group.append(tools);
    }
    return group;
  });
  $('slots').replaceChildren(...slots);
  $('choice').textContent = (draft[slot] ? 'Replace ' : 'Fill ') + 'slot ' + (slot + 1);
  $('apply').disabled = !draft.length || uploading;
  $('apply').textContent = 'Use ' + draft.length + (draft.length === 1 ? ' photo' : ' photos');
  const keys = [...setup.uploads.filter((k) => isEdit() || !k.startsWith('e')), ...setup.library];
  if ($('library').dataset.keys !== keys.join()) {
    $('library').dataset.keys = keys.join();
    $('library').replaceChildren(
      ...keys.map((k) => tile(k, 'Choose ' + labelFor(k), () => choose(k), labelFor(k))),
    );
    $('library').scrollTop = 0;
  }
  Array.from($('library').children).forEach((b, i) => {
    const pos = draft.indexOf(keys[i]);
    b.setAttribute('aria-pressed', String(pos >= 0));
    b.lastChild.textContent = (pos >= 0 ? pos + 1 + ' · ' : '') + labelFor(keys[i]);
  });
}
async function uploadPhotos(files) {
  if (!files.length || uploading) return;
  const msg = $('feedback');
  if (files.length > setup.maxRefs || (files.length > 1 && draft.length + files.length > setup.maxRefs)) {
    msg.textContent =
      'Up to ' + setup.maxRefs + ' photos. Remove photos or clear the slots before adding this batch.';
    return;
  }
  uploading = true;
  for (const id of ['upload', 'clear', 'apply', 'cancel']) $(id).disabled = true;
  $('slots').inert = $('library').inert = true;
  try {
    const keys = [];
    for (const file of files) {
      if (file.size > 20 * 1024 * 1024) throw Error('Choose a photo up to 20 MB.');
      msg.textContent =
        (isEdit() ? 'Adding image ' : 'Checking face ') + (keys.length + 1) + ' of ' + files.length + '…';
      const res = await fetch(uploadRoute(), {
        method: 'POST',
        headers: { 'X-Local': setup.token },
        body: file,
      });
      if (res.status === 403) throw Error('Refresh Test Studio and try again.');
      const result = await res.json();
      if (!res.ok) throw Error(result.error || 'Upload failed.');
      if (!setup.uploads.includes(result.key)) setup.uploads.unshift(result.key);
      if (!keys.includes(result.key)) keys.push(result.key);
    }
    if (keys.length === 1) choose(keys[0]);
    else {
      draft = [...new Set([...draft, ...keys])];
      slot = Math.min(draft.length, setup.maxRefs - 1);
      msg.textContent = 'Photos added. Check their order before applying.';
    }
  } catch (e) {
    msg.textContent = e.message;
  } finally {
    uploading = false;
    for (const id of ['upload', 'clear', 'cancel']) $(id).disabled = false;
    $('slots').inert = $('library').inert = false;
    drawPicker();
  }
}
document.addEventListener('DOMContentLoaded', () => {
  $('edit').onclick = () => openPicker(selected.length % setup.maxRefs);
  $('picker').oncancel = (e) => {
    if (uploading) e.preventDefault();
  };
  $('cancel').onclick = () => $('picker').close();
  $('apply').onclick = () => {
    selected = draft.slice();
    refs();
    sync();
    $('picker').close();
  };
  $('clear').onclick = () => {
    draft = [];
    slot = 0;
    $('feedback').textContent = '';
    drawPicker();
  };
  $('upload').onclick = () => $('files').click();
  $('files').onchange = (e) => {
    uploadPhotos([...e.target.files]);
    e.target.value = '';
  };
  $('picker').ondragover = (e) => e.preventDefault();
  $('picker').ondrop = (e) => {
    e.preventDefault();
    uploadPhotos([...e.dataTransfer.files]);
  };
});
