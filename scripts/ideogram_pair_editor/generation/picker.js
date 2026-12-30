let selected = [],
  draft = [],
  slot = 0,
  uploading = false,
  draggedKey = null,
  exampleKey = 'garden_r3';
const slotsFor = (keys) => Array.from({ length: Math.min(setup.maxRefs, keys.length + 1) }, (_, i) => i);
const isEdit = () => $('task').value === 'edit';
const uploadRoute = () => (isEdit() ? '/edit-upload' : '/upload');
const isBackground = (key) => key.startsWith('b');
const isCutout = (key) => key.startsWith('c');
let cutoutKeys = [],
  personOnly = false;
function labelFor(k) {
  if (isCutout(k)) {
    const [character, name] = k.split('-');
    return 'Cut · ' + (character === 'c5' ? name : character.toUpperCase() + ' ' + name.slice(-5));
  }
  return isBackground(k) ? 'BG · ' + k.slice(1, 5) : /^[ue]/.test(k) ? '↑ ' + k.slice(1, 6) : k;
}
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
    im.draggable = false;
    if (isCutout(key)) {
      im.onerror = () => {
        b.disabled = true;
        b.title = 'Cutout unavailable. Check the mask in Select images.';
        im.alt = 'Unavailable';
      };
    }
    b.dataset.key = key;
    b.draggable = true;
    im.alt = '';
    b.append(im);
  } else b.textContent = '+ Add';
  const tag = document.createElement('span');
  tag.textContent = badge;
  b.append(tag);
  return b;
}
function refs() {
  const backgrounds = selected.flatMap((k, i) => (isBackground(k) ? ['@' + (i + 1)] : []));
  $('backgroundNote').hidden = isEdit() || !backgrounds.length;
  $('backgroundNote').textContent =
    'Background · ' + backgrounds.join(', ') + ' · Excluded from face refinement';
  $('refCount').textContent =
    (isEdit() ? 'Source + references' : 'Reference photos') + ' · ' + selected.length + '/' + setup.maxRefs;
  const match = Object.keys(setup.presets).find((k) => setup.presets[k].refs.join() === selected.join());
  $('set').querySelector('[value="current"]').textContent = 'Custom · ' + selected.map(labelFor).join(' + ');
  $('set').value = match || 'current';
  if (match) exampleKey = match;
  $('refs').replaceChildren(
    ...slotsFor(selected).map((i) => {
      if (selected[i]) return referenceCard(i);
      return tile(null, 'Add photo', () => openPicker(i), String(i + 1));
    }),
  );
}
function openPicker(i, initial = selected) {
  draft = initial.slice();
  slot = Math.min(i, draft.length, setup.maxRefs - 1);
  $('background').hidden = isEdit();
  $('tip').textContent = isEdit()
    ? 'Photo 1 is the source to edit. Add optional references and describe what to change.'
    : 'Add photos of one person. Images without a clear face are labeled BG and used as backgrounds.';
  $('feedback').textContent = '';
  showLibrary(false);
  $('picker').showModal();
}
async function showLibrary(people) {
  personOnly = people;
  $('photos').setAttribute('aria-pressed', String(!people));
  $('personOnly').setAttribute('aria-pressed', String(people));
  const filter = $('cutoutCharacter'),
    note = $('cutoutNote');
  filter.hidden = true;
  note.hidden = !people;
  cutoutKeys = [];
  drawPicker();
  if (!people) return;
  note.textContent = 'Loading saved cutouts…';
  try {
    const response = await fetch('/cutouts');
    if (!response.ok) throw Error();
    const keys = await response.json();
    if (!personOnly) return;
    cutoutKeys = keys;
    const preferred = filter.value || 'c5';
    const characters = [...new Set(keys.map((k) => k.split('-')[0]))];
    filter.replaceChildren(
      ...characters.map((id) => {
        const count = keys.filter((k) => k.startsWith(id + '-')).length;
        return new Option('Char ' + id.slice(1) + ' (' + count + ')', id);
      }),
    );
    if (characters.includes(preferred)) filter.value = preferred;
    filter.hidden = !characters.length;
    note.textContent = keys.length
      ? 'Saved reference cutouts. To add more, apply a reference mask in Select images.'
      : 'No cutouts yet. Apply a reference mask in Select images first.';
    drawPicker();
  } catch {
    note.textContent = 'Could not load cutouts. Click Person only to retry.';
  }
}
function choose(k) {
  const at = draft.indexOf(k);
  if (at >= 0) {
    if (slot < draft.length) [draft[slot], draft[at]] = [draft[at], draft[slot]];
    else slot = at;
  } else {
    draft[slot] = k;
    if (draft.length < setup.maxRefs) slot = draft.length;
    else slot = Math.min(slot + 1, setup.maxRefs - 1);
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
    group.ondragover = (e) => {
      if (!draggedKey) return;
      e.preventDefault();
      group.classList.add('highlight');
    };
    group.ondragleave = () => group.classList.remove('highlight');
    group.ondrop = (e) => {
      if (!draggedKey) return;
      e.preventDefault();
      e.stopPropagation();
      const old = draft.indexOf(draggedKey);
      slot = i;
      if (old < 0) choose(draggedKey);
      else {
        draft.splice(i, 0, draft.splice(old, 1)[0]);
        drawPicker();
      }
      draggedKey = null;
    };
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
  const keys = personOnly
    ? cutoutKeys.filter((k) => k.startsWith($('cutoutCharacter').value + '-'))
    : [...setup.uploads.filter((k) => isEdit() || !k.startsWith('e')), ...setup.library];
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
async function uploadPhotos(files, direct = false, background = false) {
  if (!files.length || uploading) return;
  const msg = $(direct ? 'problem' : 'feedback');
  msg.hidden = false;
  const currentPhotos = direct ? selected : draft;
  if ((direct || background || files.length > 1) && currentPhotos.length + files.length > setup.maxRefs) {
    msg.textContent =
      'Up to ' + setup.maxRefs + ' photos. Remove photos or clear the slots before adding this batch.';
    return;
  }
  uploading = true;
  const uploadButton = $(direct ? 'edit' : background ? 'background' : 'upload');
  uploadButton.setAttribute('aria-busy', 'true');
  if (direct) {
    pending = true;
    $('inputs').inert = true;
    sync();
  }
  for (const id of ['upload', 'background', 'clear', 'apply', 'cancel']) $(id).disabled = true;
  $('slots').inert = $('library').inert = $('libraryTools').inert = true;
  try {
    const keys = [];
    for (const file of files) {
      if (file.size > 20 * 1024 * 1024) throw Error('Choose a photo up to 20 MB.');
      msg.textContent =
        (background ? 'Adding background ' : 'Adding image ') +
        (keys.length + 1) +
        ' of ' +
        files.length +
        '…';
      const res = await fetch(background ? '/background-upload' : uploadRoute(), {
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
    if (direct) {
      const next = [...new Set([...selected, ...keys])];
      if (next.length === selected.length) throw Error('These photos are already selected.');
      applyReferences(next);
      problem();
    } else if (keys.length === 1) {
      if (background) slot = draft.length;
      choose(keys[0]);
      if (!isEdit() && isBackground(keys[0]))
        msg.textContent = 'Background added. Use @' + (draft.indexOf(keys[0]) + 1) + ' in your instruction.';
    } else {
      draft = [...new Set([...draft, ...keys])];
      slot = Math.min(draft.length, setup.maxRefs - 1);
      msg.textContent = 'Photos added. Check their order before applying.';
    }
  } catch (e) {
    msg.textContent = e.message;
  } finally {
    uploading = false;
    uploadButton.removeAttribute('aria-busy');
    for (const id of ['upload', 'background', 'clear', 'cancel']) $(id).disabled = false;
    $('slots').inert = $('library').inert = $('libraryTools').inert = false;
    if (direct) {
      pending = false;
      $('inputs').inert = false;
      sync();
    } else drawPicker();
  }
}
document.addEventListener('DOMContentLoaded', () => {
  $('edit').onclick = () => openPicker(selected.length);
  $('photos').onclick = () => showLibrary(false);
  $('personOnly').onclick = () => showLibrary(true);
  $('cutoutCharacter').onchange = drawPicker;
  $('picker').oncancel = (e) => {
    if (uploading) e.preventDefault();
  };
  $('cancel').onclick = () => $('picker').close();
  $('apply').onclick = () => {
    applyReferences(draft.slice());
    $('picker').close();
  };
  $('clear').onclick = () => {
    draft = [];
    slot = 0;
    $('feedback').textContent = '';
    drawPicker();
  };
  $('background').onclick = () => $('backgroundFile').click();
  $('backgroundFile').onchange = (e) => {
    uploadPhotos([...e.target.files], false, true);
    e.target.value = '';
  };
  $('upload').onclick = () => $('files').click();
  $('files').onchange = (e) => {
    uploadPhotos([...e.target.files]);
    e.target.value = '';
  };
  $('picker').addEventListener('dragstart', (e) => {
    const key = e.target.closest('.tile')?.dataset.key;
    if (!key) return;
    draggedKey = key;
    e.dataTransfer.setData('text/plain', key);
  });
  $('picker').addEventListener('dragend', () => {
    draggedKey = null;
    $('slots')
      .querySelectorAll('.highlight')
      .forEach((el) => el.classList.remove('highlight'));
  });
  function addFiles(files) {
    if (!setup || pending || uploading || $('comparison').open || $('referencePreview').open) return;
    uploadPhotos([...files], !$('picker').open);
  }
  document.addEventListener('dragover', (e) => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
    if (!$('picker').open) $('refs').classList.add('dropping');
  });
  document.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) $('refs').classList.remove('dropping');
  });
  document.addEventListener('drop', (e) => {
    $('refs').classList.remove('dropping');
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
  });
  document.addEventListener('paste', (e) => {
    if (!e.clipboardData.files.length) return;
    e.preventDefault();
    addFiles(e.clipboardData.files);
  });
});
