'use strict';

// Tags are one-based positions at the model boundary. Track the underlying photo
// while editing so reordering or removing a slot never silently redirects a tag.
const positions =
  /(?<![\p{L}\p{N}_@])(@(?:image[ \t]*)?|image[ \t]*#?[ \t]*|picture[ \t]+)([0-9]+)(?![\p{L}\p{N}_])/giu;
function applyReferences(next) {
  dismissTags();
  const field = $('prompt');
  field.value = field.value.replace(positions, (text, prefix, number) => {
    const key = selected[Number(number) - 1];
    if (!key) return text;
    let index = next.indexOf(key);
    // Keep tags when switching a library original to its own mask (or back).
    // If both versions were selected, removal must still flag the missing tag.
    if (index < 0) {
      const replacement = next[Number(number) - 1];
      if (
        replacement &&
        !selected.includes(replacement) &&
        (replacement.startsWith('c5-' + key + '-') || key.startsWith('c5-' + replacement + '-'))
      ) {
        index = Number(number) - 1;
      }
    }
    return index < 0 ? '@missing' + number : prefix + (index + 1);
  });
  selected = next;
  refs();
  sync();
}
function validateTags() {
  const text = $('prompt').value;
  const missing = text.match(/(?<![\p{L}\p{N}_@])@missing\d+\b/iu);
  const bad = [...text.matchAll(positions)].find((m) => !selected[Number(m[2]) - 1]);
  const message = missing
    ? 'Photo removed. Replace ' + missing[0] + ' with a tag or delete it.'
    : bad
      ? bad[0] + ' has no matching photo. Type @ to choose one.'
      : '';
  $('tagError').hidden = !message;
  $('tagError').textContent = message;
  $('prompt').setAttribute('aria-invalid', String(!!message));
  return !message;
}

let activeTag = 0,
  draggedPhoto = null,
  previewIndex = 0;
function partialTag() {
  const field = $('prompt');
  return field.value.slice(0, field.selectionStart).match(/(?<![\p{L}\p{N}_@])@(?:image[ \t]*)?(\d*)$/iu);
}
function insertTag(index) {
  const field = $('prompt');
  const start = partialTag()?.index ?? field.selectionStart;
  const end = field.selectionEnd;
  const left = /[\p{L}\p{N}_@]$/u.test(field.value.slice(0, start)) ? ' ' : '';
  const right = end === field.value.length || /^[\p{L}\p{N}_@]/u.test(field.value.slice(end)) ? ' ' : '';
  field.focus();
  field.setRangeText(left + '@' + (index + 1) + right, start, end, 'end');
  field.dispatchEvent(new Event('input', { bubbles: true }));
  dismissTags();
}
function dismissTags() {
  $('tagMenu').hidden = true;
  $('prompt').removeAttribute('aria-activedescendant');
  $('refs')
    .querySelectorAll('.highlight')
    .forEach((card) => card.classList.remove('highlight'));
}
function highlightTag(index) {
  const menu = $('tagMenu');
  activeTag = (index + menu.childElementCount) % menu.childElementCount;
  Array.from(menu.children).forEach((el, i) => el.setAttribute('aria-selected', String(i === activeTag)));
  const active = menu.children[activeTag];
  $('prompt').setAttribute('aria-activedescendant', active.id);
  Array.from($('refs').children).forEach((card, i) =>
    card.classList.toggle('highlight', i === Number(active.dataset.index)),
  );
}
function showTags() {
  dismissTags();
  const field = $('prompt'),
    match = partialTag();
  if (!match || field.selectionStart !== field.selectionEnd) return;
  const menu = $('tagMenu');
  menu.replaceChildren();
  selected.forEach((key, i) => {
    if (!String(i + 1).startsWith(match[1])) return;
    const tag = '@' + (i + 1);
    const option = button(tag, 'Insert ' + tag + ' · ' + labelFor(key), () => insertTag(i));
    const image = new Image();
    image.src = '/ref/' + key;
    image.alt = '';
    option.prepend(image);
    option.id = 'mention' + i;
    option.dataset.index = i;
    option.setAttribute('role', 'option');
    option.tabIndex = -1;
    option.onpointerdown = (e) => e.preventDefault();
    const pos = menu.childElementCount;
    option.onpointerenter = () => highlightTag(pos);
    menu.append(option);
  });
  if (!menu.childElementCount) return;
  menu.hidden = false;
  highlightTag(0);
  menu.scrollIntoView({ block: 'nearest' });
}

function referenceCard(index) {
  const key = selected[index],
    tag = '@' + (index + 1);
  const card = document.createElement('div');
  card.className = 'reference';
  const photo = tile(key, 'Preview ' + tag, () => previewReference(index), labelFor(key));
  photo.ondragstart = (e) => {
    draggedPhoto = index;
    e.dataTransfer.effectAllowed = 'copyMove';
    e.dataTransfer.setData('text/plain', tag);
  };
  photo.ondragend = () => {
    draggedPhoto = null;
    card.classList.remove('highlight');
  };
  card.ondragover = (e) => {
    if (draggedPhoto === null) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    card.classList.add('highlight');
  };
  card.ondragleave = () => card.classList.remove('highlight');
  card.ondrop = (e) => {
    if (draggedPhoto === null) return;
    e.preventDefault();
    const next = selected.slice();
    next.splice(index, 0, next.splice(draggedPhoto, 1)[0]);
    draggedPhoto = null;
    applyReferences(next);
  };
  const chip = button(tag, 'Insert ' + tag, () => insertTag(index));
  chip.className = 'tag';
  const swap = button('⇄', 'Replace ' + labelFor(key), () => openPicker(index));
  swap.className = 'swap';
  card.append(photo, chip, swap);
  return card;
}

function previewReference(index) {
  previewIndex = index;
  const key = selected[index];
  $('previewTitle').textContent = '@' + (index + 1) + ' · ' + labelFor(key);
  $('previewPhoto').src = '/photo/' + key;
  $('previewPane').classList.remove('actual');
  $('zoomPhoto').textContent = 'Actual size';
  $('referencePreview').showModal();
}
document.addEventListener('DOMContentLoaded', () => {
  const field = $('prompt');
  field.addEventListener('input', (e) => {
    if (!e.isComposing) showTags();
  });
  field.addEventListener('blur', dismissTags);
  field.addEventListener('click', showTags);
  field.addEventListener('keydown', (e) => {
    if ($('tagMenu').hidden || e.isComposing) return;
    if (['ArrowUp', 'ArrowDown', 'Enter', 'Tab', 'Escape'].includes(e.key)) {
      e.preventDefault();
      if (e.key === 'Escape') dismissTags();
      else if (e.key === 'Enter' || e.key === 'Tab') $('tagMenu').children[activeTag].click();
      else highlightTag(activeTag + (e.key === 'ArrowUp' ? -1 : 1));
    } else dismissTags();
  });
  field.ondragover = (e) => {
    if (draggedPhoto === null) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  };
  field.ondrop = (e) => {
    if (draggedPhoto === null) return;
    e.preventDefault();
    insertTag(draggedPhoto);
    draggedPhoto = null;
  };
  $('closePhoto').onclick = () => $('referencePreview').close();
  $('tagPhoto').onclick = () => {
    $('referencePreview').close();
    insertTag(previewIndex);
  };
  $('zoomPhoto').onclick = $('previewPhoto').onclick = () => {
    const pane = $('previewPane');
    const actual = pane.classList.toggle('actual');
    $('zoomPhoto').textContent = actual ? 'Fit' : 'Actual size';
    pane.scrollLeft = (pane.scrollWidth - pane.clientWidth) / 2;
    pane.scrollTop = (pane.scrollHeight - pane.clientHeight) / 2;
  };
});
