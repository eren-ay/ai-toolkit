'use strict';
// Only pass a selected view after an explicit import. The renderer never edits Pair Studio.
(() => {
  const origin = 'http://127.0.0.1:8678';
  if (location.pathname === '/generation') {
    const frame = document.querySelector('iframe');
    const notice = document.getElementById('renderStatus');
    const timeout = setTimeout(() => {
      notice.textContent = 'Cannot reach the local renderer on port 8678. Check the service and reload.';
    }, 8000);
    window.addEventListener('message', (event) => {
      if (event.origin === origin && event.source === frame.contentWindow && event.data?.type === 'test-ready') {
        clearTimeout(timeout);
        notice.hidden = true;
      }
    });
    const compare = new URLSearchParams(location.search).has('compare');
    frame.src = origin + '/?panel=1' + (compare ? '&compare=1' : '');
    return;
  }
  const review = location.pathname === '/editor';
  const auto = new URLSearchParams(location.search).get('test');
  const panel = document.createElement('dialog');
  panel.id = 'testPanel';
  panel.innerHTML = `
    <div class="testBar">
      <strong>Test generation</strong>
      <span id="testContext"></span>
      <button id="testRef">Use reference</button>
      <button id="testGoal">Use target</button>
      <button id="testPair">Use pair</button>
      <button id="testClose" aria-label="Close test panel">Close</button>
    </div>
    <div id="testNotice" role="status"></div>
    <iframe title="Test generation controls"></iframe>`;
  document.body.append(panel);
  const frame = panel.querySelector('iframe');
  const buttons = ['testRef', 'testGoal', 'testPair'].map($);
  let ready = false;
  $('testPair').hidden = !review;
  $('testRef').title = 'Use this exact version as the first reference. You can add more in the picker.';
  $('testGoal').title = 'Use the target description for the scene. Keep the current reference photos.';
  $('testPair').title = 'Import this reference and the current edit instructions, including unsaved edits.';
  function openPanel() {
    $('testContext').textContent = review ? [ref, target].join(' → ') : $('filename').textContent;
    if (!review && !$('testContext').textContent) {
      const observer = new MutationObserver(() => {
        $('testContext').textContent = $('filename').textContent;
        observer.disconnect();
      });
      observer.observe($('filename'), { childList: true });
    }
    $('testNotice').textContent = ready ? '' : 'Connecting to the local test renderer…';
    buttons.forEach((b) => (b.disabled = !ready));
    panel.showModal();
    if (!ready) {
      frame.src = origin + '/?panel=1' + (auto === 'compare' ? '&compare=1' : '');
      setTimeout(() => {
        if (!ready)
          $('testNotice').textContent = 'Test renderer unavailable. Check the local service on port 8678.';
      }, 6000);
    }
  }
  $('testOpen').onclick = openPanel;
  $('testClose').onclick = () => panel.close();
  window.addEventListener('message', (event) => {
    if (event.origin !== origin || event.source !== frame.contentWindow) return;
    if (event.data?.type === 'test-ready') {
      ready = true;
      buttons.forEach((b) => (b.disabled = false));
      $('testNotice').textContent = '';
    }
    if (event.data?.type === 'test-feedback') $('testNotice').textContent = event.data.text;
  });
  function scene(fields) {
    const instructions = ['Keep the person from the reference photos'];
    const omit = new Set([
      'height',
      'roll',
      'depth',
      'lens_appearance',
      'perspective_distortion',
      'visible_boundaries',
      'distance',
      'materials_and_patterns',
      'interaction',
      'eyelids',
    ]);
    for (const section of ['pose', 'expression', 'outfit', 'camera', 'scene', 'lighting']) {
      const list = Object.entries(fields[section] || {})
        .filter(
          ([key, v]) => !omit.has(key) && v && !/^(not visible|unclear|unknown|none visible|n\/a)/i.test(v),
        )
        .map(([, v]) => v.trim().replace(/[.]$/, ''));
      if (list.length)
        instructions.push(section[0].toUpperCase() + section.slice(1) + ' — ' + list.join(', '));
    }
    return instructions.join('. ');
  }
  async function send(kind) {
    try {
      const message = { type: 'pair-input' };
      if (kind !== 'testGoal') {
        const name = review ? ref : current;
        const original = review ? !view(name, 'ref') : !current.includes('::');
        if (!name) throw Error('Select an image first.');
        if (original && /^char-5\/\d{3}\.jpg$/.test(name)) {
          message.key = name.slice(7, 10);
        } else {
          const response = await fetch(review ? src(name, 'ref') : path(name));
          if (!response.ok) throw Error('Could not load this reference version.');
          message.file = await response.blob();
        }
      }
      if (kind !== 'testRef') {
        if (review) {
          const caption = read();
          const edit = caption.instruction_caption;
          if (edit.high_level_instruction.trim()) {
            message.prompt = [
              edit.high_level_instruction,
              ...edit.content_change_instructions.map((r) => r.desc),
              ...edit.style_change_instructions.map((r) => r.desc),
            ].join(' ');
            if (kind === 'testPair') message.caption = caption;
          } else {
            let key = target;
            if (view(target, 'target')) {
              const status = await (await fetch('/descriptions/status')).json();
              const version = status.images.find(
                (row) =>
                  row.active &&
                  row.image === target &&
                  row.role === 'target' &&
                  row.kind === currentMode(target, 'target'),
              );
              if (!version?.version) throw Error('Describe this target version or generate a draft first.');
              key = version.key;
            }
            const response = await fetch('/descriptions/item?name=' + encodeURIComponent(key));
            if (!response.ok) throw Error('Describe the target or generate a draft first.');
            message.prompt = scene((await response.json()).description);
          }
        } else {
          if (!record) throw Error('This version has no description yet.');
          if (mode === 'json') readRaw();
          message.prompt = scene(values);
        }
      }
      $('testNotice').textContent = 'Importing…';
      frame.contentWindow.postMessage(message, origin);
    } catch (error) {
      $('testNotice').textContent = error.message;
    }
  }
  buttons.forEach((button) => (button.onclick = () => send(button.id)));
  if (auto && !review) openPanel();
})();
