(() => {
  'use strict';
  const table = document.getElementById('source-table');
  const status = document.getElementById('source-status');
  const stats = document.getElementById('source-stats');
  const viewerLines = document.getElementById('viewer-lines');
  const copyButton = document.getElementById('copy-source');
  const errorMessage = document.getElementById('source-error');
  if (!table) return;

  let sourceText = '';
  const setStatus = (message) => { if (status) status.textContent = message; };

  function renderSource(text) {
    const lines = text.split('\n');
    const fragment = document.createDocumentFragment();
    lines.forEach((line, index) => {
      const row = document.createElement('div');
      row.className = 'source-row';
      row.id = `source-line-${index + 1}`;
      const number = document.createElement('a');
      number.className = 'source-line-number';
      number.href = `#source-line-${index + 1}`;
      number.textContent = String(index + 1);
      number.setAttribute('aria-label', `Line ${index + 1}`);
      const code = document.createElement('span');
      code.className = 'source-line-text';
      code.textContent = line || '\u00a0';
      row.append(number, code);
      fragment.append(row);
    });
    table.replaceChildren(fragment);
    if (stats) stats.textContent = `${lines.length.toLocaleString()} lines · ${(new Blob([text]).size / 1024).toFixed(1)} KB`;
    if (viewerLines) viewerLines.textContent = `${lines.length.toLocaleString()} LINES`;
  }

  fetch('code.py')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.text();
    })
    .then((text) => {
      sourceText = text;
      renderSource(sourceText);
      if (copyButton) copyButton.disabled = false;
      setStatus('Source loaded as plain text. No code was executed.');
      if (location.hash.startsWith('#source-line-')) {
        requestAnimationFrame(() => document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView());
      }
    })
    .catch(() => {
      if (errorMessage) errorMessage.hidden = false;
      if (stats) stats.textContent = 'Source could not be loaded';
      setStatus('Source viewer could not load code.py. The direct download remains available.');
    });

  if (copyButton) {
    copyButton.addEventListener('click', async () => {
      if (!sourceText) return;
      try {
        await navigator.clipboard.writeText(sourceText);
        setStatus('Copied the bundled code.py source to the clipboard.');
      } catch (_) {
        const temporary = document.createElement('textarea');
        temporary.value = sourceText;
        temporary.setAttribute('readonly', '');
        temporary.style.position = 'fixed';
        temporary.style.opacity = '0';
        document.body.append(temporary);
        temporary.select();
        const copied = document.execCommand('copy');
        temporary.remove();
        setStatus(copied ? 'Copied the bundled code.py source to the clipboard.' : 'Clipboard access was unavailable. Use Download code.py instead.');
      }
    });
  }
})();
