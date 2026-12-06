// <a href="../../path" data-lines="53-65"> opens that file in a side panel, lines numbered and highlighted.
(() => {
  const panel = document.createElement('aside');
  panel.className = 'code'; panel.hidden = true;
  panel.innerHTML = '<div class="bar"><b></b><button>Close</button></div><ol></ol>';
  document.body.appendChild(panel);
  const close = () => { panel.hidden = true; document.body.classList.remove('split'); };
  panel.querySelector('button').onclick = close;
  document.querySelectorAll('a[data-lines]').forEach(a => a.addEventListener('click', e => {
    const path = a.getAttribute('href').replace('../../', ''), src = (window.CODE || {})[path];
    if (!src) return;
    e.preventDefault();
    const [from, to = from] = a.dataset.lines.split('-').map(Number);
    panel.querySelector('b').textContent = path + (from ? ', lines ' + a.dataset.lines : '');
    const list = panel.querySelector('ol');
    list.replaceChildren(...src.map((text, i) => {
      const li = document.createElement('li'); li.textContent = text || ' ';
      if (i + 1 >= from && i + 1 <= to) li.className = 'hl';
      return li;
    }));
    panel.hidden = false; document.body.classList.add('split');
    const first = list.children[Math.max(0, from - 1)];
    panel.scrollTop = first.offsetTop - 80;
  }));
})();
