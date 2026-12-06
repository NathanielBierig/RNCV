// <div class="quiz" data-answer="1" data-why="..."><p>question</p><button>a</button><button>b</button></div>
document.querySelectorAll('.quiz').forEach(q => {
  const out = document.createElement('p'); q.appendChild(out);
  const b = [...q.querySelectorAll('button')];
  b.forEach((x, i) => x.onclick = () => {
    b.forEach(y => y.className = '');
    const ok = i === +q.dataset.answer;
    x.className = ok ? 'right' : 'wrong';
    out.textContent = ok ? 'Yes. ' + q.dataset.why : 'Not that one. Try again.';
  });
});
