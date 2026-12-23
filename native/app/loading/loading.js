// `#stopped=<the engine's last words>` when the engine ended by itself (src/main.rs).
function show() {
  const why = /^#stopped=(.*)$/s.exec(location.hash);
  document.getElementById('starting').hidden = !!why;
  document.getElementById('stopped').hidden = !why;
  document.getElementById('why').textContent = why ? decodeURIComponent(why[1]) : '';
}
show();
addEventListener('hashchange', show);
setTimeout(() => (document.getElementById('slow').hidden = false), 4000);
