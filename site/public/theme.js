// Runs before the page is drawn, so that it never flashes in the other mode. The visitor's own
// choice is kept in this browser; without one the page follows the system, also when it changes.
const system = window.matchMedia('(prefers-color-scheme: light)');
const chosen = () => {
  try {
    return localStorage.getItem('theme');
  } catch {
    return null; // storage is off: follow the system
  }
};

function setTheme(theme, keep = false) {
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#0c0c0c' : '#ffffff';
  if (keep) {
    try {
      localStorage.setItem('theme', theme);
    } catch {
      /* it lasts until the page is closed */
    }
  }
  window.dispatchEvent(new Event('themechange'));
}

const wanted = () => (['dark', 'light'].includes(chosen()) ? chosen() : system.matches ? 'light' : 'dark');
setTheme(wanted());
system.addEventListener('change', () => setTheme(wanted()));
