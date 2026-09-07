// Theme, mobile menu, copy buttons
document.addEventListener('DOMContentLoaded', () => {
  const html = document.documentElement;
  const toggle = document.getElementById('theme-toggle');
  const menuBtn = document.getElementById('menu-toggle');
  const nav = document.getElementById('main-nav');
  const path = window.location.pathname.split('/').pop() || 'index.html';

  // Theme
  const saved = localStorage.getItem('rmath-theme');
  if (saved) html.setAttribute('data-theme', saved);
  else if (window.matchMedia('(prefers-color-scheme: dark)').matches) html.setAttribute('data-theme', 'dark');

  toggle?.addEventListener('click', () => {
    const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-theme', next);
    localStorage.setItem('rmath-theme', next);
    toggle.textContent = next === 'dark' ? '\u2600' : '\u263E';
  });

  if (toggle) toggle.textContent = html.getAttribute('data-theme') === 'dark' ? '\u2600' : '\u263E';

  // Mobile menu
  menuBtn?.addEventListener('click', () => nav?.classList.toggle('open'));

  // Active link
  document.querySelectorAll('nav a, .sidebar a').forEach(a => {
    const href = a.getAttribute('href');
    if (href === path || (path === '' && href === 'index.html')) a.classList.add('active');
  });

  // Copy buttons on code blocks
  document.querySelectorAll('pre').forEach(pre => {
    const btn = document.createElement('button');
    btn.className = 'copy-btn';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy code');
    btn.addEventListener('click', () => {
      const code = pre.querySelector('code');
      const text = (code || pre).textContent;
      navigator.clipboard.writeText(text).then(() => {
        btn.textContent = 'Copied!';
        btn.classList.add('copied');
        setTimeout(() => { btn.textContent = 'Copy'; btn.classList.remove('copied'); }, 1500);
      });
    });
    pre.style.position = 'relative';
    pre.appendChild(btn);
  });
});
