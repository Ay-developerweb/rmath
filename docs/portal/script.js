// Theme, mobile menu, copy buttons, syntax highlighting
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

  // Lightweight syntax highlighting for Python
  document.querySelectorAll('pre code').forEach(code => {
    const text = code.textContent;
    // Only highlight if it looks like Python (has import/def/print)
    if (!/\b(import|def|print|class|for|if|return|with|as)\b/.test(text)) return;

    let html = text
      // Comments first (before strings)
      .replace(/(#.*?)$/gm, '<span class="hl-comment">$1</span>')
      // Strings (single and double quoted, including f-strings)
      .replace(/(f?"""[\s\S]*?"""|f?'''[\s\S]*?'''|f?"[^"\\]*(?:\\.[^"\\]*)*"|f?'[^'\\]*(?:\\.[^'\\]*)*')/g, '<span class="hl-string">$1</span>')
      // Keywords
      .replace(/\b(import|from|as|def|class|return|if|else|elif|for|while|with|in|not|and|or|True|False|None|print|lambda|try|except|finally|raise|yield|assert|pass|break|continue|global|nonlocal|del|is)\b/g, '<span class="hl-keyword">$1</span>')
      // Built-in functions
      .replace(/\b(len|range|int|float|str|list|dict|tuple|set|type|isinstance|zip|map|enumerate|sorted|reversed|min|max|sum|abs|round|any|all|open|super|property|staticmethod|classmethod)\b(?=\()/g, '<span class="hl-builtin">$1</span>')
      // Numbers
      .replace(/\b(\d+\.?\d*(?:e[+-]?\d+)?)\b/g, '<span class="hl-number">$1</span>')
      // Decorators
      .replace(/(@\w+)/g, '<span class="hl-decorator">$1</span>');

    code.innerHTML = html;
  });
});
