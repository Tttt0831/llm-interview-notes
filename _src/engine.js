'use strict';
/* ========== 基础工具 ========== */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(e.style, v);
    else if (k === 'html') e.innerHTML = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c instanceof Node ? c : document.createTextNode(c));
  return e;
}
const fmt = (x, d = 2) => (Math.abs(x) < 1e-9 ? 0 : x).toFixed(d);
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';

/* ========== 数据解码 ========== */
const DATA = window.__DATA__ || {};
const _cache = {};
function T(key) {           // 返回 {sh, a: Float32Array}
  if (_cache[key]) return _cache[key];
  const d = DATA.t[key];
  if (!d) throw new Error('缺少张量 ' + key);
  const s = atob(d.b), n = s.length, a = new Float32Array(n);
  if (d.k) for (let i = 0; i < n; i++) a[i] = d.c * Math.sinh(((s.charCodeAt(i) << 24) >> 24) / 127 * d.k);
  else for (let i = 0; i < n; i++) a[i] = ((s.charCodeAt(i) << 24) >> 24) * d.sc;
  return (_cache[key] = { sh: d.sh, a, ds: d.ds });
}
function row(key, r) { const t = T(key), w = t.sh[t.sh.length - 1]; return t.a.subarray(r * w, (r + 1) * w); }

/* ========== 颜色 ========== */
// 发散色：蓝(负)—白—红(正)，与论文常用 RdBu 一致
const RDBU = [[33,102,172],[103,169,207],[209,229,240],[247,247,247],[253,219,199],[239,138,98],[178,24,43]];
function div(v, s) {
  let t = Math.max(-1, Math.min(1, v / (s || 1)));
  t = (t + 1) / 2 * (RDBU.length - 1);
  const i = Math.min(RDBU.length - 2, Math.floor(t)), f = t - i, a = RDBU[i], b = RDBU[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
// 顺序色：白—深色，用于注意力权重、概率
function seqc(v, base = [138, 43, 31]) {
  const t = Math.max(0, Math.min(1, v));
  return [255 + (base[0] - 255) * t, 255 + (base[1] - 255) * t, 255 + (base[2] - 255) * t];
}
const css = c => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;

/* ========== 张量可视化 ========== */
const tip = h('div', { class: 'tip' });
document.addEventListener('DOMContentLoaded', () => document.body.append(tip));
function showTip(e, html) { tip.innerHTML = html; tip.style.display = 'block'; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }
function hideTip() { tip.style.display = 'none'; }

// 一行向量 → 彩色条。每个格子就是一维的数值，悬停可看具体数。
function strip(v, o = {}) {
  const n = v.length, s = o.scale || maxAbs(v) || 1;
  const c = h('canvas', { class: 'strip ' + (o.cls || ''), width: n, height: 1 });
  c.style.width = (o.w || 256) + 'px'; c.style.height = (o.hgt || 16) + 'px';
  if (n > (o.w || 256) * 1.5) c.style.imageRendering = 'auto';
  const g = c.getContext('2d'), im = g.createImageData(n, 1);
  for (let i = 0; i < n; i++) {
    const col = o.rgb ? o.rgb(v[i], i) : div(v[i], s);
    im.data[i * 4] = col[0]; im.data[i * 4 + 1] = col[1]; im.data[i * 4 + 2] = col[2]; im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  if (!o.notip) {
    c.addEventListener('mousemove', e => {
      const r = c.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.floor((e.clientX - r.left) / r.width * n)));
      const lo = Math.max(0, i - 2), hi = Math.min(n, i + 3), parts = [];
      for (let j = lo; j < hi; j++) parts.push((j === i ? '<b>' : '') + fmt(v[j], 3) + (j === i ? '</b>' : ''));
      showTip(e, `${o.name || '向量'} · 第 ${i} 维 / 共 ${n} 维<br>… ${parts.join(', ')} …`);
    });
    c.addEventListener('mouseleave', hideTip);
  }
  return c;
}
function maxAbs(v) { let m = 0; for (const x of v) m = Math.max(m, Math.abs(x)); return m; }
// 用分位数定颜色范围，避免少数离群维度把其他维度压成白色
function qscale(v, q = .985) { const a = Array.from(v, Math.abs).sort((x, y) => x - y); return a[Math.floor(q * (a.length - 1))] || 1; }

// 矩阵 → 热力图块
function tile(m, rows, cols, o = {}) {
  const c = h('canvas', { class: 'tile ' + (o.cls || ''), width: cols, height: rows });
  if (o.w) c.style.width = o.w + 'px';
  if (o.hgt) c.style.height = o.hgt + 'px';
  if (o.smooth) c.style.imageRendering = 'auto';
  const g = c.getContext('2d'), im = g.createImageData(cols, rows), s = o.scale || qscale(m);
  for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
    const i = r * cols + k, col = o.rgb ? o.rgb(m[i], r, k) : div(m[i], s);
    im.data[i * 4] = col[0]; im.data[i * 4 + 1] = col[1]; im.data[i * 4 + 2] = col[2]; im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  if (o.onhover) {
    c.addEventListener('mousemove', e => { const r = c.getBoundingClientRect(); o.onhover(e, Math.floor((e.clientY - r.top) / r.height * rows), Math.floor((e.clientX - r.left) / r.width * cols)); });
    c.addEventListener('mouseleave', hideTip);
  }
  return c;
}
function img(src, o = {}) { return h('img', { src: DATA.img[src] || src, alt: o.alt || '', class: o.cls, style: o.style, draggable: 'false' }); }

/* ========== 动画图引擎 ==========
   元素属性约定：
   data-s="3"     第 3 步出现并一直保留
   data-s="2-4"   只在第 2–4 步可见
   data-f="3,5"   第 3、5 步加跟踪框（框画在元素本身上，所以不会偏）
   步骤从 0 开始，对应 <ol class="cap"> 里的第几个 <li>。                       */
const FIG = {};
class Fig {
  constructor(el) {
    this.el = el; this.k = -1; this.wires = []; this.hooks = {}; this.timer = null;
    this.stage = $('.stage', el);
    this.caps = $$('ol.cap>li', el);
    this.n = this.caps.length;
    const b = FIG[el.dataset.fig];
    if (b) this.hooks = b(this.stage, this) || {};
    this.controls();
    if (this.n <= 1) { $('.ctrl', el).style.display = 'none'; if (!this.caps[0] || !this.caps[0].innerHTML.trim()) this.cap.style.display = 'none'; }
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.svg.setAttribute('class', 'wires');
    this.stage.append(this.svg);
    this.go(0, true);
    new ResizeObserver(() => this.drawWires()).observe(this.stage);
  }
  controls() {
    const c = h('div', { class: 'ctrl' });
    this.bPlay = h('button', { class: 'play', onclick: () => this.toggle() }, '▶ 播放');
    this.bPrev = h('button', { onclick: () => this.go(this.k - 1), title: '上一步（←）' }, '←');
    this.bNext = h('button', { onclick: () => this.go(this.k + 1), title: '下一步（→）' }, '→');
    this.chips = this.caps.map((li, i) => h('span', { class: 'chip', onclick: () => { this.stop(); this.go(i); } }, h('i', null, i + 1), li.dataset.t || ''));
    c.append(this.bPlay, this.bPrev, this.bNext, h('div', { class: 'chips' }, this.chips),
      h('button', { class: 'big', onclick: () => this.el.requestFullscreen?.(), title: '全屏查看' }, '全屏'));
    this.cap = h('div', { class: 'capbox' });
    this.stage.after(c, this.cap);
    this.el.tabIndex = 0;
    this.el.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') { this.stop(); this.go(this.k + 1); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { this.stop(); this.go(this.k - 1); e.preventDefault(); }
      if (e.key === ' ') { this.toggle(); e.preventDefault(); }
    });
  }
  toggle() { this.timer ? this.stop() : this.play(); }
  play() {
    if (this.k >= this.n - 1) this.go(0);
    this.bPlay.textContent = '❚❚ 暂停';
    const tick = () => {
      const d = +(this.caps[this.k].dataset.d || 1500);
      this.timer = setTimeout(() => { if (this.k < this.n - 1) { this.go(this.k + 1); tick(); } else this.stop(); }, d);
    };
    tick();
  }
  stop() { clearTimeout(this.timer); this.timer = null; this.bPlay.textContent = this.k >= this.n - 1 ? '↻ 重播' : '▶ 播放'; }
  go(k, first) {
    k = Math.max(0, Math.min(this.n - 1, k));
    const prev = this.k; this.k = k;
    for (const e of $$('[data-s]', this.stage)) {
      const [a, b] = e.dataset.s.split('-').map(Number), on = k >= a && (isNaN(b) || k <= b);
      e.classList.toggle('off', !on);
      e.classList.toggle('past', on && a < k);
      e.classList.toggle('cur', on && a === k);
    }
    for (const e of $$('[data-f]', this.stage)) e.classList.toggle('hl', e.dataset.f.split(',').map(Number).includes(k));
    this.chips.forEach((c, i) => { c.classList.toggle('on', i === k); c.classList.toggle('done', i < k); });
    this.bPrev.disabled = k === 0; this.bNext.disabled = k === this.n - 1;
    const li = this.caps[k];
    this.cap.innerHTML = `<div class="ct"><span>${k + 1} / ${this.n}</span>${li.dataset.t || ''}</div>` + li.innerHTML;
    this.hooks.fill?.(this.cap);
    this.hooks.step?.(k, prev, !!first);
    this.drawWires();
    if (!this.timer) this.bPlay.textContent = k >= this.n - 1 ? '↻ 重播' : '▶ 播放';
  }
  // 两个元素之间画连线：o.s 控制出现的步骤，o.from/o.to 取 'r','l','b','t' 边
  wire(a, b, o = {}) { this.wires.push({ a, b, o }); }
  drawWires() {
    const svg = this.svg, st = this.stage;
    svg.innerHTML = '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>';
    svg.setAttribute('width', st.scrollWidth); svg.setAttribute('height', st.scrollHeight);
    const R = st.getBoundingClientRect();
    for (const { a, b, o } of this.wires) {
      if (o.s != null) { const [x, y] = String(o.s).split('-').map(Number); if (this.k < x || (!isNaN(y) && this.k > y)) continue; }
      if (!a.isConnected || !b.isConnected || a.closest('.off') || b.closest('.off')) continue;
      const A = a.getBoundingClientRect(), B = b.getBoundingClientRect();
      const pt = (r, side) => {
        const x0 = r.left - R.left + st.scrollLeft, y0 = r.top - R.top + st.scrollTop;
        return side === 'l' ? [x0, y0 + r.height / 2] : side === 't' ? [x0 + r.width / 2, y0] : side === 'b' ? [x0 + r.width / 2, y0 + r.height] : [x0 + r.width, y0 + r.height / 2];
      };
      const fs = o.from || 'r', ts = o.to || 'l', p = pt(A, fs), q = pt(B, ts);
      const gap = 4, dir = s => s === 'r' ? [1, 0] : s === 'l' ? [-1, 0] : s === 'b' ? [0, 1] : [0, -1];
      const d1 = dir(fs), d2 = dir(ts);
      p[0] += d1[0] * gap; p[1] += d1[1] * gap; q[0] += d2[0] * gap; q[1] += d2[1] * gap;
      const L = Math.max(24, Math.hypot(q[0] - p[0], q[1] - p[1]) * .4);
      const path = document.createElementNS(svg.namespaceURI, 'path');
      path.setAttribute('d', `M${p[0]},${p[1]} C${p[0] + d1[0] * L},${p[1] + d1[1] * L} ${q[0] + d2[0] * L},${q[1] + d2[1] * L} ${q[0]},${q[1]}`);
      path.setAttribute('fill', 'none'); path.setAttribute('stroke', o.color || '#9aa3ab'); path.setAttribute('stroke-width', o.wd || 1.6);
      if (o.dash) path.setAttribute('stroke-dasharray', '4 4');
      if (!o.noarrow) path.setAttribute('marker-end', 'url(#ah)');
      svg.append(path);
      if (o.label) {
        const t = document.createElementNS(svg.namespaceURI, 'text');
        t.setAttribute('x', (p[0] + q[0]) / 2 + (o.lx || 0)); t.setAttribute('y', (p[1] + q[1]) / 2 - 6 + (o.ly || 0));
        t.setAttribute('text-anchor', 'middle'); t.setAttribute('font-size', '12'); t.setAttribute('fill', o.color || '#7b8590');
        t.textContent = o.label; svg.append(t);
      }
    }
  }
}

/* ========== 页面：目录高亮、移动端菜单 ========== */
function initPage() {
  for (const el of $$('figure.anim')) {
    try { el._fig = new Fig(el); }
    catch (err) { console.error(err); el.querySelector('.stage').append(h('pre', null, '图解加载失败：' + err.message)); }
  }
  const links = $$('aside.toc a[href^="#"]');
  const targets = links.map(a => $(a.getAttribute('href'))).filter(Boolean);
  const io = new IntersectionObserver(es => {
    for (const e of es) if (e.isIntersecting) {
      links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
    }
  }, { rootMargin: '-20% 0px -70% 0px' });
  targets.forEach(t => io.observe(t));
  $('.top .menu')?.addEventListener('click', () => $('aside.toc').classList.toggle('open'));
  $$('aside.toc a').forEach(a => a.addEventListener('click', () => $('aside.toc').classList.remove('open')));
  document.fonts?.ready.then(() => $$('figure.anim').forEach(f => f._fig?.drawWires()));
}
document.addEventListener('DOMContentLoaded', initPage);

/* ========== 反馈：每章标题行右侧「反馈本章」，打开预填好的 GitHub Issue（_src/site.json 填了 repo 才显示） ========== */
document.addEventListener('DOMContentLoaded', () => {
  // 只在线加载评论，避免把本机文件路径发给 giscus。首页两个入口共用同一条讨论。
  const comments = document.querySelector('.giscus-wrap template');
  if (comments && ['http:', 'https:'].includes(location.protocol)) {
    if (location.pathname.endsWith('/index.html')) {
      history.replaceState(history.state, '', './' + location.search + location.hash);
    }
    comments.replaceWith(document.importNode(comments.content, true));
  }
  const S = window.__SITE__ || {};
  if (!S.repo) return;
  const page = location.protocol.startsWith('http') ? location.href.split('#')[0] : document.title;
  const repo = S.repo.endsWith('/') ? S.repo.slice(0, -1) : S.repo;
  for (const sec of $$('section.ch')) {
    const hd = $('header .chno', sec), t = $('h3.title', sec);
    if (!hd || !t) continue;
    const [n, name] = (sec.dataset.toc || '|').split('|');
    const title = /^\d+$/.test(n) ? `[反馈] 第 ${n} 章 ${name || ''}` : `[反馈] 附录 ${n} ${name || ''}`;
    const body = `页面：${page}#${sec.id}\n章节：${t.textContent.trim()}\n\n哪里有问题（可以写图号和第几步）：\n\n`;
    const url = `${repo}/issues/new?template=feedback.md&title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`;
    hd.append(h('a', { class: 'fb', href: url, target: '_blank', rel: 'noopener' }, '反馈本章 ↗'));
  }
});
