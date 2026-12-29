/* ===== 图解公共组件 ===== */
const ND = k => DATA.n[k];
function seg(labels, onpick, init = 0) {
  const bs = labels.map((l, i) => h('button', { class: i === init ? 'on' : '', onclick: () => { bs.forEach((b, j) => b.classList.toggle('on', i === j)); onpick(i); } }, l));
  return h('span', { class: 'seg' }, bs);
}
function tokText(t) { return t == null ? '' : t.replace(/\n/g, '↵'); }
function tokEl(t, o = {}) {
  const sp = /^<\|.*\|>$/.test(t || '');
  return h('span', { class: 'tok' + (sp ? ' sp' : '') + (o.vis ? ' vis' : '') + (o.cls ? ' ' + o.cls : ''), title: o.title, ...(o.attrs || {}) }, tokText(t));
}
// 取张量某一行画成色条；scale 默认用整个张量的显示色阶，保证同一列各行可比
function S(key, r, o = {}) {
  const t = T(key);
  const v = t.sh.length === 1 ? t.a : row(key, r);
  return strip(v, Object.assign({ scale: t.ds, name: o.name || key }, o));
}
function vecNorm(v) { let s = 0; for (const x of v) s += x * x; return Math.sqrt(s); }
function pbars(top, n = 6, o = {}) {
  const g = h('div', { class: 'pbars' });
  const mx = top[0].p;
  top.slice(0, n).forEach((d, i) => g.append(
    h('span', { class: 'tk' }, tokText(d.t)),
    h('div', null, h('div', { class: 'bar', style: { width: Math.max(1, d.p / (o.max || mx) * 100) + '%', background: i === 0 ? 'var(--accent)' : '#c9b8b2' } })),
    h('span', { class: 'num' }, pct(d.p, d.p < .01 ? 2 : 1))));
  return g;
}
function at(s, f, ...kids) { return h('div', { 'data-s': s, ...(f != null ? { 'data-f': f } : {}) }, ...kids); }
function cell(s, f, ...kids) { return h('div', { class: 'cell', 'data-s': s, ...(f != null ? { 'data-f': f } : {}) }, ...kids); }
function mat(label, shape, w = 60, hgt = 60, extra) { return h('div', { class: 'mat', style: { width: w + 'px', height: hgt + 'px' } }, h('b', { html: label }), h('span', null, shape), extra); }
function arrow(t = '→') { return h('span', { class: 'op' }, t); }

/* ===== 立方体张量示意 =====
   正面 = 行 × 列（行通常是 token），往右上方的深度 = 第三维（头数、通道数）。
   o.w / o.hgt / o.d：正面宽、高与深度（像素，只表示大小关系，不按比例）
   o.fill：颜色；o.tex：正面贴图（DATA.img 的键或 dataURL）
   o.dims {w, h, d}：三条边上的维度标注
   o.mark [a, b]：被跟踪的行（0–1 的比例），画成粉色横带并延伸到侧面
   o.slices：深度方向分几层；o.hi：高亮其中第几层（0 = 最前）
   o.stack：从前到后每一层的 {fill, tex}，如照片的 R、G、B 三个通道 */
function cube(o = {}) {
  const NS = 'http://www.w3.org/2000/svg';
  const W = o.w || 72, H = o.hgt || 36, D = o.d ?? 6, dx = D * .8, dy = D * .6, dm = o.dims || {};
  const cw = 6.4;
  const tw = t => [...String(t)].reduce((a, c) => a + (c.charCodeAt(0) > 255 ? 12.5 : 7.4), 0);
  const mw = t => [...String(t)].reduce((a, c) => a + (c.charCodeAt(0) > 255 ? 11.5 : cw), 0);   // 等宽 11px 的维度标注
  const half = dm.w != null ? Math.max(0, (mw(dm.w) - W) / 2 + 2) : 0;                          // 底边标注比正面宽时，两边各留出一半
  const padL = Math.max(o.padL ?? (o.lrows ? 8 + Math.max(...o.lrows.map(tw)) : dm.h != null ? 8 + mw(dm.h) : 2), half), padT = o.padT ?? dy + 3, padB = o.padB ?? (dm.w != null ? 16 : 2);
  const padR = Math.max(dx + (dm.d != null ? 6 + mw(dm.d) : 2), half);
  const SW = Math.ceil(padL + W + padR), SH = Math.ceil(padT + H + padB), x0 = padL, y0 = padT;
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', SW); svg.setAttribute('height', SH); svg.setAttribute('viewBox', `0 0 ${SW} ${SH}`);
  svg.style.display = 'block'; svg.style.overflow = 'visible';
  // CSS 变量写进 style（属性里不一定生效）
  const add = (tag, a, txt) => { const e = document.createElementNS(NS, tag); for (const k in a) if (a[k] != null) { if (String(a[k]).startsWith('var(')) e.style.setProperty(k, a[k]); else e.setAttribute(k, a[k]); } if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const poly = (pts, a) => add('polygon', Object.assign({ points: pts.map(p => p.join(',')).join(' ') }, a));
  const fill = o.fill || '#9aa7b4';
  const front = (x, y, f, tex) => {
    if (tex) { add('image', { href: DATA.img[tex] || tex, x, y, width: W, height: H, preserveAspectRatio: 'none', style: 'image-rendering:pixelated' }); add('rect', { x, y, width: W, height: H, fill: 'none', stroke: '#0003', 'stroke-width': 1 }); }
    else add('rect', { x, y, width: W, height: H, fill: f, stroke: '#0002', 'stroke-width': 1 });
  };
  const faces = (x, y, ddx, ddy, f) => {
    const top = [[x, y], [x + ddx, y - ddy], [x + W + ddx, y - ddy], [x + W, y]], side = [[x + W, y], [x + W + ddx, y - ddy], [x + W + ddx, y + H - ddy], [x + W, y + H]];
    poly(top, { fill: f, stroke: '#0002' }); poly(top, { fill: '#fff', 'fill-opacity': .45 });
    poly(side, { fill: f, stroke: '#0002' }); poly(side, { fill: '#000', 'fill-opacity': .16 });
  };
  if (o.stack) {                                   // 一层层叠放的卡片，从最后一层画起
    const K = o.stack.length;
    for (let k = K - 1; k >= 0; k--) {
      const x = x0 + k * dx / K, y = y0 - k * dy / K, s = o.stack[k];
      faces(x, y, dx / K, dy / K, s.fill || fill); front(x, y, s.fill || fill, s.tex);
    }
  } else {
    faces(x0, y0, dx, dy, fill); front(x0, y0, fill, o.tex);
    const n = o.slices || 0;
    for (let k = 1; k < n; k++) {
      const ox = k / n * dx, oy = k / n * dy;
      add('line', { x1: x0 + ox, y1: y0 - oy, x2: x0 + W + ox, y2: y0 - oy, stroke: '#fff', 'stroke-opacity': .7, 'stroke-width': .8 });
      add('line', { x1: x0 + W + ox, y1: y0 - oy, x2: x0 + W + ox, y2: y0 + H - oy, stroke: '#fff', 'stroke-opacity': .5, 'stroke-width': .8 });
    }
    if (o.hi != null && n) {                       // 高亮一层：顶面和侧面上的那一条
      const a = o.hi / n, b = (o.hi + 1) / n, st = { fill: 'var(--track)', 'fill-opacity': .55, stroke: 'var(--track)', 'stroke-width': 1.2 };
      poly([[x0 + a * dx, y0 - a * dy], [x0 + b * dx, y0 - b * dy], [x0 + W + b * dx, y0 - b * dy], [x0 + W + a * dx, y0 - a * dy]], st);
      poly([[x0 + W + a * dx, y0 - a * dy], [x0 + W + b * dx, y0 - b * dy], [x0 + W + b * dx, y0 + H - b * dy], [x0 + W + a * dx, y0 + H - a * dy]], st);
    }
  }
  if (o.rows) {                                    // 正面逐行写数：o.rows = [{t, fill, dark, b}]
    const n = o.rows.length, rh = H / n;
    o.rows.forEach((r, i) => {
      const y = y0 + i * rh;
      if (r.fill) add('rect', { x: x0, y, width: W, height: rh, fill: r.fill });
      if (i) add('line', { x1: x0, y1: y, x2: x0 + W, y2: y, stroke: '#ffffff', 'stroke-opacity': .8, 'stroke-width': 1 });
      if (r.t != null) add('text', { x: x0 + W / 2, y: y + rh / 2 + 4, 'text-anchor': 'middle', 'font-family': 'Cascadia Code,Consolas,monospace', 'font-size': 11, 'font-weight': r.b ? 700 : 400, fill: r.dark ? '#fff' : '#222' }, r.t);
    });
    add('rect', { x: x0, y: y0, width: W, height: H, fill: 'none', stroke: '#0003', 'stroke-width': 1 });
  }
  if (o.lrows) o.lrows.forEach((t, i, A) => add('text', { x: x0 - 6, y: y0 + (i + .5) * H / A.length + 4, 'text-anchor': 'end', 'font-size': 12.5, fill: '#333' }, t));
  if (o.ticks) for (const [f, col] of o.ticks) {   // 细刻度线：如嵌入表里被取走的那几行
    const y = y0 + f * H;
    add('line', { x1: x0 - 3, y1: y, x2: x0 + W, y2: y, stroke: col || 'var(--text)', 'stroke-width': 1.6 });
    add('line', { x1: x0 + W, y1: y, x2: x0 + W + dx, y2: y - dy, stroke: col || 'var(--text)', 'stroke-width': 1.2 });
  }
  if (o.mark) {                                    // 被跟踪的行
    const [a, b] = o.mark, ya = y0 + a * H, yb = y0 + Math.max(b * H, a * H + 2);
    add('rect', { x: x0, y: ya, width: W, height: yb - ya, fill: 'var(--track)', 'fill-opacity': .3, stroke: 'var(--track)', 'stroke-width': 1.4 });
    poly([[x0 + W, ya], [x0 + W + dx, ya - dy], [x0 + W + dx, yb - dy], [x0 + W, yb]], { fill: 'var(--track)', 'fill-opacity': .3, stroke: 'var(--track)', 'stroke-width': 1 });
  }
  const T_ = { 'font-family': 'Cascadia Code,Consolas,monospace', 'font-size': 11, fill: '#5b6670' };
  if (dm.h != null) add('text', Object.assign({ x: x0 - 5, y: y0 + H / 2 + 4, 'text-anchor': 'end' }, T_), dm.h);
  if (dm.w != null) add('text', Object.assign({ x: x0 + W / 2, y: y0 + H + 13, 'text-anchor': 'middle' }, T_), dm.w);
  if (dm.d != null) add('text', Object.assign({ x: x0 + W + dx + 4, y: y0 - dy + 9 }, T_), dm.d);
  if (o.title) svg.append(Object.assign(document.createElementNS(NS, 'title'), { textContent: o.title }));
  return svg;
}
// 带名字的立方体：名字在上，可选的小注在下
function cubeItem(name, opts, note, attrs = {}) {
  return h('div', Object.assign({ class: 'citem' }, attrs), h('div', { class: 'cn', html: name }), cube(opts), note ? h('div', { class: 'cnote', html: note }) : null);
}
// 带运算名的箭头
function opArrow(label, attrs = {}) {
  return h('div', Object.assign({ class: 'oparrow' }, attrs), h('span', { html: label || '' }), h('i'));
}
// 把真实矩阵等距抽样成小贴图（不做平均，避免数值被抹平）
function texURL(m, R, C, o = {}) {
  const r = Math.min(R, o.maxR || 32), c = Math.min(C, o.maxC || 96);
  const cv = document.createElement('canvas'); cv.width = c; cv.height = r;
  const g = cv.getContext('2d'), im = g.createImageData(c, r), s = o.scale || qscale(m);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
    const k = Math.floor(i * R / r) * C + Math.floor(j * C / c), col = o.rgb ? o.rgb(m[k], k % C) : div(m[k], s);
    im.data.set([col[0], col[1], col[2], 255], (i * c + j) * 4);
  }
  g.putImageData(im, 0, 0);
  return cv.toDataURL();
}

// 一个向量画成长方体：正面一行贴真实数值的颜色（红正蓝负），有厚度，维度标在下边。
// 只示意形状，宽度不随维度线性增长（最宽 150px），避免「完整张量太大」
function vslab(vec, o = {}) {
  const n = vec.length, w = Math.min(o.w || 110, 150);
  return cube(Object.assign({ w, hgt: o.hgt || 16, d: o.d ?? 10, tex: texURL(vec, 1, n, { maxC: o.maxC || 64, scale: o.scale, rgb: o.rgb }), dims: { w: o.dimw || String(n) } }, o.cube || {}));
}
// 按色带生成贴图：bands = [[起, 止, 颜色]]，总行数 L
function texBands(bands, L, cols = 8) {
  const cv = document.createElement('canvas'); cv.width = cols; cv.height = L;
  const g = cv.getContext('2d');
  for (const [a, b, c] of bands) { g.fillStyle = c; g.fillRect(0, a, cols, b - a); }
  return cv.toDataURL();
}
// 异步把照片的一块裁成贴图，贴到立方体正面
function cropInto(svg, src, x, y, w, hh) {
  const im = new Image();
  im.onload = () => {
    const cv = document.createElement('canvas'); cv.width = w; cv.height = hh;
    cv.getContext('2d').drawImage(im, x, y, w, hh, 0, 0, w, hh);
    const e = svg.querySelector('image'); if (e) e.setAttribute('href', cv.toDataURL());
  };
  im.src = DATA.img[src] || src;
  return svg;
}

/* ===== 网络模块 =====
   kind：lin 权重矩阵 · norm 归一化 · attn 注意力 · mlp 前馈 · enc 视觉编码器 · llm 语言模型 · emb 查表 · op 简单运算
   stack：画成几层叠放，表示同样的层重复多次 */
// 数据流图里的网络方块按名字自动链接到附录「组件图鉴」对应的一节（components.html#cp-…）
const COMP_LINKS = [
  [/在线|dit|vae|策略|奖励|价值|参考模型|路由|草稿|目标模型|主模型|mtp|子层|反归一化/i, null],
  [/^第 .*层$/, 'cp-resid', '一层的结构与残差'],
  [/切块|patch/i, 'cp-patch', '切块嵌入'],
  [/merger|连接器|projector/i, 'cp-merger', '连接器'],
  [/交叉注意力|cross/i, 'cp-cross', '交叉注意力'],
  [/vit|siglip|视觉编码器|图像编码器|dinov2/i, 'cp-vit', 'ViT 视觉编码器'],
  [/rmsnorm|layernorm|归一化|norm/i, 'cp-norm', '归一化'],
  [/rope/i, 'cp-rope', '位置编码 RoPE'],
  [/注意力|attention|attn|w<sub>[qkvo]<\/sub>/i, 'cp-attn', '自注意力'],
  [/swiglu|mlp|前馈|ffn|silu|w<sub>(gate|up|down)/i, 'cp-mlp', '前馈层'],
  [/嵌入|embedding|查表/i, 'cp-embed', '词嵌入'],
  [/× ?e<sup>t|lm head/i, 'cp-head', '输出头'],
  [/softmax/i, 'cp-head', '输出头与 softmax'],
  [/分词|tokenizer/i, 'cp-token', '分词器'],
];
// 只按方块的名字匹配（小字说明里常提到别的组件，容易误链）；Qwen-VL 的「交叉注意力」连接器靠小字里的「可学习查询」识别
function compOf(name, sub) {
  const s = (name || '').trim();
  if (/可学习查询/.test(sub || '')) return ['cp-merger', '连接器'];
  for (const [re, id, t] of COMP_LINKS) if (re.test(s)) return id ? [id, t] : null;
  return null;
}
function net(name, sub, o = {}) {
  const cp = o.nolink ? null : compOf(name, sub), a = Object.assign({}, o.attrs || {});
  if (cp) { a['data-comp'] = cp[0]; if (!a.title && !o.title) a.title = `点击查看组件说明：${cp[1]}`; }
  return h('div', Object.assign({ class: `net k-${o.kind || 'lin'}${o.stack ? ' stk' : ''}${cp ? ' golink' : ''}`, title: o.title }, a),
    h('b', { html: name }), sub ? h('span', { html: sub }) : null);
}
if (!window.__compClick) {
  window.__compClick = true;
  document.addEventListener('click', e => {
    const n = e.target.closest && e.target.closest('.net[data-comp]');
    if (!n) return;
    const here = /components\.html$/.test(location.pathname);
    location.href = (here ? '' : 'components.html') + '#' + n.dataset.comp;
  });
}
function car() { return h('i', { class: 'car' }); }
// 箭头 → 网络 → 箭头，作为一个整体出现
function link(name, sub, o = {}) {
  return h('div', Object.assign({ class: 'clink' }, o.attrs || {}), car(), net(name, sub, o), car());
}

/* ===== 通用：带数的立方体、折线图、竖向色带 ===== */
// 概率向量画成立方体：每行一个候选，正面写概率
function probCube(t, p, o = {}) {
  return cube(Object.assign({ w: o.w || 58, hgt: t.length * (o.rh || 15), d: o.d ?? 12, lrows: o.nolab ? null : t, padL: o.nolab ? 2 : undefined,
    rows: p.map((x, i) => ({ t: pct(x, 1), fill: css(seqc(Math.sqrt(x) * .85)), dark: x > .2, b: o.hi === i })) }, o.cube || {}));
}
// 数值向量：红正蓝负，正面写数
function numCube(v, o = {}) {
  const s = o.scale || Math.max(1e-9, ...v.map(Math.abs));
  return cube(Object.assign({ w: o.w || 50, hgt: v.length * (o.rh || 15), d: o.d ?? 10, lrows: o.lrows,
    rows: v.map(x => ({ t: o.f ? o.f(x) : fmt(x, o.dp ?? 3), fill: css(div(x, s)), dark: Math.abs(x) / s > .7 })) }, o.cube || {}));
}
// token 列：每行一个回答
function tokCube(toks, o = {}) {
  return cube(Object.assign({ w: o.w || 44, hgt: toks.length * (o.rh || 15), d: o.d ?? 10, lrows: o.lrows,
    rows: toks.map(t => ({ t, fill: o.fill || '#e6eefa' })) }, o.cube || {}));
}
// 简单折线图
function lineChart(o) {
  const NS = 'http://www.w3.org/2000/svg', W = o.w || 520, H = o.h || 190, L = 44, Rp = o.rr || 44, T0 = 12, B = 30;
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const n = o.n, X = i => L + i / (n - 1) * (W - L - Rp), Y = (v, s) => T0 + (1 - (v - s.lo) / (s.hi - s.lo)) * (H - T0 - B);
  add('line', { x1: L, y1: H - B, x2: W - Rp, y2: H - B, stroke: '#9aa3ab' });
  for (const s of o.series) {
    if (s.axis !== false) {
      const right = s.axis === 'r', x = right ? W - Rp : L;
      add('line', { x1: x, y1: T0, x2: x, y2: H - B, stroke: s.color, 'stroke-opacity': .5 });
      for (const v of s.ticks || [s.lo, s.hi]) add('text', { x: right ? x + 4 : x - 4, y: Y(v, s) + 4, 'text-anchor': right ? 'start' : 'end', 'font-size': 11, fill: s.color }, s.tf ? s.tf(v) : v);
    }
    add('polyline', { points: s.y.map((v, i) => `${X(i)},${Y(v, s)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dash || '' });
    if (s.label) add('text', { x: X(s.lx ?? n - 1) + (s.ldx || 0), y: Y(s.y[s.lx ?? n - 1], s) - 7 + (s.ldy || 0), 'text-anchor': 'end', 'font-size': 12, 'font-weight': 600, fill: s.color }, s.label);
    for (const i of s.dots || []) add('circle', { cx: X(i), cy: Y(s.y[i], s), r: 3.5, fill: '#fff', stroke: s.color, 'stroke-width': 1.6 });
  }
  for (let i = 0; i < n; i += o.xstep || 5) add('text', { x: X(i), y: H - B + 15, 'text-anchor': 'middle', 'font-size': 11, fill: '#7b8590' }, o.xf ? o.xf(i) : i);
  for (const [i, t] of o.xmarks || []) { add('line', { x1: X(i), y1: T0, x2: X(i), y2: H - B, stroke: '#d6336c', 'stroke-dasharray': '3 3' }); add('text', { x: X(i) - 4, y: T0 + 12, 'text-anchor': 'end', 'font-size': 11.5, fill: '#d6336c' }, t); }
  if (o.xlabel) add('text', { x: (L + W - Rp) / 2, y: H - 2, 'text-anchor': 'middle', 'font-size': 12, fill: '#5b6670' }, o.xlabel);
  return svg;
}

function texVBands(segs, total, H = 4) {
  const W = 400, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const g = cv.getContext('2d'); let x = 0;
  for (const [n, c] of segs) { g.fillStyle = c; g.fillRect(Math.round(x / total * W), 0, Math.ceil(n / total * W), H); x += n; }
  return cv.toDataURL();
}

/* ===== 训练曲线诊断 =====
   每一步是一种情形：第 0 步是正常曲线，其余是常见异常（异常时用灰色虚线叠出正常曲线作对比）。
   曲线按各现象的典型形态合成，只作示意。 */
const CG = {
  rng(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; },
  xs: n => [...Array(n).keys()],
  // 平滑后的高斯噪声
  noise(n, s, seed, k = .5) { const r = CG.rng(seed); let e = 0; return Array.from({ length: n }, () => { const g = Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); e = k * e + (1 - k) * g; return e * s / Math.sqrt((1 - k) / (1 + k)); }); },
  f: (n, fn) => Array.from({ length: n }, (_, t) => fn(t)),
  add: (...A) => A[0].map((_, i) => A.reduce((s, a) => s + (typeof a === 'number' ? a : a[i]), 0)),
  clip: (a, lo, hi) => a.map(v => v == null ? v : Math.max(lo, Math.min(hi, v))),
  cut: (a, at) => a.map((v, i) => i > at ? null : v),
};
function cPlot(o) {
  const lastX = String((t => o.xtf ? o.xtf(t) : t)((o.xt || o.xr).slice(-1)[0]));                 // 最右的横轴刻度居中写在端点上，长了就多留右边距
  const NS = 'http://www.w3.org/2000/svg', W = o.w || 240, H = o.h || 150, L = o.padL || 40, R = Math.max(10, lastX.length * 3 + 1), T = 10, B = 24;
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const [x0, x1] = o.xr, [y0, y1] = o.yr, X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (1 - (Math.max(y0, Math.min(y1, y)) - y0) / (y1 - y0)) * (H - T - B);
  add('line', { x1: L, y1: H - B, x2: W - R, y2: H - B, stroke: '#9aa3ab' }); add('line', { x1: L, y1: T, x2: L, y2: H - B, stroke: '#9aa3ab' });
  for (const v of o.yt || [y0, y1]) add('text', { x: L - 4, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: '#7b8590' }, o.ytf ? o.ytf(v) : v);
  for (const v of o.xt || [x0, x1]) add('text', { x: X(v), y: H - B + 13, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#7b8590' }, o.xtf ? o.xtf(v) : v);
  for (const [y, t] of o.hl || []) { add('line', { x1: L, y1: Y(y), x2: W - R, y2: Y(y), stroke: '#d6336c', 'stroke-dasharray': '3 3' }); if (t) add('text', { x: W - R - 2, y: Y(y) - 3, 'text-anchor': 'end', 'font-size': 10, fill: '#d6336c' }, t); }
  for (const [x, t] of o.vl || []) { add('line', { x1: X(x), y1: T, x2: X(x), y2: H - B, stroke: '#9aa3ab', 'stroke-dasharray': '2 3' }); if (t) add('text', { x: X(x) + 3, y: T + 9, 'font-size': 10, fill: '#7b8590' }, t); }
  for (const s of o.series || []) {
    let d = '', pen = false;
    s.y.forEach((v, i) => { if (v == null || !isFinite(v)) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i) + ',' + Y(v) + ' '; pen = true; });
    add('path', { d, fill: 'none', stroke: s.c, 'stroke-width': s.w || 1.8, 'stroke-dasharray': s.dash || '', 'stroke-linejoin': 'round' });
    if (s.label) { let i = s.lx ?? s.y.length - 1; while (i > 0 && s.y[i] == null) i--; add('text', { x: X(i) + (s.ldx || -2), y: Y(s.y[i]) + (s.ldy || -5), 'text-anchor': 'end', 'font-size': 10.5, 'font-weight': 600, fill: s.c }, s.label); }
  }
  for (const [x, y, t, c] of o.marks || []) { add('circle', { cx: X(x), cy: Y(y), r: 3.5, fill: '#fff', stroke: c || '#d6336c', 'stroke-width': 1.6 }); if (t) add('text', { x: X(x) + (x > (x0 + x1) / 2 ? -6 : 6), y: Y(y) - 6, 'text-anchor': x > (x0 + x1) / 2 ? 'end' : 'start', 'font-size': 10.5, 'font-weight': 600, fill: c || '#d6336c' }, t); }
  return svg;
}
// D = { N, xl, panels: [{t, lo, hi, ticks, f, hl}], cases: [{curves: {面板序号: [{y, c, label}]}, yr: {面板序号: [lo, hi]}, marks: {面板序号: [[x, y, 文字]]}, vl, nobase, sym, cause, fix}] }
function diagFig(st, fig, D) {
  const box = h('div');
  const draw = k => {
    const C = D.cases[k], B0 = D.cases[0];
    box.innerHTML = '';
    const panels = D.panels.map((p, j) => {
      const yr = (C.yr && C.yr[j]) || [p.lo, p.hi], series = [];
      if (k && !C.nobase && B0.curves[j]) series.push(...B0.curves[j].map(s => ({ y: s.y, c: '#c9c9c9', dash: '4 3', w: 1.4 })));
      series.push(...(C.curves[j] || []));
      return h('div', { class: 'vstack', style: { gap: '2px' } }, h('span', { class: 'lbl', html: p.t }),
        cPlot({ w: D.pw || 236, h: D.ph || 150, xr: [0, D.N - 1], yr, yt: (C.yt && C.yt[j]) || p.ticks, ytf: p.f, xt: [0, Math.round((D.N - 1) / 2), D.N - 1], xtf: D.xtf,
          series, hl: p.hl, vl: C.vl || D.vl, marks: (C.marks && C.marks[j]) || [] }));
    });
    const labs = k ? ['现象', '可能的原因', '怎么办'] : ['正常时长什么样', '为什么是这样', '重点盯什么'];
    box.append(h('div', { class: 'calc', style: { gap: '14px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, ...panels),
      h('div', { class: 'diag' + (k ? ' bad' : '') }, ...[C.sym, C.cause, C.fix].map((s, i) => h('div', null, h('b', null, labs[i]), h('span', { html: s })))));
  };
  draw(0);
  if (D.note) st.append(h('div', { class: 'note', style: { marginBottom: '8px' }, html: D.note }));
  st.append(box);
  return { step: k => draw(k) };
}
