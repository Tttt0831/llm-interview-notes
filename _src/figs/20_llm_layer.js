/* 图 2.1　一层 Transformer：张量用立方体示意（正面 = token × 维度，深度 = 头），粉带是「“」这一行 */
FIG.layerFlow = (st, fig) => {
  const P = 'llm.cat.L.', n = ND('llm.cat'), N7 = n.n, mk = [(N7 - 1) / N7, 1];
  const nv = k => vecNorm(T(P + k).a), f1 = x => fmt(x, 1);
  const C = { res: '#93a5b8', q: 'var(--q)', k: 'var(--k)', v: 'var(--v)', att: '#b5654f', mlp: '#c49a5a' };
  const D7 = '7', R = (o) => Object.assign({ hgt: 30, mark: mk }, o);
  const item = (s, f, name, o, note) => cubeItem(name, o, note, { 'data-s': s, ...(f != null ? { 'data-f': f } : {}) });
  const lk = (s, name, sub, kind, f) => link(name, sub, { kind, attrs: { 'data-s': s, ...(f != null ? { 'data-f': f } : {}) } });
  const rowL = (t) => h('div', { class: 'lbl', style: { width: '52px', flex: 'none' } }, t);
  const frow = (...kids) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, ...kids);
  // 第 1 行：归一化与投影
  const r1 = frow(rowL('投影'),
    item(0, null, 'h<sub>20</sub>', R({ w: 52, fill: C.res, dims: { h: D7, w: '2048' } })),
    lk(0, 'RMSNorm', '', 'norm'),
    item(0, 0, 'x̂', R({ w: 52, fill: C.res, dims: { h: D7, w: '2048' } })),
    lk(1, 'W<sub>Q</sub>  W<sub>K</sub>  W<sub>V</sub>', '2048 → 2048 · 1024 · 1024', 'lin'),
    h('div', { class: 'cflow', 'data-s': 1, 'data-f': '1', style: { gap: '2px', flexWrap: 'nowrap' } },
      cubeItem('Q', R({ w: 26, d: 22, slices: 16, hi: 13, fill: C.q, dims: { h: D7, w: '128', d: '16' } }), '16 头'),
      cubeItem('K', R({ w: 26, d: 12, slices: 8, hi: 6, fill: C.k, dims: { w: '128', d: '8' } }), '8 组'),
      cubeItem('V', R({ w: 26, d: 12, slices: 8, hi: 6, fill: C.v, dims: { w: '128', d: '8' } }), '8 组')));
  // 第 2 行：注意力
  const r2 = frow(rowL('注意力'),
    lk(2, 'QK-Norm · RoPE', '只作用于 Q、K，形状不变', 'norm', '2'),
    lk(3, 'Attention', 'softmax(QK<sup>T</sup>/√d)', 'attn'),
    item(3, 3, 'A', R({ w: 30, d: 22, slices: 16, hi: 13, fill: C.att, dims: { h: D7, w: D7, d: '16' } }), '每头一张 7×7'),
    lk(3, 'A · V', '', 'op'),
    item(3, 3, 'Z', R({ w: 26, d: 22, slices: 16, hi: 13, fill: C.att, dims: { h: D7, w: '128', d: '16' } })));
  // 第 3 行：拼接、投影、残差
  const r3 = frow(rowL('合并'),
    lk(4, '拼接', '16 × 128 → 2048', 'op'),
    item(4, null, 'concat(Z)', R({ w: 52, fill: C.att, dims: { h: D7, w: '2048' } })),
    lk(4, 'W<sub>O</sub>', '2048×2048', 'lin'),
    item(4, 4, 'o', R({ w: 52, fill: C.att, dims: { h: D7, w: '2048' } })),
    lk(5, '⊕ 残差', '+ h<sub>20</sub>', 'op'),
    item(5, 5, 'h′ = h<sub>20</sub> + o', R({ w: 52, fill: C.res, dims: { h: D7, w: '2048' } })));
  // 第 4 行：MLP
  const r4 = frow(rowL('MLP'),
    lk(6, 'RMSNorm', '', 'norm'),
    h('div', { class: 'cflow', 'data-s': 6, 'data-f': '6', style: { gap: '0', flexWrap: 'nowrap' } },
      net('W<sub>gate</sub>  W<sub>up</sub>', '2048 → 6144', { kind: 'lin' }), car(),
      cubeItem('gate、up', R({ w: 64, d: 12, stack: [{ fill: C.mlp }, { fill: '#d9b47a' }], dims: { h: D7, w: '6144', d: '2' } })), car(),
      net('SiLU(gate) ⊙ up', '逐元素', { kind: 'mlp' }), car(),
      cubeItem('门控后', R({ w: 64, fill: C.mlp, dims: { w: '6144' } })), car(),
      net('W<sub>down</sub>', '6144 → 2048', { kind: 'lin' }), car(),
      cubeItem('d', R({ w: 44, fill: C.mlp, dims: { w: '2048' } }))),
    lk(7, '⊕ 残差', '+ h′', 'op'),
    item(7, 7, 'h<sub>21</sub>', R({ w: 44, fill: C.res, dims: { w: '2048' } })));
  // 下方：每一步「“」这一行的真实数值
  const qh = T(P + 'qraw').a.subarray(13 * 128, 14 * 128), qn = row('llm.cat.qn', N7 - 1);
  const attn20 = T('llm.cat.attnlast').a.subarray(20 * 16 * N7, 21 * 16 * N7);
  const heat = h('div', { style: { display: 'grid', gridTemplateColumns: `40px repeat(16, 20px)`, gap: '2px', fontSize: '10.5px', alignItems: 'center' } });
  heat.append(h('span'), ...Array.from({ length: 16 }, (_, hd) => h('span', { style: { textAlign: 'center', color: hd === 13 ? 'var(--track)' : 'var(--dim)', fontWeight: hd === 13 ? 700 : 400 } }, hd)));
  for (let j = 0; j < N7; j++) {
    heat.append(h('span', { style: { textAlign: 'right', paddingRight: '3px', color: j === n.subj ? 'var(--track)' : 'var(--sub)' } }, tokText(n.toks[j])));
    for (let hd = 0; hd < 16; hd++) { const a = attn20[hd * N7 + j]; heat.append(h('span', { title: `头 ${hd} → 「${n.toks[j]}」 ${pct(a)}`, style: { height: '11px', borderRadius: '2px', background: css(seqc(a)), outline: hd === 13 && j === n.subj ? '2px solid var(--track)' : '' } })); }
  }
  const act = T(P + 'act').a; let small = 0; const am = qscale(act, 1); for (const x of act) if (Math.abs(x) < .02 * am) small++;
  const num = (k, ...kids) => at(`${k}-${k}`, null, h('div', { class: 'cnum' }, ...kids));
  const ins = h('div', { class: 'insets' },
    num(0, `「“」这一行：‖h₂₀‖ = ${f1(nv('x'))} → RMSNorm 后 ‖x̂‖ = ${f1(nv('xn'))}。除以均方根再乘 γ，只调大小。`),
    num(1, 'Q：x̂ × W_Q [2048×2048] = 2048 维，切成 16 个 128 维的头。K、V：x̂ × [2048×1024] = 1024 维，只有 8 组。第 13 头和第 12 头共用第 6 组 k、v。'),
    num(2, `第 13 头的 q：投影后 ‖q‖ = ${f1(vecNorm(qh))} → QK-Norm 后 ${f1(vecNorm(qn))} → RoPE 后仍是 ${f1(vecNorm(qn))}（旋转不改变长度）。`),
    num(3, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '18px' } }, heat,
      h('div', { style: { maxWidth: '380px' } }, `「“」这一行在 16 个头里的注意力（每列一个头，列和为 1）。第 13 头把 ${pct(n.w[n.subj])} 给了「猫」；多数头停在第一个 token「一只」上。`))),
    num(4, `16 个 128 维的 z 拼回 2048 维，乘 W_O [2048×2048]：‖o‖ = ${f1(nv('o'))}。`),
    num(5, `‖h₂₀‖ = ${f1(nv('x'))} → ‖h₂₀ + o‖ = ${f1(nv('h1'))}。注意力只算出一个增量。`),
    num(6, `gate、up 各 6144 维（2048 的 3 倍）。SiLU(gate) 当开关，逐元素乘 up：6144 维里有 ${pct(small / act.length, 0)} 被压到接近 0。再乘 W_down 回到 2048 维，‖d‖ = ${f1(nv('d'))}。`),
    num(7, `‖h₂₁‖ = ${f1(nv('h'))}，这就是第 21 层的输入。28 层结构完全相同，参数各不相同。`));
  st.append(h('div', { class: 'vstack', style: { gap: '6px' } }, r1, r2, r3, r4), ins);
};

/* 图 2.2　逻辑透镜：每层结束时直接接输出层，看答案在哪一层出现 */
FIG.logitLens = (st, fig) => {
  let v = 'cat';
  const box = h('div');
  st.append(h('div', { class: 'fhead' }, seg(['一只小猫', '一只小狗'], i => { v = i ? 'dog' : 'cat'; draw(); })), box);
  function draw() {
    box.innerHTML = '';
    const n = ND('llm.' + v), ans = n.top[0].t;
    const W = 1000, H = 230, x0 = 40, y0 = 20, bw = (W - x0) / 29;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H + 84}`); svg.style.width = '100%'; svg.style.maxWidth = W + 'px';
    const add = (tag, a, txt) => { const e = document.createElementNS(svg.namespaceURI, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    add('line', { x1: x0, y1: y0 + H, x2: W, y2: y0 + H, stroke: '#999' });
    [0, .5, 1].forEach(t => { add('line', { x1: x0, y1: y0 + H - t * H, x2: W, y2: y0 + H - t * H, stroke: '#eee' }); add('text', { x: x0 - 6, y: y0 + H - t * H + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#888' }, t * 100 + '%'); });
    n.lens.forEach((l, i) => {
      const x = x0 + i * bw + 3, top = l.top[0], isAns = top.t === ans;
      add('rect', { x, y: y0 + H - top.p * H, width: bw - 6, height: top.p * H, fill: isAns ? '#8a2b1f' : '#cfc6bd', rx: 2 }).append(Object.assign(document.createElementNS(svg.namespaceURI, 'title'), { textContent: `第 ${i} 层后 top-1「${top.t}」${pct(top.p)}；「${ans}」${pct(l.pa, 2)}` }));
      add('text', { x: x + (bw - 6) / 2, y: y0 + H + 16, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#666' }, i);
      const lab = add('text', { x: x + (bw - 6) / 2, y: y0 + H + 34, 'text-anchor': 'middle', 'font-size': 12, fill: isAns ? '#8a2b1f' : '#444', 'font-weight': isAns ? 700 : 400 }, tokText(top.t).slice(0, 3));
      if (i === 21) add('line', { x1: x - 3, y1: y0 - 6, x2: x - 3, y2: y0 + H + 40, stroke: '#d6336c', 'stroke-dasharray': '4 3' });
    });
    add('text', { x: x0 + 21 * bw + 4, y: y0 + 4, 'font-size': 12, fill: '#d6336c' }, '第 20 层读完主语之后');
    add('text', { x: x0, y: y0 + H + 58, 'font-size': 12, fill: '#888' }, '横轴：经过第几层（0 = 只查了嵌入表）　柱高：该层 top-1 的概率　下方：该层 top-1 的 token');
    box.append(svg);
  }
  draw();
};

/* 图 2.3　RoPE：把同一对 q、k 拉开不同距离，点积怎么变 */
FIG.rope = (st, fig) => {
  const n = ND('llm.cat'), freq = ND('llm.meta').inv_freq, last = n.n - 1, sj = n.subj;
  const q = n.qn_last ? Float32Array.from(n.qn_last) : row('llm.cat.qn', last), k = n.kn_subj ? Float32Array.from(n.kn_subj) : row('llm.cat.kn', sj);
  const rot = (x, p) => { const y = new Float32Array(128); for (let i = 0; i < 64; i++) { const a = p * freq[i], c = Math.cos(a), s = Math.sin(a); y[i] = x[i] * c - x[i + 64] * s; y[i + 64] = x[i + 64] * c + x[i] * s; } return y; };
  const dot = (a, b) => { let s = 0; for (let i = 0; i < 128; i++) s += a[i] * b[i]; return s; };
  const score = d => dot(rot(q, last), rot(k, last - d)) / Math.sqrt(128);
  const raw = dot(q, k) / Math.sqrt(128);
  const D = 256, W = 700, H = 200;
  const pts = []; for (let d = 0; d <= D; d++) pts.push(score(d));
  const lo = Math.min(...pts, raw) - 1, hi = Math.max(...pts, raw) + 1;
  const X = d => 40 + d / D * (W - 50), Y = s => 10 + (hi - s) / (hi - lo) * H;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H + 40}`); svg.style.width = '100%'; svg.style.maxWidth = W + 'px';
  const add = (tag, a, txt) => { const e = document.createElementNS(svg.namespaceURI, tag); for (const kk in a) e.setAttribute(kk, a[kk]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  add('line', { x1: 40, y1: Y(raw), x2: W - 10, y2: Y(raw), stroke: '#9aa3ab', 'stroke-dasharray': '5 4' });
  add('text', { x: W - 10, y: Y(raw) - 5, 'text-anchor': 'end', 'font-size': 11, fill: '#7b8590' }, `不加位置时恒为 ${fmt(raw, 2)}`);
  add('path', { d: 'M' + pts.map((s, d) => X(d) + ',' + Y(s)).join('L'), fill: 'none', stroke: '#8a2b1f', 'stroke-width': 1.6 });
  for (let d = 0; d <= D; d += 32) add('text', { x: X(d), y: H + 30, 'text-anchor': 'middle', 'font-size': 11, fill: '#888' }, d);
  const dotEl = add('circle', { r: 5, fill: '#d6336c' });
  const lab = add('text', { 'font-size': 12, fill: '#d6336c' });
  const dials = h('div', { class: 'calc', style: { gap: '18px' } });
  const pairs = [0, 8, 20, 40, 63];
  const dialEls = pairs.map(i => {
    const c = h('canvas', { width: 64, height: 64, style: { width: '64px', height: '64px' } });
    dials.append(h('div', { class: 'vstack', style: { alignItems: 'center' } }, c, h('span', { class: 'note' }, `第 ${i} 对`), h('span', { class: 'num', style: { fontSize: '11px' } }, `周期 ${(2 * Math.PI / freq[i]) < 1000 ? fmt(2 * Math.PI / freq[i], 1) : Math.round(2 * Math.PI / freq[i]).toLocaleString()}`)));
    return c;
  });
  const out = h('span', { class: 'big-eq' });
  const sl = h('input', { type: 'range', min: 0, max: D, value: last - sj, style: { width: '320px' } });
  function upd() {
    const d = +sl.value, s = score(d);
    dotEl.setAttribute('cx', X(d)); dotEl.setAttribute('cy', Y(s)); lab.setAttribute('x', X(d) + 8); lab.setAttribute('y', Y(s) - 8); lab.textContent = `距离 ${d}`;
    out.textContent = `「“」与「猫」相距 ${d} 个位置：分数 = ${fmt(s, 2)}`;
    dialEls.forEach((c, j) => {
      const g = c.getContext('2d'), a = d * freq[pairs[j]];
      g.clearRect(0, 0, 64, 64); g.strokeStyle = '#ccc'; g.beginPath(); g.arc(32, 32, 26, 0, 7); g.stroke();
      g.strokeStyle = '#8a2b1f'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(32, 32); g.lineTo(32 + 26 * Math.cos(-a), 32 + 26 * Math.sin(-a)); g.stroke();
    });
  }
  sl.addEventListener('input', upd);
  st.append(h('div', { class: 'calc', style: { marginBottom: '8px' } }, h('span', { class: 'lbl' }, '拖动改变两者的距离'), sl, out), svg,
    h('div', { class: 'lbl', style: { margin: '10px 0 6px' } }, '128 维被分成 64 对，每对按自己的频率旋转（下图为距离对应的转角）'), dials);
  upd();
};

/* 图 2.4　注意力汇：每层有多少注意力停在第一个 token 上 */
FIG.sink = (st) => {
  const n = ND('llm.cat'), A = T('llm.cat.attnlast').a, L = n.n;
  const W = 1000, H = 140, bw = (W - 40) / 28;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H + 52}`); svg.style.width = '100%'; svg.style.maxWidth = W + 'px';
  const add = (tag, a, txt) => { const e = document.createElementNS(svg.namespaceURI, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  [0, .5, 1].forEach(t => { add('line', { x1: 40, y1: 10 + H - t * H, x2: W, y2: 10 + H - t * H, stroke: t ? '#eee' : '#999' }); add('text', { x: 34, y: 14 + H - t * H, 'text-anchor': 'end', 'font-size': 11, fill: '#888' }, t * 100 + '%'); });
  for (let l = 0; l < 28; l++) {
    let s0 = 0, ss = 0;
    for (let hd = 0; hd < 16; hd++) { s0 += A[(l * 16 + hd) * L]; ss += A[(l * 16 + hd) * L + n.subj]; }
    s0 /= 16; ss /= 16;
    const x = 40 + l * bw + 3;
    add('rect', { x, y: 10 + H - s0 * H, width: bw - 6, height: s0 * H, fill: '#cfc6bd', rx: 2 }).append(Object.assign(document.createElementNS(svg.namespaceURI, 'title'), { textContent: `第 ${l} 层：第一个 token ${pct(s0)}，「猫」${pct(ss)}` }));
    add('rect', { x: x + (bw - 6) / 4, y: 10 + H - ss * H, width: (bw - 6) / 2, height: ss * H, fill: '#8a2b1f', rx: 1 });
    add('text', { x: x + (bw - 6) / 2, y: H + 26, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#666' }, l);
  }
  add('text', { x: 40, y: H + 46, 'font-size': 12, fill: '#888' }, '灰柱：16 个头平均分给第一个 token「一只」的权重　深色细柱：分给「猫」的权重　横轴：层');
  st.append(svg);
};
