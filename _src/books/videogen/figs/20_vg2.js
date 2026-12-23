/* 小折线图：xs、ys 为数组，pts 为要打点的 [x, y, 标签] */
function vgPlot(o) {
  const NS = 'http://www.w3.org/2000/svg', W = o.w || 300, H = o.h || 170, L = 40, R = 14, T = o.yl ? 24 : 12, B = 28;
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const [x0, x1] = o.xr, [y0, y1] = o.yr, X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  add('line', { x1: L, y1: H - B, x2: W - R, y2: H - B, stroke: '#9aa3ab' }); add('line', { x1: L, y1: T, x2: L, y2: H - B, stroke: '#9aa3ab' });
  for (const v of o.yt || [y0, y1]) add('text', { x: L - 5, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#7b8590' }, v);
  for (const v of o.xt || [x0, x1]) add('text', { x: X(v), y: H - B + 14, 'text-anchor': 'middle', 'font-size': 11, fill: '#7b8590' }, v);
  if (o.xl) add('text', { x: W - R, y: H - 2, 'text-anchor': 'end', 'font-size': 11.5, fill: '#5b6670' }, o.xl);
  if (o.yl) add('text', { x: L - 4, y: 12, 'font-size': 11.5, fill: '#5b6670' }, o.yl);
  if (o.zero) add('line', { x1: L, y1: Y(0), x2: W - R, y2: Y(0), stroke: '#e4e4e4' });
  for (const s of o.series || []) add('polyline', { points: s.x.map((x, i) => `${X(x)},${Y(s.y[i])}`).join(' '), fill: 'none', stroke: s.c, 'stroke-width': s.w || 2, 'stroke-dasharray': s.dash || '' });
  for (const [x, y, t, c, dy] of o.pts || []) { add('circle', { cx: X(x), cy: Y(y), r: 3.8, fill: '#fff', stroke: c || '#8a2b1f', 'stroke-width': 1.8 }); if (t) { const r = X(x) > W - R - 30; add('text', { x: X(x) + (r ? -6 : 6), y: Y(y) - 6 + (dy || 0), 'font-size': 11.5, fill: c || '#8a2b1f', 'text-anchor': r ? 'end' : 'start' }, t); } }
  return svg;
}

/* 图 3.1　扩散与流匹配：同一个数手算 DDPM、流匹配训练、欧拉采样与时间偏移 */
FIG.vgFM = (st, fig) => {
  const L = VG.lat(), E = VG.eps(11), U = L.map((m, k) => m.map((v, i) => E[k][i] - v)), r = vgRng(4);
  const P = U.map(m => m.map(v => v + .45 * vgGauss(r)));
  const lc = (name, maps, note, attrs = {}, o = {}) => h('div', Object.assign({ class: 'citem' }, attrs), h('div', { class: 'cn', html: name }), latCube(maps, o), note ? h('div', { class: 'cnote', html: note }) : null);
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('span', { class: 'lbl', style: { width: '40px' } }, '训练'),
    h('div', { class: 'vstack', style: { gap: '2px' } }, lc('干净 z<sub>0</sub>', L, '', { 'data-f': '0,1' }, { hgt: 26, w: 40, d: 16 }), lc('噪声 ε', E, '', { 'data-f': '0,1' }, { hgt: 26, w: 40, d: 16 })),
    link('按 σ 混合', 'z<sub>σ</sub> = (1−σ)z<sub>0</sub> + σε', { kind: 'op', attrs: { 'data-f': '1' } }),
    lc('z<sub>σ</sub>（σ = 0.5）', VG.mix(L, E, .5), '', { 'data-f': '1' }),
    link('DiT', '+ 文本 + σ', { kind: 'llm', stack: true }),
    lc('预测 v̂', P, '', { 'data-f': '1' }),
    h('span', { class: 'big-eq', style: { margin: '0 8px', fontSize: '13px' } }, '‖v̂ − u‖²'),
    lc('目标 u = ε − z<sub>0</sub>', U, '', { 'data-f': '1' }));
  const rowB = h('div', { class: 'cflow', 'data-s': '2', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('span', { class: 'lbl', style: { width: '40px' } }, '推理'),
    lc('z<sub>1</sub> = ε', E, '', { 'data-f': '2' }),
    link('DiT', '预测 v', { kind: 'llm', stack: true, attrs: { 'data-f': '2' } }),
    link('z ← z + Δσ·v', 'σ: 1 → 0', { kind: 'op', attrs: { 'data-f': '2,3' } }),
    lc('z<sub>0</sub>', L, '', { 'data-f': '2' }),
    h('span', { class: 'note', style: { marginLeft: '12px', maxWidth: '300px' } }, '推理时没有 z₀，只能从噪声出发沿预测的速度一步步走回来。'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('取一个分量：干净值 x<sub>0</sub> = 2，噪声 ε = −1，累计保真系数 ᾱ = 0.64'),
    vgEq('DDPM 加噪：x<sub>t</sub> = √ᾱ · x<sub>0</sub> + √(1−ᾱ) · ε = 0.8 × 2 + 0.6 × (−1) = 1　　网络学预测 ε'),
    vgEq('反解：x̂<sub>0</sub> = (x<sub>t</sub> − 0.6 ε̂) / 0.8 = (1 + 0.6) / 0.8 = 2'),
    vgNote('经典扩散（DDPM）的两个系数平方和为 1（保方差），网络预测加进去的噪声。噪声很大时 √ᾱ 很小，ε̂ 的误差在反解时被放大，所以要走很多小步。'))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
    vgPlot({ xr: [0, 1], yr: [-1.2, 2.2], xt: [0, .5, 1], yt: [-1, 0, 1, 2], zero: true, xl: 'σ', yl: 'z', series: [{ x: [0, 1], y: [2, -1], c: '#2f62a8' }], pts: [[0, 2, 'x₀ = 2'], [.5, .5, '0.5'], [1, -1, 'ε = −1']] }),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '600px' } },
      vgEq('流匹配：z<sub>σ</sub> = (1 − σ) x<sub>0</sub> + σ ε = 2 − 3σ；σ = 0.5 时 z = 0.5'),
      vgEq('目标速度 u = dz/dσ = ε − x<sub>0</sub> = −3；若预测 −2，损失 (−2 − (−3))² = 1'),
      vgNote('两端用直线连起来，网络学这条直线的斜率。每次训练随机抽一个 σ，一次前向就给出全部 30,720 个分量的速度，不需要走完整条路径。同一个 z<sub>σ</sub> 可能来自很多对 (x<sub>0</sub>, ε)，网络学到的是它们的条件平均速度，所以真实的采样轨迹是弯的。', '600px')))));
  {
    const K = [1, 2, 4, 10, 50].map(k => [k, (1 - 1 / k) ** k]);
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
      vgPlot({ xr: [1, 0], yr: [-1.2, 2.2], xt: [1, .5, 0], yt: [-1, 0, 1, 2], zero: true, xl: 'σ（从 1 走到 0）', series: [{ x: [1, 0], y: [-1, 2], c: '#2f62a8', dash: '4 3' }], pts: [[1, -1, '起点 −1'], [.5, .5, '0.5'], [0, 2, '2']] }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '600px' } },
        vgEq('Δσ = −0.5：−1 + (−0.5) × (−3) = 0.5　→　0.5 + (−0.5) × (−3) = 2'),
        vgEq(`弯曲的场 dz/dσ = z，从 z = 1 走到 σ = 0：${K.map(([k, v]) => `${k} 步 ${fmt(v, 3)}`).join('，')}，精确值 e<sup>−1</sup> = 0.368`),
        vgNote('步长为负、速度为负，乘积为正：这是最常见的符号错误。直线场一步就准；轨迹越弯，欧拉法每步的误差越大，需要的步数越多。蒸馏（第 7 章）的目标就是把轨迹「拉直」，用 4 步甚至 1 步走完。', '600px')))));
  }
  {
    const box = h('div');
    const draw = s => {
      const g1 = VG.sig(50, 1), gs = VG.sig(50, s), n = gs.slice(0, 50).filter(v => v > .5).length, xs = [...Array(51).keys()];
      box.innerHTML = '';
      box.append(h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
        vgPlot({ w: 320, xr: [0, 50], yr: [0, 1], xt: [0, 25, 50], yt: [0, .5, 1], xl: '第几步', yl: 'σ', series: [{ x: xs, y: g1, c: '#bbb' }, { x: xs, y: gs, c: '#8a2b1f' }] }),
        h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '560px' } },
          vgEq(`σ′ = sσ / (1 + (s − 1)σ)，s = ${s}：50 步中有 ${n} 步在 σ > 0.5 的高噪声区（s = 1 时 25 步）`),
          vgNote('同样的 σ 对大分辨率视频「不够吵」：相邻 token 高度冗余，加了噪声也能从邻居猜回来，构图在很高的噪声下就已经定了。shift 把更多步数留给高噪声段，专门决定构图和运动。Wan2.1 推理脚本默认 s = 5，480p 图生视频用 3；SD3 也按分辨率调这个值。', '560px'))));
    };
    const sg = seg(['s = 1', 's = 3', 's = 5', 's = 12'], i => draw([1, 3, 5, 12][i]), 2);
    ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '8px' } }, sg, box)));
    draw(5);
  }
  st.append(h('div', { class: 'vstack', style: { gap: '4px' } }, rowA, rowB), ins);
};

/* 图 4.1　DiT 的一层：调制、3D RoPE 自注意力、交叉注意力、前馈 */
FIG.dit = (st, fig) => {
  const L = VG.lat();
  const tokCube = (nm, att) => cubeItem(nm, { w: 36, hgt: 66, d: 12, fill: '#c9d9ef', dims: { h: '480', w: '1536' } }, '', att);
  const plus = () => h('span', { class: 'big-eq', style: { padding: '2px 7px', margin: '0 2px', fontSize: '14px' } }, '+');
  const n1 = net('① 自注意力', '调制 · 3D RoPE · 12 头', { kind: 'attn', attrs: { 'data-f': '0,1,2' } });
  const n2 = net('② 交叉注意力', 'Q 视频 · K/V 文本', { kind: 'attn', attrs: { 'data-f': '3' } });
  const n3 = net('③ 前馈', '调制 · 1536 → 8960 → 1536', { kind: 'mlp' });
  const txt = cubeItem('文本 C', { w: 34, hgt: 48, d: 12, fill: '#f1dcc2', dims: { h: '512', w: '1536' } }, '', { 'data-s': '3', 'data-f': '3' });
  const mod = cubeItem('调制 [6, 1536]', { w: 70, hgt: 36, d: 8, rows: [0, 1, 2, 3, 4, 5].map(i => ({ fill: i < 3 ? ['#d9cdea', '#e6dcf2', '#f1ebf8'][i] : ['#d4e5d0', '#e1eedd', '#eef6ec'][i - 3] })), dims: { h: '6', w: '1536' } }, '自注意力 3 组 · 前馈 3 组', { 'data-s': '4', 'data-f': '4' });
  const tnet = net('时间 MLP', 'σ → 正弦 256 维 → 6 × 1536', { kind: 'mlp', attrs: { 'data-s': '4', 'data-f': '4' } });
  const main = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    tokCube('x', { 'data-f': '0' }), car(), n1, plus(), car(), n2, plus(), car(), n3, plus(), car(), tokCube('x′', {}), h('span', { class: 'lbl', style: { marginLeft: '8px' } }, '× 30 层'));
  const top = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', justifyContent: 'center', gap: '0', minHeight: '96px' } }, txt);
  const bot = h('div', { class: 'cflow', 'data-s': '4', style: { flexWrap: 'nowrap', justifyContent: 'center', gap: '0', marginTop: '30px' } }, tnet, car(), mod);
  fig.wire(txt, n2, { s: '3', from: 'b', to: 't', label: 'K、V' });
  fig.wire(mod, n1, { s: '4', from: 't', to: 'b', label: '缩放 · 平移 · 门控' });
  fig.wire(mod, n3, { s: '4', from: 't', to: 'b' });
  const ins = h('div', { class: 'insets' });
  // 0：token 的三维坐标
  const NT = 5, NH = 8, NW = 12, pooled = L.map(m => { const o = new Float32Array(96); for (let r = 0; r < 8; r++) for (let c = 0; c < 12; c++) o[r * 12 + c] = (m[2 * r * 24 + 2 * c] + m[2 * r * 24 + 2 * c + 1] + m[(2 * r + 1) * 24 + 2 * c] + m[(2 * r + 1) * 24 + 2 * c + 1]) / 4; return o; });
  const ballAt = t => { let b = 0; pooled[t].forEach((v, i) => { if (v > pooled[t][b]) b = i; }); return [Math.floor(b / 12), b % 12]; };
  const [qr, qc] = ballAt(2), [kr, kc] = ballAt(1), qi = (2 * 8 + qr) * 12 + qc, ki = (1 * 8 + kr) * 12 + kc;
  const grid = (hiQ, hiK) => {
    const cs = 9, c = h('canvas', { width: (NW * cs * NT + 12 * (NT - 1)) * 2, height: NH * cs * 2, style: { width: (NW * cs * NT + 12 * (NT - 1)) + 'px', height: NH * cs + 'px' } });
    const g = c.getContext('2d'); g.scale(2, 2);
    for (let t = 0; t < NT; t++) { const ox = t * (NW * cs + 12); for (let r = 0; r < NH; r++) for (let q = 0; q < NW; q++) { g.fillStyle = css(div(pooled[t][r * 12 + q], 2.4)); g.fillRect(ox + q * cs, r * cs, cs - .6, cs - .6); }
      if (hiQ && t === 2) { g.strokeStyle = '#d6336c'; g.lineWidth = 2; g.strokeRect(ox + qc * cs - 1, qr * cs - 1, cs + 1.4, cs + 1.4); }
      if (hiK && t === 1) { g.strokeStyle = '#2f62a8'; g.lineWidth = 2; g.strokeRect(ox + kc * cs - 1, kr * cs - 1, cs + 1.4, cs + 1.4); } }
    return h('div', { class: 'vstack' }, c, h('div', { class: 'calc', style: { gap: '0', justifyContent: 'space-between', width: (NW * cs * NT + 12 * (NT - 1)) + 'px' } }, ...[0, 1, 2, 3, 4].map(t => h('span', { class: 'num', style: { fontSize: '11px', width: NW * cs + 'px', textAlign: 'center', color: VG.GC[t] } }, `t′ = ${t}`))));
  };
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '20px', flexWrap: 'nowrap' } }, grid(true, false),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '420px' } },
      vgEq(`球所在的 token：(t′, h, w) = (2, ${qr}, ${qc})`), vgEq(`序号 = (2 × 8 + ${qr}) × 12 + ${qc} = ${qi}`),
      vgNote('480 个 token 按 (时间, 行, 列) 展平成一维序列。相邻列差 1，相邻行差 12，相邻时间差 96：一维序号本身不知道这三个方向，位置要另外告诉模型。', '420px')))));
  // 1：3D RoPE
  {
    const band = h('div', { class: 'vstack', style: { gap: '2px' } }, h('span', { class: 'lbl' }, '一个头的 q（128 维）按通道分三段'),
      cube({ w: 256, hgt: 16, d: 8, tex: texVBands([[44, '#c0392b'], [42, '#2f62a8'], [42, '#2b8a3e']], 128), dims: { w: '128' } }),
      h('div', { class: 'calc', style: { gap: '0', width: '256px' } }, h('span', { class: 'num', style: { width: 256 * 44 / 128 + 'px', color: '#c0392b', fontSize: '11.5px' } }, '时间 44'), h('span', { class: 'num', style: { width: 256 * 42 / 128 + 'px', color: '#2f62a8', fontSize: '11.5px' } }, '高 42'), h('span', { class: 'num', style: { width: 256 * 42 / 128 + 'px', color: '#2b8a3e', fontSize: '11.5px' } }, '宽 42')));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } }, band,
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '600px' } },
        vgEq('128 − 4 × ⌊128 / 6⌋ = 44 维给时间，2 × ⌊128 / 6⌋ = 42 维各给高、宽'),
        vgEq(`q 在 (2, ${qr}, ${qc})，k 在 (1, ${kr}, ${kc})：q·k 只依赖相对位移 (${2 - 1}, ${qr - kr}, ${qc - kc})`),
        vgNote('每两维是一个旋转平面，第 j 个平面转过 位置 × 10000<sup>−2j/d</sup> 弧度。q 转 a、k 转 b，点积里只剩 b − a。三段各用自己那条轴的坐标旋转，所以注意力分数同时编码了时间、高、宽三个方向的相对距离，换分辨率也不用重学位置表。V 不旋转。', '600px')))));
  }
  // 2：自注意力与它的代价
  {
    const C = [['本书例子', 480], ['480p · 81 帧', 32760], ['720p · 81 帧', 75600]], D = 5120, F = 13824, NL = 40;
    const box = h('div');
    const draw = i => {
      const N = C[i][1], lin = 2 * N * (6 * D * D + 2 * D * F), att = 4 * N * N * D, tot = (lin + att) * NL;
      box.innerHTML = '';
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } },
        vgEq(`N = ${nfmt(N)}：每头每层 N² = ${(N * N).toExponential(2).replace('e+', ' × 10^')} 个配对`),
        vgEq(`Wan2.1-14B（宽 5120、40 层）一次前向 ≈ ${fmt(tot / 1e15, 2)} PFLOPs，注意力占 ${pct(att / (lin + att), 0)}　×　50 步 × 2（CFG）= ${fmt(tot * 100 / 1e15, 0)} PFLOPs`),
        h('div', { class: 'calc', style: { gap: '0' } }, h('div', { style: { width: 360 * lin / (lin + att) + 'px', height: '12px', background: '#9aa7b4' } }), h('div', { style: { width: 360 * att / (lin + att) + 'px', height: '12px', background: '#8a2b1f' } }), h('span', { class: 'note', style: { marginLeft: '8px' } }, '灰 = 线性层，红 = 注意力'))));
    };
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '8px' } }, grid(true, true), seg(C.map(c => c[0]), draw, 1)),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '560px' } }, box,
        vgNote(`全 3D 注意力里，球所在的查询（红框）可以直接读上一格球的位置（蓝框），不管它在哪。若拆成「每格内的空间注意力 + 同一位置跨时间」，本例配对从 480² = 230,400 降到 5 × 96² + 96 × 5² = 48,480，但斜向运动要分两跳传递。只算矩阵乘法的粗估。`, '560px')))));
    draw(1);
  }
  ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '14px', flexWrap: 'nowrap' } },
    cubeItem('Q（视频）', { w: 22, hgt: 66, d: 8, fill: 'var(--q)', dims: { h: '480', w: '128' } }), h('span', { class: 'big-eq' }, '×'),
    cubeItem('Kᵀ（文本）', { w: 66, hgt: 22, d: 8, fill: 'var(--k)', dims: { h: '128', w: '512' } }), h('span', { class: 'big-eq' }, '→'),
    cubeItem('权重', { w: 66, hgt: 66, d: 8, fill: '#e7d3cf', dims: { h: '480', w: '512' } }), h('span', { class: 'big-eq' }, '×'),
    cubeItem('V（文本）', { w: 22, hgt: 66, d: 8, fill: 'var(--v)', dims: { h: '512', w: '128' } }), h('span', { class: 'big-eq' }, '→'),
    cubeItem('输出', { w: 22, hgt: 66, d: 8, fill: '#c9d9ef', dims: { h: '480', w: '128' } }),
    vgNote('查询来自视频，键和值来自文本：输出行数等于查询数，所以文本不会变成额外的帧。例：「向右」这一列权重 0.6、它的 V 某维为 2，贡献 1.2。每个头一份，12 个头拼回 1536 维，再经残差加回 x。文本的 K、V 每步都一样，可以缓存。', '380px'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('h = (1 + scale) ⊙ LN(x) + shift　　　x ← x + gate ⊙ Attn(h)'),
    vgEq('例：LN(x) = 2，scale = 0.5，shift = −1 → h = 1.5 × 2 − 1 = 2；Attn 输出 4，gate = 0.25 → 写回 1'),
    vgNote('σ 经正弦编码和 MLP 变成 6 组 1536 维向量，所有 token 共用。Wan2.1 的这个 MLP 由 30 层共享，每层只另学一组 6 × 1536 的偏置，比每层一个 MLP 省参数。gate 初始化为 0 时整个块是恒等映射（DiT 的 adaLN-Zero），深层网络从「什么都不做」开始训练，更稳定。'))));
  st.append(h('div', { class: 'vstack', style: { gap: '0', display: 'inline-flex', alignItems: 'center' } }, top, main, bot), ins);
};

/* 图 5.1　无分类器引导：两路预测与外推 */
FIG.cfg = (st, fig) => {
  const L = VG.lat(), E = VG.eps(11), r = vgRng(9);
  const vc = L.map((m, k) => m.map((v, i) => E[k][i] - v)), vu = vc.map(m => m.map(v => .45 * v + .5 * vgGauss(r)));
  const z = VG.mix(L, E, .7);
  const outC = h('div', { class: 'citem', 'data-s': '1', 'data-f': '1' }, h('div', { class: 'cn' }, '引导后的 v'), latCube(vc.map((m, k) => m.map((v, i) => vu[k][i] + 5 * (v - vu[k][i]))), { fill: '#d9e6c9' }), h('div', { class: 'cnote' }, 'w = 5'));
  const branch = (lab, p, maps, f) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('span', { class: 'tok', style: { fontSize: '12.5px', minWidth: '150px' } }, p), car(), net('DiT', lab, { kind: 'llm', stack: true }), car(),
    h('div', { class: 'citem', 'data-f': f }, h('div', { class: 'cn', html: lab === '正向提示' ? 'v<sub>c</sub>' : 'v<sub>u</sub>' }), latCube(maps, { fill: '#d9e6c9' })));
  const top = branch('正向提示', '橙球向右落地，弹起一次', vc, '0'), bottom = branch('负向提示', '静态，模糊，过曝…', vu, '0');
  const comb = net('v<sub>u</sub> + w (v<sub>c</sub> − v<sub>u</sub>)', '逐元素', { kind: 'op', attrs: { 'data-s': '1', 'data-f': '1' } });
  const layout = h('div', { class: 'calc', style: { gap: '18px', flexWrap: 'nowrap' } },
    h('div', { class: 'citem' }, h('div', { class: 'cn', html: '同一个 z<sub>σ</sub>' }), latCube(z)),
    h('div', { class: 'vstack', style: { gap: '8px' } }, top, bottom), comb, outC);
  fig.wire(top.lastChild, comb, { s: '1' }); fig.wire(bottom.lastChild, comb, { s: '1' }); fig.wire(comb, outC, { s: '1' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('取一个分量：v<sub>u</sub> = 0.2，v<sub>c</sub> = 0.6，差 Δv = 0.4 就是「这句提示」带来的改变'),
    vgNote('训练时以一定概率（如 10%）把文本换成空文本，同一个网络就学会了有条件和无条件两种预测。推理时两路必须用同一个 z<sub>σ</sub> 和同一个 σ，差值才只反映文本的作用。Wan 默认的基准分支不是空文本，而是一长串中文负向提示（色调艳丽、过曝、静态、细节模糊……），差值方向因此还会远离这些毛病。'))));
  {
    const NS = 'http://www.w3.org/2000/svg', S = 260;
    const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', S + 40); svg.setAttribute('height', S * .62);
    const lab = h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }), sl = h('input', { type: 'range', min: 1, max: 9, step: .5, value: 3, style: { width: '200px' } });
    const U = [70, -18], Cc = [105, -52], O = [20, S * .62 - 20];
    const draw = () => {
      const w = +sl.value, V = [U[0] + w * (Cc[0] - U[0]), U[1] + w * (Cc[1] - U[1])];
      svg.innerHTML = '<defs><marker id="cfgah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>';
      const ln = (a, b, c, t, dash) => { const e = document.createElementNS(NS, 'line'); Object.entries({ x1: O[0] + a[0], y1: O[1] + a[1], x2: O[0] + b[0], y2: O[1] + b[1], stroke: c, 'stroke-width': 2.2, 'marker-end': 'url(#cfgah)', 'stroke-dasharray': dash || '' }).forEach(([k, v]) => e.setAttribute(k, v)); svg.append(e); if (t) { const x = document.createElementNS(NS, 'text'); x.setAttribute('x', O[0] + b[0] + 4); x.setAttribute('y', O[1] + b[1] - 4); x.setAttribute('font-size', 12.5); x.setAttribute('fill', c); const [m, sb] = t.split('_'); x.append(m); if (sb) { const ts = document.createElementNS(NS, 'tspan'); ts.setAttribute('font-size', 9.5); ts.setAttribute('dy', 3); ts.textContent = sb; x.append(ts); } svg.append(x); } };
      ln([0, 0], U, '#9aa3ab', 'v_u'); ln([0, 0], Cc, '#2f62a8', 'v_c'); ln(U, [Math.min(V[0], S + 10), Math.max(V[1], -S * .62 + 25)], '#8a2b1f', `w = ${w}`, '5 3');
      lab.innerHTML = `0.2 + ${w} × (0.6 − 0.2) = ${fmt(.2 + w * .4, 1)}`;
    };
    sl.addEventListener('input', draw); draw();
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } }, svg,
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '560px' } }, h('span', { class: 'lbl' }, '拖动引导系数 w'), sl, lab,
        vgNote('w = 1 就是条件分支本身；w > 1 沿 Δv 方向外推，画面更贴提示、对比更强。Wan2.1 默认 w = 5。太大时预测离开训练见过的范围：颜色过饱和、运动僵住或抖动。有的模型在低噪声段换更小的 w，Wan2.2 的两个专家就各用一个系数。', '560px')))));
  }
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('50 步 × 2 路 = 100 次 DiT 前向；把两路拼成 batch = 2 只是省调度，计算量不变'),
    vgNote('CFG 让推理成本翻倍。办法：把引导蒸馏进模型（训练一个学生直接输出 v<sub>u</sub> + w Δv，一路即可）；或者在部分步骤跳过无条件分支。第 7 章把这些加速手段放在一起算。'))));
  st.append(layout, ins);
};

/* 图 5.2　图生视频（Wan2.1 I2V）：首帧条件怎样进入 DiT */
FIG.i2v = (st, fig) => {
  const L = VG.lat(), E = VG.eps(11), zero = new Float32Array(384);
  const Y = [L[0], ...[1, 2, 3, 4].map(() => L[0].map(v => v * 0 - .35))];   // 示意：首帧 + 补零帧编码后的条件
  const condVid = vidCube({ tex: f => f === 0 ? VG.url(0) : null, cube: { fill: '#eef0f2' } });
  const M = [0, 1, 2, 3, 4].map(t => new Float32Array(384).fill(t === 0 ? 3 : -3));
  const r1 = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem', 'data-f': '0,3' }, h('div', { class: 'cn' }, '参考图'), cube({ w: 66, hgt: 44, d: 4, tex: VG.url(0) }), h('div', { class: 'cnote' }, '第 0 帧')),
    car(), h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '条件视频'), condVid, h('div', { class: 'cnote' }, '第 0 帧 + 16 帧补零')),
    link('VAE 编码', '同一个 VAE', { kind: 'enc' }),
    h('div', { class: 'citem', 'data-f': '0,2' }, h('div', { class: 'cn' }, '条件潜变量 y'), latCube(Y, { fill: '#f0d9c4' }), h('div', { class: 'cnote' }, '16 通道')));
  const r2 = h('div', { class: 'cflow', 'data-s': '1', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('div', { class: 'citem', 'data-f': '2' }, h('div', { class: 'cn', html: '噪声 z<sub>σ</sub>' }), latCube(E), h('div', { class: 'cnote' }, '16 通道')),
    h('span', { class: 'big-eq', style: { margin: '0 6px' } }, '⊕'),
    h('div', { class: 'citem', 'data-f': '1,2' }, h('div', { class: 'cn' }, '掩码 m'), latCube(M, { fill: '#e0e0e0' }), h('div', { class: 'cnote' }, '4 通道')),
    h('span', { class: 'big-eq', style: { margin: '0 6px' } }, '⊕'),
    h('div', { class: 'citem', 'data-f': '2' }, h('div', { class: 'cn' }, 'y'), latCube(Y, { fill: '#f0d9c4' }), h('div', { class: 'cnote' }, '16 通道')),
    at('2', null, link('沿通道拼接', '16 + 4 + 16', { kind: 'op', attrs: { 'data-f': '2' } })),
    cubeItem('DiT 输入', { w: 48, hgt: 32, d: 22, fill: '#d8cbe6', dims: { h: '16', w: '24', d: '5' } }, '每格 36 通道 · 切块 Conv3d 36 → D', { 'data-s': '2', 'data-f': '2' }),
    at('2', null, link('DiT', '输出仍是 16 通道', { kind: 'llm', stack: true })));
  const r3 = h('div', { class: 'cflow', 'data-s': '3', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '参考图'), cube({ w: 44, hgt: 30, d: 4, tex: VG.url(0) })),
    link('CLIP ViT-H/14', '图像编码器 · 冻结', { kind: 'enc', attrs: { 'data-f': '3' } }),
    cubeItem('图像特征', { w: 30, hgt: 50, d: 12, fill: '#c9d9ef', dims: { h: '257', w: '1280' } }, '', { 'data-f': '3' }),
    link('MLP', '1280 → D', { kind: 'mlp' }),
    cubeItem('拼在文本前', { w: 30, hgt: 72, d: 12, rows: [{ fill: '#c9d9ef', t: '图' }, { fill: '#f1dcc2', t: '文' }, { fill: '#f1dcc2' }], dims: { h: '257 + 512', w: 'D' } }, '', { 'data-f': '3' }),
    h('span', { class: 'note', style: { marginLeft: '12px', maxWidth: '260px' } }, '交叉注意力分两次：读图像 token 和读文本 token 各用各的 K、V，结果相加。'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, vgNote('参考图放在第 0 帧，其余 16 帧补零，组成 17 帧的条件视频，用同一个 VAE 编码成 [16, 5, 16, 24]。这样条件和要生成的潜变量在时间、空间上逐格对齐：第 0 格对应参考图，DiT 在同一位置就能读到它。为什么不把参考图复制到每一帧？那等于告诉模型「每一帧都长这样」，球就不动了。')));
  {
    const m = [1, ...Array(16).fill(0)], pk = [1, 1, 1, 1, ...m.slice(1)];
    const cell = (v, c) => h('span', { class: 'num', style: { display: 'inline-block', width: '18px', textAlign: 'center', background: v ? '#8a2b1f' : '#eee', color: v ? '#fff' : '#888', borderRadius: '2px', fontSize: '11px', margin: '1px', outline: c ? `2px solid ${c}` : '' } }, v);
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '20px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '17 帧的「已知」标记'), h('div', null, ...m.map(v => cell(v))),
        h('span', { class: 'lbl' }, '首个复制成 4 个 → 20 个，每 4 个一组'), h('div', null, ...pk.map((v, i) => cell(v, VG.GC[Math.floor(i / 4)])))),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        vgEq('17 → 20 → reshape [5, 4] → 转置 [4, 5] → 广播到 [4, 5, 16, 24]'),
        vgNote('时间压缩后一个潜格对应 4 帧，所以把逐帧标记打包成 4 个通道：第 j 个通道取第 j、j+4、j+8… 项。首帧被复制 4 次，正好让第 0 格的 4 个通道全为 1，其余格全为 0。光靠 y 分不清「这里是黑色」和「这里未知」，掩码补上这个信息。', '520px')))));
  }
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('输入 16 + 4 + 16 = 36 通道；每个 1×2×2 块 36 × 4 = 144 个数 → 投影到 D；输出头只出 16 × 4 = 64 个数'),
    vgNote('求解器只更新带噪的 16 个通道，掩码和 y 每一步都原样拼进去。通道顺序是训练时定死的：调换不会报形状错误，但模型会把掩码读成图像。'))));
  ins.append(at('3-3', null, vgNote('y 提供逐格对齐的局部外观（球在哪、什么颜色），CLIP 特征提供整体语义（「一个橙色的球」）。CLIP 输入 224×224，输出 257 个 token（256 个图块 + 1 个 CLS），每个 1280 维。')));
  st.append(h('div', { class: 'vstack', style: { gap: '2px' } }, r1, r2, r3), ins);
};
