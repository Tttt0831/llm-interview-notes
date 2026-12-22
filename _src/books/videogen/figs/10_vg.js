/* ===== 视频生成讲义：公共场景 =====
   贯穿例子「橙球向右落地，弹起一次」：17 帧、128×192、8 fps，画面在浏览器里实时画出。
   潜变量用每个 8×8 像素块的「橙色程度」示意（真实 VAE 的通道没有直观含义），形状与 Wan2.1 一致。 */
const VG = { W: 192, H: 128, T: 17, fps: 8, R: 11, floor: 104 };
VG.pos = f => {                                   // 球心：前 8 帧下落，第 8 帧触地，之后弹起
  const x = 22 + f * 9.4;
  if (f <= 8) return [x, 30 + (VG.floor - VG.R - 30) * (f / 8) ** 2];
  const u = (f - 14) / 6; return [x, VG.floor - VG.R - 38 * (1 - u * u)];
};
function vgDraw(g, f, s = 1, o = {}) {
  const W = VG.W * s, H = VG.H * s, fl = VG.floor * s;
  const sky = g.createLinearGradient(0, 0, 0, fl); sky.addColorStop(0, '#e3ecf6'); sky.addColorStop(1, '#f5f7fa');
  g.fillStyle = sky; g.fillRect(0, 0, W, fl);
  g.fillStyle = '#e3d6bd'; g.fillRect(0, fl, W, H - fl);
  g.strokeStyle = '#c3ad84'; g.lineWidth = 1.2 * s; g.beginPath(); g.moveTo(0, fl); g.lineTo(W, fl); g.stroke();
  const [x, y] = o.p || VG.pos(f), up = VG.floor - VG.R - y;
  g.fillStyle = `rgba(80,60,30,${Math.max(.05, .3 - up / 260)})`; g.beginPath(); g.ellipse(x * s, (VG.floor + 2) * s, VG.R * (1 - up / 220) * s, 2.6 * s, 0, 0, 7); g.fill();
  const grd = g.createRadialGradient((x - 4) * s, (y - 4) * s, 1, x * s, y * s, VG.R * s); grd.addColorStop(0, '#ffc27a'); grd.addColorStop(1, '#e8781c');
  g.fillStyle = grd; g.beginPath(); g.arc(x * s, y * s, VG.R * s, 0, 7); g.fill(); g.strokeStyle = '#b85a10'; g.lineWidth = .8 * s; g.stroke();
}
VG.frames = () => VG._f || (VG._f = Array.from({ length: VG.T }, (_, f) => { const c = document.createElement('canvas'); c.width = VG.W; c.height = VG.H; vgDraw(c.getContext('2d'), f); return c; }));
VG.url = f => { VG._u = VG._u || []; return VG._u[f] || (VG._u[f] = VG.frames()[f].toDataURL()); };
VG.G = [[0], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]];   // 因果 VAE：首帧单独一格，之后每 4 帧一格
VG.GC = ['#8a2b1f', '#2f62a8', '#2b8a3e', '#c26a12', '#7a3fd6'];
VG.lat = () => {                                  // 示意潜变量 [5][16×24]：8×8 块的「橙色程度」(R − B − 40)/60（天空为负、地面约 0、球为正）
  if (VG._lat) return VG._lat;
  const B = VG.frames().map(c => {
    const d = c.getContext('2d').getImageData(0, 0, VG.W, VG.H).data, m = new Float32Array(384);
    for (let i = 0; i < 16; i++) for (let j = 0; j < 24; j++) { let s = 0; for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const k = ((i * 8 + y) * VG.W + j * 8 + x) * 4; s += d[k] - d[k + 2]; } m[i * 24 + j] = s / 64 / 255; }
    return m;
  });
  const Vf = B.map(m => m.map(v => (v * 255 - 40) / 60));
  // 同组 4 帧：背景取平均，球（正值）取最大，于是一格里能看到球在这 4 帧里经过的轨迹
  return VG._lat = VG.G.map(g => Float32Array.from({ length: 384 }, (_, i) => g.reduce((a, f) => a + Math.min(0, Vf[f][i]), 0) / g.length + Math.max(...g.map(f => Math.max(0, Vf[f][i])))));
};
function vgRng(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function vgGauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }
VG.eps = seed => { const r = vgRng(seed); return Array.from({ length: 5 }, () => Float32Array.from({ length: 384 }, () => vgGauss(r))); };
VG.sig = (n = 50, s = 5) => Array.from({ length: n + 1 }, (_, i) => { const t = 1 - i / n; return s * t / (1 + (s - 1) * t); });   // 带偏移的 σ 网格
VG.mix = (L, E, s) => L.map((m, k) => m.map((v, i) => (1 - s) * v + s * E[k][i]));
// 潜变量立方体：5 个时间格叠成深度，正面是第 0 格的一个通道
function latCube(maps, o = {}) {
  return cube(Object.assign({ w: o.w || 48, hgt: o.hgt || 32, d: o.d ?? 22, fill: o.fill || '#d8cbe6', stack: maps.map(m => ({ tex: texURL(m, 16, 24, { scale: o.scale || 2.4 }) })), dims: o.dims || { h: '16', w: '24', d: '5' } }, o.cube || {}));
}
// 视频立方体：17 帧叠成深度
function vidCube(o = {}) {
  const fs = o.frames || [...Array(VG.T).keys()];
  return cube(Object.assign({ w: o.w || 66, hgt: o.hgt || 44, d: o.d ?? 30, fill: '#cfd8e3', stack: fs.map(f => ({ tex: o.tex ? o.tex(f) : VG.url(f) })), dims: o.dims || { h: '128', w: '192', d: fs.length + ' 帧' } }, o.cube || {}));
}
function filmstrip(o = {}) {
  const fs = o.frames || [...Array(VG.T).keys()], w = o.w || 48, hi = o.hi || [];
  return h('div', { class: 'calc', style: { gap: o.gap || '3px', flexWrap: 'nowrap' } }, ...fs.map(f => {
    const c = h('canvas', { width: w * 2, height: Math.round(w * 2 / 1.5), style: { width: w + 'px', height: Math.round(w / 1.5) + 'px', borderRadius: '2px', outline: hi.includes(f) ? '2px solid var(--track)' : '1px solid var(--line)', outlineOffset: hi.includes(f) ? '1px' : '0' } });
    const g = c.getContext('2d'); if (o.draw) o.draw(g, f, c.width / VG.W); else g.drawImage(VG.frames()[f], 0, 0, c.width, c.height);
    return h('div', { class: 'vstack', style: { alignItems: 'center', gap: '1px' } }, c, h('span', { class: 'num', style: { fontSize: '10.5px', color: o.col ? o.col(f) : 'var(--dim)' } }, o.lab ? o.lab(f) : String(f)));
  }));
}
const vgEq = (s, fs = '13.5px') => h('span', { class: 'big-eq', style: { fontSize: fs }, html: s });
const vgNote = (s, mw = '900px') => h('span', { class: 'note', style: { maxWidth: mw }, html: s });
const nfmt = x => Math.round(x).toLocaleString('en-US');

/* 图 1.1　一次文生视频：文本编码 → 噪声潜变量 → 切块 → DiT 反复预测速度 → 积分 → VAE 解码 */
FIG.vgFlow = (st, fig) => {
  const L = VG.lat(), E = VG.eps(11), V = L.map((m, k) => m.map((v, i) => E[k][i] - v));
  const modRows = ['scale₁', 'shift₁', 'gate₁', 'scale₂', 'shift₂', 'gate₂'].map((t, i) => ({ fill: ['#e7dcf1', '#efe7f6'][i % 2] }));
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '提示词'), h('span', { class: 'tok', style: { fontSize: '13px' } }, '橙球向右落地，弹起一次')),
    link('umT5 编码器', '24 层 · 冻结', { kind: 'enc', stack: true }),
    cubeItem('文本特征', { w: 34, hgt: 62, d: 16, fill: '#f1dcc2', dims: { h: '512', w: '4096' } }, '有效约 10 行，其余补零', { 'data-f': '0' }),
    h('div', { style: { width: '48px' } }),
    h('div', { class: 'citem', 'data-s': '3' }, h('div', { class: 'cn' }, '噪声等级'), h('span', { class: 'tok', style: { fontFamily: 'var(--mono)' } }, 'σ')),
    at('3', null, link('时间 MLP', '正弦编码 → 6 组', { kind: 'mlp' })),
    cubeItem('调制参数', { w: 64, hgt: 42, d: 8, rows: modRows, dims: { h: '6', w: '1536' } }, '缩放 · 平移 · 门控 × 2', { 'data-s': '3', 'data-f': '3' }));
  const z0 = h('div', { class: 'citem', 'data-s': '4', 'data-f': '4' }, h('div', { class: 'cn', html: '潜变量 z<sub>0</sub>' }), latCube(L), h('div', { class: 'cnote' }, '图中只画 1 个通道'));
  const rowB = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '10px' } },
    h('div', { class: 'citem', 'data-s': '1', 'data-f': '1' }, h('div', { class: 'cn', html: '噪声 z<sub>1</sub> ~ N(0, I)' }), latCube(E), h('div', { class: 'cnote' }, '[16, 5, 16, 24]')),
    at('2', null, link('切块', '1×2×2 → 1536', { kind: 'lin', attrs: { 'data-f': '2' } })),
    cubeItem('视频 token', { w: 38, hgt: 68, d: 12, fill: '#c9d9ef', dims: { h: '480', w: '1536' } }, '5 × 8 × 12', { 'data-s': '2', 'data-f': '2' }),
    at('3', null, link('DiT', '30 层 · 读文本', { kind: 'llm', stack: true, attrs: { 'data-f': '3' } })),
    h('div', { class: 'citem', 'data-s': '3', 'data-f': '3' }, h('div', { class: 'cn' }, '速度 v'), latCube(V), h('div', { class: 'cnote' }, '还原成潜变量形状')),
    at('4', null, link('z ← z + Δσ·v', '× 50 步', { kind: 'op', attrs: { 'data-f': '4' } })), z0);
  const dec = net('VAE 解码器', '时间 ×4 · 空间 ×8', { kind: 'enc', attrs: { 'data-f': '5' } });
  const rowC = h('div', { class: 'cflow', 'data-s': '5', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'flex-end', marginTop: '2px' } },
    dec, car(), h('div', { class: 'citem', 'data-f': '5' }, h('div', { class: 'cn' }, '视频'), vidCube(), h('div', { class: 'cnote' }, '[3, 17, 128, 192]')));
  fig.wire(z0, dec, { s: '5', from: 'b', to: 't' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('div', { class: 'calc', style: { gap: '4px' } }, ...['橙', '球', '向', '右', '落', '地', '，', '弹', '起', '一次', '</s>'].map(t => h('span', { class: 'tok', style: { fontSize: '13px', minWidth: '26px' } }, t)), h('span', { class: 'note', style: { marginLeft: '8px' } }, '（切分只是示意）')),
    vgNote('umT5 是多语言 T5 的编码器（24 层，宽 4096）。每个 token 得到一个 4096 维向量，超出实际长度的位置补零到 512 行。它只算一次，后面 50 步去噪都读同一份文本特征；进入 DiT 前再由一个小 MLP 投影到 1536 维。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('T′ = 1 + (17 − 1) / 4 = 5　　H′ = 128 / 8 = 16　　W′ = 192 / 8 = 24　　→　z<sub>1</sub> 形状 [16, 5, 16, 24]，共 30,720 个数'),
    vgNote('推理时没有真实视频，只知道要生成的尺寸。按 VAE 的压缩规则算出潜变量形状，直接在这个形状上抽高斯噪声；随机种子决定这一块噪声，因而决定最终的视频。下一章解释 4 和 8 这两个倍数的来历。'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('每个 token = 1 × 2 × 2 个潜格 × 16 通道 = 64 个数　→　线性投影到 1536 维　　N = 5 × (16/2) × (24/2) = 480'),
    vgNote('实现上是一个核与步长都为 (1, 2, 2) 的 3D 卷积，一次完成取块和投影。480 个 token 就是 Transformer 的序列：之后的计算量主要由它决定。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('每层：自注意力（480 个视频 token 互相看）→ 交叉注意力（读 512 行文本）→ 前馈；σ 决定每层的缩放、平移和门控'),
    vgNote('这里的尺寸取 Wan2.1-T2V-1.3B：宽 1536、30 层、12 个头（每头 128 维）。最后一层后由输出头把每个 token 投回 64 个数，再拼回 [16, 5, 16, 24]。DiT 的输出不是视频，而是「当前这块潜变量该往哪个方向改」，即速度 v。'))));
  {
    const SG = VG.sig(50, 5), sl = h('input', { type: 'range', min: 0, max: 50, value: 0, style: { width: '220px' } }), lab = h('span', { class: 'num' }), pic = h('div');
    const upd = () => { const i = +sl.value, s = SG[i]; lab.innerHTML = `第 ${i} 步后　σ = ${fmt(s, 3)}`; pic.innerHTML = ''; pic.append(latCube(VG.mix(L, E, s), { w: 96, hgt: 64, d: 34 })); };
    sl.addEventListener('input', upd); upd();
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '拖动看去噪过程'), sl, lab), pic,
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        vgEq('z<sub>σ<sub>i+1</sub></sub> = z<sub>σ<sub>i</sub></sub> + (σ<sub>i+1</sub> − σ<sub>i</sub>) · v'),
        vgNote('σ 从 1（纯噪声）降到 0（干净），步长为负。网格用 shift = 5 拉向高噪声一端（第 3 章）：前 25 步 σ 只从 1 降到 0.83。这里假设网络已学好，v 恰为 ε − z<sub>0</sub>，所以中间状态是噪声和潜变量的线性混合。', '520px')))));
  }
  ins.append(at('5-5', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    filmstrip({ hi: [8], lab: f => f === 8 ? '8 落地' : String(f) }),
    vgEq('5 个潜时间格 → 1 + 4 × (5 − 1) = 17 帧；8 fps 播放：第 8 帧在 1.0 s 触地，最后一帧在 2.0 s'))));
  st.append(h('div', { class: 'vstack', style: { gap: '4px', display: 'inline-flex' } }, rowA, rowB, rowC), ins);
};

/* 图 2.1　视频 VAE 与切块：17 帧怎样变成 480 个 token，又怎样还原 */
FIG.vae = (st, fig) => {
  const L = VG.lat();
  const statCube = cube({ w: 48, hgt: 32, d: 26, fill: '#e9e0f2', stack: [0, 1, 2, 3, 4].map(k => ({ tex: texURL(L[k], 16, 24, { scale: 2.4 }) })), dims: { h: '16', w: '24', d: '5' } });
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem', 'data-f': '0,1' }, h('div', { class: 'cn' }, '视频 x'), vidCube(), h('div', { class: 'cnote' }, '[3, 17, 128, 192]')),
    at('1', null, link('编码器', '因果 3D 卷积', { kind: 'enc', stack: true, attrs: { 'data-f': '1,2' } })),
    h('div', { class: 'citem', 'data-s': '2', 'data-f': '2,3' }, h('div', { class: 'cn' }, '统计量'), statCube, h('div', { class: 'cnote', html: '32 通道 = μ 16 + log σ<sup>2</sup> 16' })),
    at('3', null, link('取 μ · 标准化', '(μ − m<sub>c</sub>) / s<sub>c</sub>', { kind: 'op', attrs: { 'data-f': '3' } })),
    h('div', { class: 'citem', 'data-s': '3', 'data-f': '3,4' }, h('div', { class: 'cn' }, '潜变量 z'), latCube(L), h('div', { class: 'cnote' }, '[16, 5, 16, 24]')),
    at('4', null, link('切块', 'Conv3d 1×2×2', { kind: 'lin', attrs: { 'data-f': '4' } })),
    cubeItem('token', { w: 36, hgt: 66, d: 12, fill: '#c9d9ef', dims: { h: '480', w: '1536' } }, '', { 'data-s': '4', 'data-f': '4' }));
  const rowB = h('div', { class: 'cflow', 'data-s': '5', style: { flexWrap: 'nowrap', gap: '0', marginTop: '6px', justifyContent: 'flex-end' } },
    cubeItem('DiT 输出', { w: 36, hgt: 66, d: 12, fill: '#c9d9ef', dims: { h: '480', w: '1536' } }, '', {}),
    link('输出头', '1536 → 64', { kind: 'lin', attrs: { 'data-f': '5' } }),
    cubeItem('每行 64 个数', { w: 22, hgt: 66, d: 10, fill: '#d9e6c9', dims: { h: '480', w: '64' } }, '', { 'data-f': '5' }),
    link('还原', 'reshape + 交换轴', { kind: 'op', attrs: { 'data-f': '5' } }),
    h('div', { class: 'citem', 'data-f': '5' }, h('div', { class: 'cn' }, '速度 v'), latCube(L.map(m => m.map(v => -v)), { fill: '#d9e6c9' }), h('div', { class: 'cnote' }, '[16, 5, 16, 24]')));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('[B, C, T, H, W] = [1, 3, 17, 128, 192]　→　3 × 17 × 128 × 192 = 1,253,376 个数；像素 x / 127.5 − 1 ∈ [−1, 1]'),
    vgNote('解码器读出的帧通常是 [T, H, W, C]，要先交换轴再送进网络；直接 reshape 会把颜色和时间混在一起。归一化区间也要和训练时一致。'))));
  {
    const out = h('span', { class: 'big-eq', style: { fontSize: '13.5px' } });
    const pick = T => { out.textContent = `T = ${T} 帧　→　T′ = 1 + (${T} − 1) / 4 = ${1 + (T - 1) / 4}`; };
    pick(17);
    ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '8px' } },
      h('div', { class: 'calc', style: { gap: '8px', flexWrap: 'nowrap' } }, ...VG.G.map((g, k) => h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px' } },
        filmstrip({ frames: g, w: 42 }), h('div', { style: { height: '4px', background: VG.GC[k], alignSelf: 'stretch', borderRadius: '2px' } }), h('span', { class: 'num', style: { color: VG.GC[k], fontSize: '12px' } }, `t′ = ${k}`)))),
      h('div', { class: 'calc', style: { gap: '10px' } }, seg(['17 帧', '33 帧', '81 帧', '121 帧'], i => pick([17, 33, 81, 121][i])), out),
      vgNote('时间卷积是因果的：只在左侧补零，位置 t 只读 t 及更早的帧。所以第 0 帧单独编码成第一格（它也能当作一张图片来编码），之后每 4 帧压成一格，帧数要满足 4k + 1。长视频分块编码时，每块把上一块末尾的特征缓存下来接着用，边界不会断开。'))));
  }
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('空间 128 / 8 = 16，192 / 8 = 24；时间 17 → 5；编码器最后一层输出 32 个通道'),
    vgEq('元素数：1,253,376 → 16 × 5 × 16 × 24 = 30,720，少 40.8 倍　＝ 256 × (3 / 16) × (4.25 / 5)'),
    vgNote('理想的 4 × 8 × 8 = 256 倍要打两个折扣：通道从 3 变成 16，首帧单独占一格（17 帧变成 5 格而不是 4.25 格）。这里画的潜变量是示意：用每个 8×8 块的橙色程度代替真实通道。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('32 通道 = μ（前 16）+ log σ<sup>2</sup>（后 16）　　z = (μ − m<sub>c</sub>) / s<sub>c</sub>　　例：μ = 5，m<sub>c</sub> = 1，s<sub>c</sub> = 2 → z = 2'),
    vgNote('训练 VAE 时从 N(μ, σ²) 里采样，推理时直接取均值 μ。每个通道再用一组固定的均值 m<sub>c</sub> 和标准差 s<sub>c</sub> 标准化，让潜变量的尺度接近标准高斯，和噪声的尺度相当；解码前先乘回来。'))));
  {
    const k = 2, m = L[k], cs = 11, c = h('canvas', { width: 24 * cs * 2, height: 16 * cs * 2, style: { width: 24 * cs + 'px', height: 16 * cs + 'px', border: '1px solid var(--line)' } });
    const g = c.getContext('2d'); g.scale(2, 2);
    let best = [0, 0, -1e9];
    for (let r = 0; r < 8; r++) for (let q = 0; q < 12; q++) { const s = m[2 * r * 24 + 2 * q] + m[2 * r * 24 + 2 * q + 1] + m[(2 * r + 1) * 24 + 2 * q] + m[(2 * r + 1) * 24 + 2 * q + 1]; if (s > best[2]) best = [r, q, s]; }
    for (let i = 0; i < 16; i++) for (let j = 0; j < 24; j++) { g.fillStyle = css(div(m[i * 24 + j], 2.4)); g.fillRect(j * cs, i * cs, cs, cs); }
    g.strokeStyle = '#ffffff'; g.lineWidth = .5; for (let i = 0; i <= 16; i++) { g.beginPath(); g.moveTo(0, i * cs); g.lineTo(24 * cs, i * cs); g.stroke(); } for (let j = 0; j <= 24; j++) { g.beginPath(); g.moveTo(j * cs, 0); g.lineTo(j * cs, 16 * cs); g.stroke(); }
    g.strokeStyle = '#33333399'; g.lineWidth = 1.2; for (let i = 0; i <= 16; i += 2) { g.beginPath(); g.moveTo(0, i * cs); g.lineTo(24 * cs, i * cs); g.stroke(); } for (let j = 0; j <= 24; j += 2) { g.beginPath(); g.moveTo(j * cs, 0); g.lineTo(j * cs, 16 * cs); g.stroke(); }
    const [r, q] = best; g.strokeStyle = '#d6336c'; g.lineWidth = 2.4; g.strokeRect(2 * q * cs, 2 * r * cs, 2 * cs, 2 * cs);
    g.strokeStyle = '#222'; g.lineWidth = 2; g.strokeRect(0, 0, 2 * cs, 2 * cs);
    const cells = [[2 * r, 2 * q], [2 * r, 2 * q + 1], [2 * r + 1, 2 * q], [2 * r + 1, 2 * q + 1]].map(([a, b]) => a * 24 + b), tok = (k * 8 + r) * 12 + q;
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `t′ = ${k} 这一格的 16 × 24 网格（粗线 = 2×2 块）`), c),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '660px' } },
        vgEq(`黑框（第一块）= 潜格 0, 1, 24, 25；红框（球）= 潜格 ${cells.join(', ')}`),
        vgEq(`红框的块坐标 (t′, r, c) = (${k}, ${r}, ${q})　→　token 序号 (${k} × 8 + ${r}) × 12 + ${q} = ${tok}`),
        vgEq('每块 4 格 × 16 通道 = 64 个数；5 × 8 × 12 = 480 个 token；480 × 64 = 30,720'),
        vgNote('同一块的 4 个格在展平后的内存里并不相邻（相差 1 和 24），不能把连续 4 个数直接 reshape 成一块，要按 (t, h, w) 恢复邻接关系再拼通道。', '660px')))));
  }
  ins.append(at('5-5', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('[480, 64] → reshape [5, 8, 12, 1, 2, 2, 16] → 交换轴 → [16, 5, 16, 24]　　块 (r, c) 内偏移 (u, v) → 潜格 (2r + u, 2c + v)'),
    vgNote('还原只是重排，没有可学习参数；可学习的是输出头。注意它还原的是速度 v，不是像素：VAE 解码只在 50 步全部走完后做一次。'))));
  st.append(h('div', { class: 'vstack', style: { gap: '4px', display: 'inline-flex' } }, rowA, rowB), ins);
};

/* 图 2.2　序列长度计算器：分辨率、帧数、VAE 倍率 → token 数与注意力配对数 */
FIG.seqlen = (st, fig) => {
  const RES = [[192, 128, '192×128（本书例子）'], [832, 480, '832×480'], [1280, 720, '1280×720'], [1280, 704, '1280×704']];
  const FR = [17, 49, 81, 121], VAE = [{ n: 'Wan2.1 VAE · 4×8×8 · 16 通道', t: 4, s: 8, c: 16 }, { n: 'Wan2.2 VAE · 4×16×16 · 48 通道', t: 4, s: 16, c: 48 }];
  let ri = 1, fi = 2, vi = 0;
  const out = h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } });
  const draw = () => {
    const [W, H] = RES[ri], T = FR[fi], v = VAE[vi], Tp = 1 + (T - 1) / v.t, Hp = H / v.s, Wp = W / v.s;
    const ok = Hp % 2 === 0 && Wp % 2 === 0 && Number.isInteger(Hp) && Number.isInteger(Wp);
    const N = Tp * Math.floor(Hp / 2) * Math.floor(Wp / 2), base = 32760;
    out.innerHTML = '';
    const bw = Math.max(2, Math.min(360, N / 120000 * 360));
    out.append(
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '潜变量'), cube({ w: Math.max(18, Wp / 2), hgt: Math.max(12, Hp / 2), d: Math.max(6, Tp * 1.2), fill: '#d8cbe6', dims: { h: String(Hp), w: String(Wp), d: String(Tp) } }), h('div', { class: 'cnote' }, `${v.c} 通道`)),
      h('div', { class: 'vstack', style: { gap: '6px' } },
        vgEq(`T′ = 1 + (${T} − 1) / ${v.t} = ${Tp}　　H′ = ${H} / ${v.s} = ${Hp}　　W′ = ${W} / ${v.s} = ${Wp}`),
        ok ? vgEq(`token 数 N = ${Tp} × ${Hp / 2} × ${Wp / 2} = <b>${nfmt(N)}</b>　　每个头每层的注意力配对 N² = ${(N * N).toExponential(2).replace('e+', ' × 10^')}`)
          : vgEq(`<span style="color:#c0392b">${Hp} 或 ${Wp} 不能被 2 整除：1×2×2 切块放不下。Wan2.2-5B 因此把 720p 定为 1280×704。</span>`),
        ok ? h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, 'N 的相对大小'), h('div', { style: { width: bw + 'px', height: '10px', background: 'var(--accent)', borderRadius: '2px' } }), h('span', { class: 'num' }, `${fmt(N / base, 2)} × 「480p · 81 帧 · Wan2.1」`)) : null,
        vgNote('注意力的计算量随 N² 增长：帧数翻倍，注意力约变成 4 倍。更强的 VAE 压缩（Wan2.2 的 16×16）把空间 token 减到四分之一，注意力减到约十六分之一，代价是每个潜格要装下更多信息（48 个通道）。', '620px')));
  };
  st.append(h('div', { class: 'vstack', style: { gap: '8px' } },
    h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl' }, '分辨率'), seg(RES.map(r => r[2]), i => { ri = i; draw(); }, ri)),
    h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl' }, '帧数'), seg(FR.map(f => f + ' 帧'), i => { fi = i; draw(); }, fi), h('span', { class: 'lbl', style: { marginLeft: '14px' } }, 'VAE'), seg(VAE.map(v => v.n), i => { vi = i; draw(); }, vi)),
    out));
  draw();
};

/* 图 1.2　去噪过程中的变化：直接解码的 z、网络对终点的猜测 x̂₀、σ 与两个分量随步数怎样变 */
FIG.denoise = (st, fig) => {
  const L = VG.lat(), E = VG.eps(11), SG = VG.sig(50, 5), FR = [0, 2, 4, 6, 8, 10, 12, 14, 16], TW = 96, TH = 64, CW = 62;
  const gid = f => VG.G.findIndex(g => g.includes(f)), xs = [...Array(51).keys()];
  // 噪声活在潜空间：每个潜时间格一块 24×16 的彩色噪声，放大到画面尺寸，所以同一格的 4 帧共用同一块噪声
  const r = vgRng(31);
  const noiseC = VG.G.map(() => { const c = document.createElement('canvas'); c.width = 24; c.height = 16; const g = c.getContext('2d'), im = g.createImageData(24, 16); for (let i = 0; i < 384; i++) im.data.set([...[0, 1, 2].map(() => Math.max(0, Math.min(255, 128 + 70 * vgGauss(r)))), 255], i * 4); g.putImageData(im, 0, 0); return c; });
  const bg = document.createElement('canvas'); bg.width = VG.W; bg.height = VG.H; vgDraw(bg.getContext('2d'), 0, 1, { p: [-100, -100] });
  const comp = document.createElement('canvas'); comp.width = VG.W; comp.height = VG.H; const cg = comp.getContext('2d');
  const blurInto = (src, g, kb) => {                // 逐级减半缩小再放大 = 低通模糊（不依赖 ctx.filter）
    const tw = Math.max(3, Math.round(VG.W / kb)), th = Math.max(2, Math.round(VG.H / kb));
    let cur = src, cw = VG.W, ch = VG.H;
    while (cw / 2 >= tw) { const n = document.createElement('canvas'); n.width = Math.round(cw / 2); n.height = Math.round(ch / 2); n.getContext('2d').drawImage(cur, 0, 0, n.width, n.height); cur = n; cw = n.width; ch = n.height; }
    const n = document.createElement('canvas'); n.width = tw; n.height = th; const ng = n.getContext('2d'); ng.imageSmoothingQuality = 'high'; ng.drawImage(cur, 0, 0, tw, th);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(n, 0, 0, TW, TH);
  };
  const mkRow = () => FR.map(() => h('canvas', { width: TW, height: TH, style: { width: CW + 'px', height: Math.round(CW / 1.5) + 'px', borderRadius: '2px', border: '1px solid var(--line)' } }));
  const rowZ = mkRow(), rowX = mkRow();
  const drawZ = s => rowZ.forEach((c, k) => { const g = c.getContext('2d'), f = FR[k]; g.globalAlpha = 1; g.drawImage(VG.frames()[f], 0, 0, TW, TH); g.globalAlpha = s; g.drawImage(noiseC[gid(f)], 0, 0, TW, TH); g.globalAlpha = 1; });
  const drawX = s => {                              // 模拟真实网络：高噪声时只能猜「所有可能视频的平均」，越往后越清楚
    const kb = 1 + 20 * s * s, a = Math.min(1, .08 + (1 - s) * 2.2);
    rowX.forEach((c, k) => { cg.globalAlpha = 1; cg.drawImage(bg, 0, 0); cg.globalAlpha = a; cg.drawImage(VG.frames()[FR[k]], 0, 0); cg.globalAlpha = 1; blurInto(comp, c.getContext('2d'), kb); });
  };
  // 两个被跟踪的分量：t′ = 2 里球所在的格，和左上角的天空
  let ib = 0; L[2].forEach((v, i) => { if (v > L[2][ib]) ib = i; });
  const isky = 2, path = i0 => SG.map(s => (1 - s) * L[2][i0] + s * E[2][i0]), PB = path(ib), PS = path(isky);
  const lo = Math.floor(Math.min(...PB, ...PS) * 2) / 2 - .5, hi = Math.ceil(Math.max(...PB, ...PS) * 2) / 2 + .5;
  const cube_ = h('div'), chS = h('div'), chC = h('div');
  const lab = h('span', { class: 'big-eq', style: { fontSize: '13.5px', minWidth: '360px' } });
  const sl = h('input', { type: 'range', min: 0, max: 50, value: 0, style: { width: '260px' } });
  let I = 0, timer = null;
  const upd = i => {
    I = i; sl.value = i; const s = SG[i], ds = i ? SG[i] - SG[i - 1] : 0;
    lab.innerHTML = `第 ${i} / 50 步　σ = ${fmt(s, 3)}　本步 Δσ = ${i ? fmt(ds, 3) : '—'}`;
    drawZ(s); drawX(s);
    cube_.innerHTML = ''; cube_.append(h('div', { class: 'citem' }, h('div', { class: 'cn', html: 'z<sub>σ</sub>（1 个通道）' }), latCube(VG.mix(L, E, s), { w: 66, hgt: 44, d: 26 })));
    chS.innerHTML = ''; chS.append(h('span', { class: 'lbl' }, 'σ 随步数（shift = 5）'), vgPlot({ w: 230, h: 140, xr: [0, 50], yr: [0, 1], xt: [0, 25, 50], yt: [0, .5, 1], xl: '步', series: [{ x: xs, y: SG, c: '#ddd' }, { x: xs.slice(0, i + 1), y: SG.slice(0, i + 1), c: '#8a2b1f' }], pts: [[i, s, '', '#8a2b1f']] }));
    chC.innerHTML = ''; chC.append(h('span', { class: 'lbl' }, '两个分量的取值'), vgPlot({ w: 230, h: 140, xr: [0, 50], yr: [lo, hi], xt: [0, 25, 50], yt: [lo, 0, hi], zero: true, xl: '步',
      series: [{ x: xs, y: PB, c: '#f2c9c2', dash: '3 3' }, { x: xs, y: PS, c: '#c6d6ea', dash: '3 3' }, { x: xs.slice(0, i + 1), y: PB.slice(0, i + 1), c: '#c0392b' }, { x: xs.slice(0, i + 1), y: PS.slice(0, i + 1), c: '#2f62a8' }],
      pts: [[i, PB[i], i > 40 ? '' : '球', '#c0392b', -4], [i, PS[i], i > 40 ? '' : '天空', '#2f62a8', 20]] }));
  };
  const stop = () => { clearInterval(timer); timer = null; btn.textContent = '▶ 连续走 50 步'; };
  const btn = h('button', { class: 'play', style: { padding: '4px 12px' }, onclick: () => { if (timer) return stop(); if (I >= 50) upd(0); btn.textContent = '❚❚ 暂停'; timer = setInterval(() => { if (I >= 50) return stop(); upd(I + 1); }, 50); } }, '▶ 连续走 50 步');
  sl.addEventListener('input', () => { stop(); upd(+sl.value); });
  const rowLab = (t) => h('span', { class: 'lbl', style: { width: '150px', whiteSpace: 'normal', lineHeight: '1.35' }, html: t });
  const strip = (lb, cs) => h('div', { class: 'calc', style: { gap: '3px', flexWrap: 'nowrap' } }, rowLab(lb), ...cs);
  const idx = h('div', { class: 'calc', style: { gap: '3px', flexWrap: 'nowrap' } }, h('span', { style: { width: '150px' } }), ...FR.map(f => h('span', { class: 'num', style: { width: CW + 2 + 'px', textAlign: 'center', fontSize: '10.5px', color: VG.GC[gid(f)] } }, `帧 ${f}`)));
  st.append(h('div', { class: 'vstack', style: { gap: '8px' } },
    h('div', { class: 'calc', style: { gap: '12px' } }, btn, sl, lab),
    strip('把此刻的 z<sub>σ</sub><br>直接解码', rowZ),
    strip('网络此刻的猜测<br>x̂<sub>0</sub> = z<sub>σ</sub> − σ·v̂', rowX), idx,
    h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start', marginTop: '4px' } }, cube_, h('div', { class: 'vstack' }, chS), h('div', { class: 'vstack' }, chC),
      vgNote('每一步都同时改整段 17 帧。上排：噪声住在潜空间，同一潜时间格（同色帧号）的 4 帧共用一块噪声，随 σ 线性褪去。下排：高噪声时网络只能猜出所有符合提示的视频的平均，于是先有天空和地面，再有一团模糊的球，最后才有清楚的边缘。右图：每个分量沿直线从噪声值走到终点，但 shift 让前面的步子很小，所以按步数看是一条弯线。', '260px'))));
  upd(0);
  const CK = [0, 25, 40, 47, 50];
  return { step: k => { stop(); upd(CK[k]); } };
};
