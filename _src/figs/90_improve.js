/* ===== 第五部分：关键改进算法（一）=====
   贯穿第一部分的句子「一只小猫的叫声是“」与 Qwen3-VL-2B 的真实配置：28 层、16 个查询头、8 组 KV、每头 128 维。
   FlashAttention 用第 20 层第 13 号头的 7 个真实注意力分数与真实 v；MoE 的输入是 7 个 token 的真实隐状态，路由器权重为随机示意。 */
function ipPlot(o) {
  const NS = 'http://www.w3.org/2000/svg', W = o.w || 300, H = o.h || 170, L = o.padL || 44, R = o.padR || 14, T = o.yl ? 24 : 12, B = 28;
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const [x0, x1] = o.xr, [y0, y1] = o.yr, X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  add('line', { x1: L, y1: H - B, x2: W - R, y2: H - B, stroke: '#9aa3ab' }); add('line', { x1: L, y1: T, x2: L, y2: H - B, stroke: '#9aa3ab' });
  for (const v of o.yt || [y0, y1]) add('text', { x: L - 5, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#7b8590' }, o.ytf ? o.ytf(v) : v);
  for (const v of o.xt || [x0, x1]) add('text', { x: X(v), y: H - B + 14, 'text-anchor': 'middle', 'font-size': 11, fill: '#7b8590' }, o.xtf ? o.xtf(v) : v);
  if (o.xl) add('text', { x: W - R, y: H - 2, 'text-anchor': 'end', 'font-size': 11.5, fill: '#5b6670' }, o.xl);
  if (o.yl) add('text', { x: L - 4, y: 12, 'font-size': 11.5, fill: '#5b6670' }, o.yl);
  for (const [y, t, c] of o.hl || []) { add('line', { x1: L, y1: Y(y), x2: W - R, y2: Y(y), stroke: c || '#d6336c', 'stroke-dasharray': '4 3' }); if (t) add('text', { x: W - R - 2, y: Y(y) - 4, 'text-anchor': 'end', 'font-size': 11, fill: c || '#d6336c' }, t); }
  for (const s of o.series || []) {
    if (s.bars) s.x.forEach((x, i) => add('rect', { x: X(x) - s.bw / 2, y: Math.min(Y(s.y[i]), Y(0)), width: s.bw, height: Math.abs(Y(s.y[i]) - Y(0)), fill: s.c, 'fill-opacity': s.op ?? 1 }));
    else add('polyline', { points: s.x.map((x, i) => `${X(x)},${Y(s.y[i])}`).join(' '), fill: 'none', stroke: s.c, 'stroke-width': s.w || 2, 'stroke-dasharray': s.dash || '' });
    if (s.label) { const i = s.lx ?? s.x.length - 1; add('text', { x: X(s.x[i]) + (s.ldx || 4), y: Y(s.y[i]) + (s.ldy || -4), 'font-size': 11.5, 'font-weight': 600, fill: s.c }, s.label); }
  }
  for (const [x, y, t, c, dy] of o.pts || []) { add('circle', { cx: X(x), cy: Y(y), r: 3.6, fill: '#fff', stroke: c || '#8a2b1f', 'stroke-width': 1.8 }); if (t) add('text', { x: X(x) + 6, y: Y(y) - 6 + (dy || 0), 'font-size': 11.5, fill: c || '#8a2b1f' }, t); }
  return svg;
}
const ipEq = (s, fs = '13.5px') => h('span', { class: 'big-eq', style: { fontSize: fs }, html: s });
const ipNote = (s, mw = '900px') => h('span', { class: 'note', style: { maxWidth: mw }, html: s });
const nf = x => Math.round(x).toLocaleString('en-US');
const kbf = b => b >= 1048576 ? fmt(b / 1048576, 2) + ' MB' : fmt(b / 1024, b < 10240 ? 1 : 0) + ' KB';
function barRows(items, o = {}) {                  // 横向条形：[{t, v, c, hi}]
  const mx = o.max || Math.max(...items.map(d => d.v));
  return h('div', { style: { display: 'grid', gridTemplateColumns: `${o.lw || 110}px ${o.bw || 260}px auto`, gap: '4px 8px', alignItems: 'center' } },
    ...items.flatMap(d => [h('span', { class: 'lbl', style: { color: d.hi ? 'var(--accent)' : 'var(--sub)', textAlign: 'right' } }, d.t),
      h('div', { style: { width: Math.max(2, d.v / mx * (o.bw || 260)) + 'px', height: '12px', borderRadius: '2px', background: d.c || (d.hi ? 'var(--accent)' : '#b9c2cb') } }),
      h('span', { class: 'num', style: { fontSize: '12px', fontWeight: d.hi ? 700 : 400 } }, o.f ? o.f(d.v) : d.v)]));
}

/* 伪代码块：hi 中的行标亮 */
function codeBlock(lines, hi = [], o = {}) {
  const esc = t => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const html = lines.map((l, i) => { const m = l.match(/^(.*?)(\s+#.*)?$/), body = esc(m[1]), cm = m[2] ? `<span style="color:#7b8590">${esc(m[2])}</span>` : '';
    return hi.includes(i) ? `<span style="background:#fde8ef;display:inline-block;width:100%">${body}${cm}</span>` : body + cm; }).join('\n');
  return h('pre', { class: 'json', style: { maxWidth: o.mw || '980px', fontSize: '12px', lineHeight: '1.6', padding: '6px 10px' }, html });
}
const kvCode = (nkv) => {
  const g = 16 / nkv, L = [
    `# x: [B, T, 2048]   n_q = 16 个查询头，d_h = 128，n_kv = ${nkv} 组 K、V`,
    `q = (x @ W_q).view(B, T, 16, 128)              # W_q: [2048, 16×128]`,
    `k = (x @ W_k).view(B, T, ${nkv}, 128)${' '.repeat(Math.max(1, 15 - String(nkv).length))}# W_k: [2048, ${nkv}×128]`,
    `v = (x @ W_v).view(B, T, ${nkv}, 128)`,
    `q, k = rope(q, pos), rope(k, pos)`,
    `k, v = kv_cache.append(k, v)                   # 缓存 2 × [B, T_all, ${nkv}, 128]，每层每 token ${2 * nkv * 128} 个数`];
  if (g > 1) L.push(`k = k.repeat_interleave(${g}, dim=2)             # 每 ${g} 个查询头共用一组 → [B, T_all, 16, 128]`, `v = v.repeat_interleave(${g}, dim=2)`);
  L.push(`o = softmax(q @ k.transpose(-1, -2) / sqrt(128) + mask) @ v   # 16 个头各算各的`, `y = o.reshape(B, T, 2048) @ W_o`);
  const hi = nkv === 16 ? [] : [2, 3, 5, 6, 7];
  return { L, hi };
};

/* 图 21.1　KV 缓存的四种做法：同一个模型尺寸，点选对比 */
FIG.kvVariants = (st, fig) => {
  const M = ND('llm.meta'), NL = M.layers, NQ = M.heads, DH = M.dh;
  const kvB = g => 2 * NL * g * DH * 2, mlaB = NL * (512 + 64) * 2;
  const V = [
    { n: 'MHA', g: NQ, kvName: 'W<sub>K</sub>、W<sub>V</sub>', kvSub: `2048 → 16 × 128（各一份）`, cacheName: 'K、V：16 组' },
    { n: 'MQA', g: 1, kvName: 'W<sub>K</sub>、W<sub>V</sub>', kvSub: '2048 → 1 × 128', cacheName: 'K、V：1 组' },
    { n: 'GQA', g: M.kvheads, kvName: 'W<sub>K</sub>、W<sub>V</sub>', kvSub: '2048 → 8 × 128', cacheName: 'K、V：8 组' },
    { n: 'MLA', g: 0, kvName: 'W<sub>DKV</sub> + W<sub>KR</sub>', kvSub: '2048 → 512 + 64', cacheName: '潜向量 c + k<sup>R</sup>' },
  ];
  const bytes = v => v.g ? kvB(v.g) : mlaB;
  const GC = ['#2b8a3e', '#1c6fd6', '#7a3fd6', '#c26a12', '#8a2b1f', '#0b7285', '#a61e4d', '#5c940d', '#364fc7', '#e67700', '#862e9c', '#087f5b', '#c92a2a', '#495057', '#1864ab', '#d9480f'];
  const headMap = (v, W = 420) => {
    const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg'), H = 112; svg.setAttribute('width', W); svg.setAttribute('height', H);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    const qx = i => 40 + i * (W - 80) / (NQ - 1);
    add('text', { x: 0, y: 18, 'font-size': 11.5, fill: '#5b6670' }, 'Q 头'); add('text', { x: 0, y: 96, 'font-size': 11.5, fill: '#5b6670' }, v.g ? 'KV' : '缓存');
    if (v.g) {
      const kx = j => v.g === 1 ? W / 2 : 40 + j * (W - 80) / (v.g - 1);
      for (let i = 0; i < NQ; i++) { const j = Math.floor(i / (NQ / v.g)); add('line', { x1: qx(i), y1: 22, x2: kx(j), y2: 82, stroke: GC[j % 16], 'stroke-opacity': .6 }); }
      for (let j = 0; j < v.g; j++) add('rect', { x: kx(j) - 9, y: 82, width: 18, height: 18, rx: 2, fill: GC[j % 16] });
    } else {
      for (let i = 0; i < NQ; i++) add('line', { x1: qx(i), y1: 22, x2: W / 2, y2: 80, stroke: '#8a2b1f', 'stroke-opacity': .35 });
      add('rect', { x: W / 2 - 70, y: 80, width: 108, height: 20, rx: 3, fill: '#8a2b1f' }); add('text', { x: W / 2 - 16, y: 94, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#fff' }, 'c：512 维');
      add('rect', { x: W / 2 + 42, y: 80, width: 30, height: 20, rx: 3, fill: '#c26a12' }); add('text', { x: W / 2 + 57, y: 94, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#fff' }, 'k^R');
    }
    for (let i = 0; i < NQ; i++) add('rect', { x: qx(i) - 7, y: 8, width: 14, height: 14, rx: 2, fill: v.g ? GC[Math.floor(i / (NQ / v.g)) % 16] : '#2b8a3e', 'fill-opacity': .85 });
    return svg;
  };
  const bars = k => barRows(V.map((v, i) => ({ t: v.n + (i === 2 ? '（本模型）' : ''), v: bytes(v), hi: i === k })), { f: kbf, lw: 110, bw: 240 });
  const panels = [
    () => ipNote('每个查询头都有自己的一组 K、V。表达力最强，缓存也最大：32K 上下文时一条序列要 7 GB，已经超过模型权重本身（约 4.3 GB）。GPT-3、LLaMA-1、LLaMA-2-7B 用它。', '420px'),
    () => ipNote('16 个头共用一组 K、V，缓存降到 1/16。PaLM、Falcon 用过。所有头只能从同一份 K、V 里读，质量有可见的损失，训练也更容易不稳定，所以后来折中成 GQA。', '420px'),
    () => {
      const out = h('div');
      const pick = g => { out.innerHTML = ''; out.append(ipEq(`${g} 组：28 层 × 2 × ${g} × 128 × 2 B = ${kbf(kvB(g))} / token；32K 上下文 ${fmt(kvB(g) * 32768 / 2 ** 30, 2)} GB`)); };
      pick(8);
      return h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '580px' } }, h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, 'KV 组数'), seg(['1', '2', '4', '8', '16'], i => pick([1, 2, 4, 8, 16][i]), 3)), out,
        ipNote('每 2 个查询头共用一组 K、V。从 MHA 检查点出发，把同组的 K、V 头取平均再继续训练约 5% 的步数（uptraining）就能得到，质量接近 MHA。LLaMA-2-70B、LLaMA-3、Mistral、Qwen2/3 都用它。', '460px'));
    },
    () => {
      const v3 = 61 * 576 * 2, v3mha = 61 * 128 * (192 + 128) * 2;
      return ipNote(`不缓存 K、V，而是缓存一个 512 维的潜向量 c 和一个所有头共享的 64 维 RoPE 键：每层 576 个数。按本模型 28 层算每 token ${kbf(mlaB)}，接近 MQA；但每个头仍有自己的 K、V（由 c 上投影得到），质量与 MHA 相当。DeepSeek-V3（61 层、128 头）每 token ${kbf(v3)}，同尺寸的 MHA 要 ${kbf(v3mha)}，相差约 ${Math.round(v3mha / v3)} 倍。DeepSeek-V2/V3/R1、Kimi K2 用它。`, '440px');
    },
  ];
  const codeOf = v => {
    if (v.g) { const c = kvCode(v.g); return h('div', { class: 'vstack', style: { gap: '4px', marginTop: '10px' } }, h('span', { class: 'lbl' }, v.g === 16 ? '伪代码（下面三种只改 n_kv）' : `伪代码：与 MHA 不同的行已标亮（n_kv = ${v.g}）`), codeBlock(c.L, c.hi),
      v.g < 16 ? h('span', { class: 'note' }, 'repeat_interleave 只为说明「谁和谁共用」；FlashAttention 等注意力核直接按组读同一份 K、V，不会真的复制。') : null); }
    return h('div', { class: 'vstack', style: { gap: '4px', marginTop: '10px' } }, h('span', { class: 'lbl' }, '伪代码：缓存的不是 K、V，而是潜向量和共享的位置键（完整写法见图 21.2）'),
      codeBlock([`c_kv = x @ W_dkv                          # [B, T, 512]   ← 缓存`, `k_r  = rope(x @ W_kr, pos)                # [B, T, 64]    ← 缓存，16 个头共用`, `c_kv, k_r = cache.append(c_kv, k_r)       # 每层每 token 512 + 64 = 576 个数`,
        `# 训练时：k = (c_kv @ W_uk).view(B, T_all, 16, 128)，v = (c_kv @ W_uv).view(...)`, `# 推理时：把 W_uk 吸收进查询、W_uv 吸收进输出，K、V 不再显式算出`], [0, 1, 2]));
  };
  const wrap = h('div', { class: 'gstack' });
  V.forEach((v, k) => {
    const f = String(k);
    const sk = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'center' } },
      cubeItem('当前 token x', { w: 74, hgt: 12, d: 8, fill: '#c9d9ef', dims: { w: '2048' } }), car(),
      h('div', { class: 'vstack', style: { gap: '10px' } },
        h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, net('W<sub>Q</sub>', '2048 → 16 × 128', { kind: 'lin' }), car(), cubeItem('Q：16 个头', { w: 60, hgt: 12, d: 22, slices: 16, fill: 'var(--q)', dims: { w: '128', d: '16' } })),
        h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, net(v.kvName, v.kvSub, { kind: 'lin', attrs: { 'data-f': f } }), car(),
          cubeItem(v.cacheName, v.g ? { w: 60, hgt: 12, d: Math.max(4, 22 * v.g / 16), slices: v.g > 1 ? v.g : 0, fill: 'var(--k)', dims: { w: '128', d: String(v.g) } } : { w: 60 * 576 / 512, hgt: 12, d: 4, fill: '#8a2b1f', dims: { w: '576' } }, '', { 'data-f': f }))),
      car(), h('div', { class: 'citem', 'data-f': f }, h('div', { class: 'cn' }, '每 token 缓存（28 层）'), cube({ w: Math.max(6, bytes(v) / kvB(16) * 120), hgt: 16, d: 10, fill: '#e7d3cf', dims: { w: kbf(bytes(v)) } })));
    const el = at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '8px' } }, sk,
      h('div', { class: 'insets', style: { marginTop: '4px' } }, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
        h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '查询头与 K、V 的对应'), headMap(v, 380)),
        h('div', { class: 'vstack', style: { gap: '10px' } }, bars(k), panels[k]()))), codeOf(v)));
    el.style.gridArea = '1/1'; wrap.append(el);
  });
  st.append(wrap);
};

/* 图 21.2　MLA：缓存潜向量，把上投影吸收进 W_Q 与 W_O */
FIG.mlaAbsorb = (st, fig) => {
  const top = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    cubeItem('h<sub>t</sub>', { w: 74, hgt: 12, d: 8, fill: '#c9d9ef', dims: { w: '2048' } }, '当前 token', { 'data-f': '0' }),
    link('W<sub>DKV</sub>', '2048 → 512 · 下投影', { kind: 'lin', attrs: { 'data-f': '0' } }),
    cubeItem('c<sub>t</sub>', { w: 60, hgt: 12, d: 8, fill: '#8a2b1f', dims: { w: '512' } }, '<b>缓存</b>', { 'data-f': '0,2' }),
    at('1', null, link('W<sub>UK</sub>、W<sub>UV</sub>', '512 → 16 × 128 · 上投影', { kind: 'lin', attrs: { 'data-f': '1' } })),
    h('div', { class: 'gstack' },
      at('1-1', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '6px', gridArea: '1/1' } },
        cubeItem('K<sup>C</sup>：16 头', { w: 60, hgt: 12, d: 22, slices: 16, fill: 'var(--k)', dims: { w: '128', d: '16' } }, '', { 'data-f': '1' }),
        cubeItem('V：16 头', { w: 60, hgt: 12, d: 22, slices: 16, fill: 'var(--v)', dims: { w: '128', d: '16' } }, '', { 'data-f': '1' }))),
      at('2', null, h('div', { class: 'citem', style: { gridArea: '1/1', justifyContent: 'center' }, 'data-f': '2' }, h('div', { class: 'cn' }, '不必显式算出'), h('span', { class: 'note', html: 'W<sub>UK</sub> 并入 W<sub>Q</sub>，W<sub>UV</sub> 并入 W<sub>O</sub>' })))));
  const bot = h('div', { class: 'cflow', 'data-s': '3', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('div', { style: { width: '98px' } }),
    link('W<sub>KR</sub> + RoPE', '2048 → 64', { kind: 'lin', attrs: { 'data-f': '3' } }),
    cubeItem('k<sup>R</sup><sub>t</sub>', { w: 18, hgt: 12, d: 8, fill: '#c26a12', dims: { w: '64' } }, '<b>缓存</b> · 16 个头共用', { 'data-f': '3' }),
    h('span', { class: 'note', style: { marginLeft: '16px', maxWidth: '420px' }, html: '位置信息单独走这 64 维：score = q<sup>C</sup>·k<sup>C</sup> + q<sup>R</sup>·k<sup>R</sup>' }));
  // 手算：d_c = 3，d_h = 2
  const q = [1, 2], Wuk = [[1, 0, 2], [0, 1, 1]], c = [.5, -1, 2];
  const k = Wuk.map(r => r.reduce((s, w, j) => s + w * c[j], 0)), qk = q[0] * k[0] + q[1] * k[1];
  const qt = [0, 1, 2].map(j => q[0] * Wuk[0][j] + q[1] * Wuk[1][j]), qtc = qt.reduce((s, x, j) => s + x * c[j], 0);
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('c<sub>t</sub> = W<sub>DKV</sub> h<sub>t</sub>（512 维）　k<sup>R</sup><sub>t</sub> = RoPE(W<sub>KR</sub> h<sub>t</sub>)（64 维）　每层缓存 512 + 64 = 576 个数'),
    ipEq('对比本模型每层：GQA 2 × 8 × 128 = 2,048 个数；MHA 2 × 16 × 128 = 4,096 个数'),
    ipNote('思路和 LoRA 一样：K、V 的信息其实落在一个低维子空间里，于是只存这个子空间里的坐标 c。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('k<sup>C</sup><sub>t,i</sub> = W<sub>UK,i</sub> c<sub>t</sub>　　v<sub>t,i</sub> = W<sub>UV,i</sub> c<sub>t</sub>　　（i = 1 … 16，每个头有自己的上投影）'),
    ipNote('训练时可以这样显式算。但推理时若每一步都把所有历史 token 的 c 上投影回 16 个头的 K、V，就把省下的显存又换成了计算和带宽。'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`手算（d<sub>c</sub> = 3，d<sub>h</sub> = 2）：q = [1, 2]，W<sub>UK</sub> = [[1, 0, 2], [0, 1, 1]]，c = [0.5, −1, 2]`),
    ipEq(`先还原 k = W<sub>UK</sub> c = [${k.join(', ')}]，q·k = ${qk}　　先吸收 q̃ = W<sub>UK</sub><sup>T</sup> q = [${qt.join(', ')}]，q̃·c = ${qtc}`),
    ipEq('输出：Σ<sub>t</sub> w<sub>t</sub> W<sub>UV</sub> c<sub>t</sub> = W<sub>UV</sub> (Σ<sub>t</sub> w<sub>t</sub> c<sub>t</sub>)，W<sub>UV</sub> 与 W<sub>O</sub> 相乘后合成一个矩阵'),
    ipNote('q<sup>T</sup>(W<sub>UK</sub> c) = (W<sub>UK</sub><sup>T</sup> q)<sup>T</sup> c：矩阵乘法的结合律。每个头先把查询变换到 512 维的潜空间，再直接和缓存的 c 做点积，K、V 从不显式出现。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('若直接对 k = W<sub>UK</sub> c 做 RoPE：q<sup>T</sup> R<sub>m</sub><sup>T</sup> R<sub>n</sub> W<sub>UK</sub> c = q<sup>T</sup> R<sub>n−m</sub> W<sub>UK</sub> c'),
    ipNote('中间夹着一个随相对位置变化的旋转矩阵，W<sub>UK</sub> 就没法预先并进 W<sub>Q</sub> 了。解决办法是解耦：内容部分（C）不加位置、可以吸收；另开 64 维的 q<sup>R</sup>、k<sup>R</sup> 专门加 RoPE，k<sup>R</sup> 由所有头共用，也放进缓存。'))));
  const cRe = [
    `# x: [B, T, 2048]   H = 16 个头，d_h = 128，d_c = 512，d_R = 64（DeepSeek-V3 为 128 个头）`,
    `c_kv = x @ W_dkv                               # [B, T, 512]   ← 缓存`,
    `k_r  = rope(x @ W_kr, pos)                     # [B, T, 64]    ← 缓存，所有头共用`,
    `c_kv, k_r = cache.append(c_kv, k_r)`,
    `q_c = (x @ W_q).view(B, T, H, 128)             # 查询的内容部分（DeepSeek 对 q 也先降维再升回）`,
    `q_r = rope((x @ W_qr).view(B, T, H, 64), pos)  # 查询的位置部分`,
    `k_c = (c_kv @ W_uk).view(B, T_all, H, 128)     # 显式还原每个头的 K`,
    `v   = (c_kv @ W_uv).view(B, T_all, H, 128)     # 显式还原每个头的 V`,
    `s = (q_c @ k_c.T + q_r @ k_r.T) / sqrt(128 + 64)   # k_r 广播到 H 个头`,
    `o = softmax(s + mask) @ v`,
    `y = o.reshape(B, T, H * 128) @ W_o`];
  const cAb = [
    `Wuk = W_uk.view(512, H, 128);  Wuv = W_uv.view(512, H, 128)   # 离线变形，可直接并进 W_q 与 W_o`,
    `q_lat = einsum('bthd,chd->bthc', q_c, Wuk)     # 每个头的查询先变到 512 维潜空间`,
    `s = (q_lat @ c_kv.T + q_r @ k_r.T) / sqrt(128 + 64)   # 直接和缓存的 c_kv 点积，K 从不出现`,
    `o_lat = softmax(s + mask) @ c_kv               # [B, T, H, 512]：在潜空间里加权求和，V 也不出现`,
    `o = einsum('bthc,chd->bthd', o_lat, Wuv)       # 再升回每个头的 128 维`,
    `y = o.reshape(B, T, H * 128) @ W_o`];
  const cRo = [
    `# 若把 RoPE 直接加在还原出的 K 上：`,
    `k_c = rope((c_kv @ W_uk).view(B, T_all, H, 128), pos)   # 旋转矩阵随位置 n 变化`,
    `# q·k = q^T R(m)^T R(n) W_uk^T c = q^T R(n − m) W_uk^T c：W_uk 和查询之间夹着依赖位置的旋转，无法离线合并`,
    `# 所以位置单独走一条小路：内容部分可吸收，位置部分照常加 RoPE`,
    `s = q_lat @ c_kv.T  +  q_r @ k_r.T             # k_r 只有 64 维且所有头共用，缓存很小`];
  ins.children[1].firstChild.append(h('span', { class: 'lbl' }, '伪代码：训练时的直白写法（标亮的两行每步都要对全部历史 token 做一次上投影）'), codeBlock(cRe, [6, 7]));
  ins.children[2].firstChild.append(h('span', { class: 'lbl' }, '伪代码：推理时的吸收写法（与上一步结果相同，但缓存只读 c_kv 和 k_r）'), codeBlock(cAb, [1, 2, 3, 4]));
  ins.children[3].firstChild.append(h('span', { class: 'lbl' }, '伪代码：为什么位置部分要单独走'), codeBlock(cRo, [1, 4]));
  st.append(h('div', { class: 'vstack', style: { gap: '2px' } }, top, bot), ins);
};

/* 图 22.1　FlashAttention：分块计算与在线 softmax（真实分数） */
FIG.flashAttn = (st, fig) => {
  const C = ND('llm.cat'), S = C.scores, toks = C.toks, W = C.w, Vt = T('llm.cat.v'), n = S.length, dv = 128;
  const vrow = i => Vt.a.subarray(i * dv, (i + 1) * dv);
  const blocks = [[0, 1], [2, 3], [4, 5], [6]];
  // 在线 softmax 的每一步状态
  const states = []; { let m = -Infinity, l = 0, o = new Float64Array(dv);
    for (const b of blocks) { const mb = Math.max(...b.map(i => S[i])), mn = Math.max(m, mb), sc = m === -Infinity ? 0 : Math.exp(m - mn);
      l = l * sc + b.reduce((s, i) => s + Math.exp(S[i] - mn), 0); o = o.map((x, d) => x * sc + b.reduce((s, i) => s + Math.exp(S[i] - mn) * vrow(i)[d], 0));
      states.push({ b, mb, m: mn, mo: m, sc, l, o: Float64Array.from(o) }); m = mn; } }
  const fin = states[states.length - 1], flash = fin.o.map(x => x / fin.l);
  const ref = Array.from({ length: dv }, (_, d) => S.reduce((s, _, i) => s + W[i] * vrow(i)[d], 0));
  const exact = (() => { const mx = Math.max(...S), e = S.map(x => Math.exp(x - mx)), z = e.reduce((a, b) => a + b); return Array.from({ length: dv }, (_, d) => e.reduce((s, w, i) => s + w / z * vrow(i)[d], 0)); })();
  const diff = Math.max(...flash.map((x, d) => Math.abs(x - exact[d])));
  const big = (nm, fill, note, f) => cubeItem(nm, { w: 62, hgt: 62, d: 8, fill, dims: { h: 'N', w: 'N' } }, note, { 'data-s': '0-0', 'data-f': f });
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'vstack', style: { gap: '4px' } }, cubeItem('Q', { w: 20, hgt: 50, d: 8, fill: 'var(--q)', dims: { h: 'N', w: '128' } }), cubeItem('K', { w: 20, hgt: 50, d: 8, fill: 'var(--k)', dims: { h: 'N', w: '128' } })),
    car(),
    h('div', { class: 'gstack' },
      at('0-0', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', gridArea: '1/1' } }, big('S = QK<sup>T</sup>', '#e7b9b0', '写回显存 HBM', '0'), link('softmax', '读 S，写 P', { kind: 'op' }), big('P', '#e7d3cf', '再写回 HBM', '0'))),
      at('1', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', gridArea: '1/1' } },
        cubeItem('一块 S<sub>ij</sub>', { w: 26, hgt: 26, d: 6, fill: '#e7b9b0', dims: { h: 'Br', w: 'Bc' } }, '只在 SRAM 里', { 'data-f': '1,2' }),
        link('在线 softmax', '更新 m、l、o', { kind: 'op', attrs: { 'data-f': '2' } }),
        h('div', { class: 'vstack', style: { gap: '2px' } }, cubeItem('m、l', { w: 30, hgt: 12, d: 6, fill: '#f1dcc2', dims: { w: '2 个数 / 行' } }, '', { 'data-f': '2' }), cubeItem('o', { w: 60, hgt: 12, d: 6, fill: 'var(--v)', dims: { w: '128' } }, '', { 'data-f': '2,3' }))))),
    car(), h('div', { class: 'vstack', style: { gap: '4px' } }, cubeItem('V', { w: 20, hgt: 50, d: 8, fill: 'var(--v)', dims: { h: 'N', w: '128' } })), car(),
    cubeItem('O', { w: 20, hgt: 50, d: 8, fill: '#c9d9ef', dims: { h: 'N', w: '128' } }, '只写一次', { 'data-f': '3' }));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('N = 32,768：一个头的 S 有 N² ≈ 1.07 × 10<sup>9</sup> 个数，FP16 占 2 GB；16 个头 32 GB'),
    ipNote('标准实现把 S 写回显存（HBM），读出来做 softmax，写回 P，再读 P 乘 V。乘法本身很快，时间花在这几次 N × N 矩阵的读写上：注意力是被显存带宽卡住的。'))));
  {
    const nb = 6, cs = 30, g = h('div', { style: { display: 'grid', gridTemplateColumns: `repeat(${nb}, ${cs}px)`, gap: '3px' } });
    for (let i = 0; i < nb; i++) for (let j = 0; j < nb; j++) g.append(h('span', { style: { width: cs + 'px', height: cs + 'px', borderRadius: '3px', background: j > i ? '#f3f3f3' : i === 3 ? (j === 2 ? '#d6336c' : '#f2c2cf') : '#d9e3ee', border: j > i ? '1px dashed #ddd' : '0' } }));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '行 = Q 块，列 = K/V 块（因果：右上角跳过）'), g),
      ipNote('把 Q 按行切成 B<sub>r</sub> 行一块，K、V 按列切成 B<sub>c</sub> 列一块（如 128 × 64），一块 S<sub>ij</sub> 刚好放进片上 SRAM（H100 每个 SM 最多 228 KB）。外层循环取一块 Q（FlashAttention-2 让不同的 Q 块并行），内层依次读入 K、V 块：粉色这一行正在处理，深色是当前这一块。S 和 P 从不写回显存。', '560px'))));
  }
  {
    const tbl = h('div');
    const draw = upto => {
      tbl.innerHTML = '';
      const hd = ['块', '分数', '块内最大', '新 m', 'e<sup>m旧−m新</sup>', 'l', 'o 的前 3 维（未除 l）'];
      const g = h('div', { style: { display: 'grid', gridTemplateColumns: '110px 150px 70px 70px 80px 70px 200px', gap: '3px 8px', fontSize: '12.5px', alignItems: 'center' } },
        ...hd.map(t => h('span', { class: 'lbl', html: t })));
      states.slice(0, upto + 1).forEach((s, j) => g.append(
        h('span', { class: 'tok', style: { fontSize: '12px', height: '22px', background: j === upto ? '#f8dfe6' : 'var(--text-bg)' } }, s.b.map(i => toks[i]).join(' ')),
        h('span', { class: 'num' }, s.b.map(i => fmt(S[i], 2)).join(', ')), h('span', { class: 'num' }, fmt(s.mb, 2)),
        h('span', { class: 'num', style: { fontWeight: s.mb > s.mo ? 700 : 400, color: s.mb > s.mo && j ? 'var(--track)' : '' } }, fmt(s.m, 2)),
        h('span', { class: 'num', style: { color: s.sc < 1 && j ? 'var(--track)' : '' } }, j ? fmt(s.sc, 4) : '—'), h('span', { class: 'num' }, fmt(s.l, 4)),
        h('span', { class: 'num' }, [0, 1, 2].map(d => fmt(s.o[d], 3)).join(', '))));
      tbl.append(g);
    };
    const sg = seg(['第 1 块', '第 2 块', '第 3 块', '第 4 块'], i => draw(i), 3);
    draw(3);
    ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '8px' } },
      h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl' }, `查询「${toks[n - 1]}」，第 20 层第 13 号头，每块 2 个键`), sg), tbl,
      ipEq('m ← max(m, max s)　　l ← l·e<sup>m旧−m新</sup> + Σ e<sup>s−m新</sup>　　o ← o·e<sup>m旧−m新</sup> + Σ e<sup>s−m新</sup> v'),
      ipNote(`第 2 块里「猫」的分数 ${fmt(S[2], 2)} 超过了之前的最大值，前面累加的 l 和 o 要整体乘上 e<sup>${fmt(S[0], 2)}−${fmt(S[2], 2)}</sup> = ${fmt(states[1].sc, 4)} 重新对齐。每块只需记住每行 2 个数（m、l）和一个 128 维的 o，不需要看到整行分数。`))));
  }
  ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } },
    h('div', { class: 'vstack', style: { gap: '6px' } },
      ipEq(`分块结果 o / l 的前 6 维：${[...flash.slice(0, 6)].map(x => fmt(x, 4)).join(', ')}`),
      ipEq(`整行 softmax 再乘 V：　　${exact.slice(0, 6).map(x => fmt(x, 4)).join(', ')}`),
      ipEq(`128 维的最大差 ${diff.toExponential(1)}（浮点舍入），softmax 权重：${W.map(x => fmt(x, 3)).join(', ')}`)),
    ipNote('FlashAttention 不是近似：结果与标准注意力逐位相同（只差浮点舍入），只是改变了计算顺序和数据在哪一层存储。反向传播时也不存 P，而是用保存的 m、l 重新算一遍：多做一点乘法，省下大量读写。', '360px'))));
  {
    const out = h('div');
    const pick = N => { out.innerHTML = ''; out.append(ipEq(`N = ${nf(N)}：标准实现每个头要存 N² × 2 B = ${fmt(N * N * 2 / 2 ** 30, N < 8192 ? 3 : 1)} GB 的 S（再加同样大的 P）；FlashAttention 额外只存每行 m、l：${fmt(N * 2 * 4 / 1024, 0)} KB`)); };
    pick(32768);
    ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '8px' } }, seg(['4K', '32K', '128K'], i => pick([4096, 32768, 131072][i]), 1), out,
      ipNote('显存从 O(N²) 降到 O(N)，长上下文因此可行。FlashAttention-2 减少了非矩阵乘法的运算并在序列维度上并行；FlashAttention-3 针对 H100 让数据搬运与计算异步重叠，并支持 FP8，利用率约达峰值的 75%。它们都不改变结果，只改变速度和显存。'))));
  }
  st.append(rowA, ins);
};

/* 图 23.1　混合专家 MoE：路由、加权求和、负载均衡 */
FIG.moe = (st, fig) => {
  const C = ND('llm.cat'), toks = C.toks, X = T('llm.cat.x'), D = 2048, E = 8, K = 2, n = toks.length;
  const rr = RL.rng(17), gs = () => Math.sqrt(-2 * Math.log(rr() + 1e-12)) * Math.cos(2 * Math.PI * rr());
  const Wr = Array.from({ length: E }, () => Float32Array.from({ length: D }, gs));
  const xs = Array.from({ length: n }, (_, i) => { const v = X.a.subarray(i * D, (i + 1) * D), r = Math.sqrt(v.reduce((s, x) => s + x * x, 0) / D) || 1; return Array.from(v, x => x / r); });
  const logits = xs.map(x => Wr.map(w => x.reduce((s, v, j) => s + v * w[j], 0) / Math.sqrt(D) * 2.2));
  const P = logits.map(z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); });
  const top = P.map(p => p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, K).map(d => d[1]));
  const load = Array(E).fill(0); top.forEach(t => t.forEach(i => load[i]++));
  const f = load.map(c => c / (n * K)), Pm = Array.from({ length: E }, (_, i) => P.reduce((s, p) => s + p[i], 0) / n), aux = E * f.reduce((s, v, i) => s + v * Pm[i], 0);
  const ti = 2;                                       // 跟踪「猫」
  const g2 = top[ti].map(i => P[ti][i]), gn = g2.map(v => v / (g2[0] + g2[1]));
  const grid = () => {
    const g = h('div', { style: { display: 'grid', gridTemplateColumns: `52px repeat(${E}, 46px)`, gap: '2px', fontSize: '11.5px' } });
    g.append(h('span'), ...Array.from({ length: E }, (_, i) => h('span', { class: 'num', style: { textAlign: 'center', color: 'var(--sub)' } }, `E${i + 1}`)));
    P.forEach((p, r) => { g.append(h('span', { class: 'lbl', style: { textAlign: 'right', paddingRight: '4px', color: r === ti ? 'var(--track)' : '' } }, toks[r]));
      p.forEach((v, i) => g.append(h('span', { class: 'num', style: { textAlign: 'center', borderRadius: '2px', padding: '2px 0', background: top[r].includes(i) ? css(seqc(.25 + v * .9)) : '#f4f4f4', color: top[r].includes(i) && v > .3 ? '#fff' : '#444', fontWeight: top[r].includes(i) ? 700 : 400 } }, fmt(v, 2)))); });
    g.append(h('span', { class: 'lbl', style: { textAlign: 'right', paddingRight: '4px' } }, '负载'), ...load.map(c => h('span', { class: 'num', style: { textAlign: 'center', fontWeight: 700, color: c ? 'var(--accent)' : '#bbb' } }, c)));
    return g;
  };
  const experts = h('div', { class: 'vstack', style: { gap: '3px' } }, ...Array.from({ length: E }, (_, i) => net(`E${i + 1}`, '', { kind: 'mlp', attrs: { 'data-f': top[ti].includes(i) ? '2' : null, style: { padding: '1px 10px', minWidth: '0' } } })));
  const row = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    cubeItem('7 个 token', { w: 74, hgt: 50, d: 8, fill: '#c9d9ef', rows: null, dims: { h: '7', w: '2048' } }, '真实隐状态', { 'data-f': '0,1' }),
    h('div', { class: 'gstack' },
      at('0-0', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', gridArea: '1/1' } }, link('稠密 FFN', '2048 → 6144 → 2048', { kind: 'mlp', attrs: { 'data-f': '0' } }))),
      at('1', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', gridArea: '1/1' } },
        link('路由器 W<sub>r</sub>', '2048 → 8 · softmax', { kind: 'lin', attrs: { 'data-f': '1' } }),
        cubeItem('概率', { w: 60, hgt: 50, d: 8, tex: texURL(Float32Array.from(P.flat()), n, E, { rgb: v => seqc(Math.sqrt(v)) }), dims: { h: '7', w: '8' } }, '每行选前 2', { 'data-f': '1,3' }),
        car(), experts, car(),
        cubeItem('输出 y', { w: 74, hgt: 50, d: 8, fill: '#d9e6c9', dims: { h: '7', w: '2048' } }, 'Σ g<sub>i</sub> E<sub>i</sub>(x)', { 'data-f': '2' })))));
  const ins = h('div', { class: 'insets' });
  const dense = 3 * D * 6144;
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`本模型每层 FFN（SwiGLU）：3 × 2048 × 6144 = ${fmt(dense / 1e6, 1)}M 参数，每个 token 都要用全部参数`),
    ipNote('想加大模型容量，最直接的是把 FFN 变宽，但每个 token 的计算也同比变大。MoE 把一个 FFN 换成很多个专家，每个 token 只用其中几个：总参数很大，每个 token 的计算量很小。'))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, grid(),
    ipNote('路由器就是一个 2048 → 8 的线性层加 softmax，给每个 token 算出对 8 个专家的偏好，取最大的 2 个（top-2）。这里的输入是 7 个 token 的真实隐状态，路由器权重是随机的（相当于训练刚开始），所以分配并不均匀。', '360px'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`「${toks[ti]}」选中 E${top[ti][0] + 1}（${fmt(g2[0], 3)}）和 E${top[ti][1] + 1}（${fmt(g2[1], 3)}），归一化后 g = ${fmt(gn[0], 3)}、${fmt(gn[1], 3)}`),
    ipEq(`y = ${fmt(gn[0], 3)} · E${top[ti][0] + 1}(x) + ${fmt(gn[1], 3)} · E${top[ti][1] + 1}(x)　　（DeepSeek 再加一个所有 token 都走的共享专家）`),
    ipNote('每个专家是一个完整的小 FFN。门控权重 g 来自路由器，所以路由器能通过 g 得到梯度；没被选中的专家对这个 token 既不计算也不更新。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`负载 = [${load.join(', ')}]　f<sub>i</sub> = 负载 / (7 × 2)　P̄<sub>i</sub> = 平均路由概率`),
    ipEq(`L<sub>aux</sub> = E · Σ f<sub>i</sub> P̄<sub>i</sub> = ${fmt(aux, 3)}（完全均匀时为 1）`),
    ipNote('如果不加约束，被选得多的专家训练得更好，于是更常被选，最后少数专家包揽一切、其余闲置（路由坍缩）；分布式训练时专家在不同的卡上，负载不均还会让最忙的卡拖慢全部。经典做法（Switch、Mixtral）加这个辅助损失：f 不可导，梯度经 P̄ 传回路由器，把概率从过载的专家推开。系数太大又会干扰主损失。'))));
  {
    const N = 512, Eh = 8, r2 = RL.rng(5), g2r = () => Math.sqrt(-2 * Math.log(r2() + 1e-12)) * Math.cos(2 * Math.PI * r2());
    const skew = [1.2, .8, .4, 0, 0, -.2, -.4, -.6];
    const Z = Array.from({ length: N }, () => skew.map(s => s + g2r() * .8));
    const run = (gam, T = 60) => { const b = Array(Eh).fill(0), hist = []; let last;
      for (let t = 0; t < T; t++) { const ld = Array(Eh).fill(0); Z.forEach(z => z.map((v, i) => [v + b[i], i]).sort((a, c) => c[0] - a[0]).slice(0, 2).forEach(d => ld[d[1]]++));
        const mean = N * 2 / Eh; hist.push(Math.max(...ld) / mean); last = ld; for (let i = 0; i < Eh; i++) b[i] -= gam * Math.sign(ld[i] - mean); }
      return { hist, last }; };
    const A = run(0), Bq = run(.02), xs = [...Array(60).keys()];
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '最忙的专家 / 平均负载'), ipPlot({ w: 280, h: 160, xr: [0, 59], yr: [0, 3.2], xt: [0, 30, 59], yt: [1, 2, 3], xl: '训练步', hl: [[1, '']], series: [{ x: xs, y: A.hist, c: '#9aa3ab', label: '不调', lx: 30, ldy: -8 }, { x: xs, y: Bq.hist, c: '#8a2b1f', label: '调偏置', lx: 14, ldy: 30 }] })),
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '最后一步各专家负载（灰 = 不调，红 = 调偏置）'), ipPlot({ w: 300, h: 160, xr: [.4, 8.6], yr: [0, 380], xt: [1, 2, 3, 4, 5, 6, 7, 8], xtf: v => 'E' + v, yt: [0, 128, 256, 380], xl: '', hl: [[128, '平均 128']],
        series: [{ x: [1, 2, 3, 4, 5, 6, 7, 8].map(v => v - .17), y: A.last, c: '#b9c2cb', bars: true, bw: 11 }, { x: [1, 2, 3, 4, 5, 6, 7, 8].map(v => v + .17), y: Bq.last, c: '#8a2b1f', bars: true, bw: 11 }] })),
      ipNote('DeepSeek-V3 的无辅助损失做法：给每个专家一个偏置 b<sub>i</sub>，只在「选谁」时加到分数上，门控权重仍用原分数；每一步按负载调整：过载的 b<sub>i</sub> 减 γ，空闲的加 γ。没有额外的损失项，不干扰主任务的梯度。这里是 512 个模拟 token、8 个专家、γ = 0.02 的模拟（论文用 0.001 和更长的训练）。', '300px'))));
  }
  st.append(row, ins);
};
