/* 图 8.2　Qwen-VL 的交叉注意力连接器（Resampler），结构与形状按官方实现 visual.py：
   query = nn.Parameter([256, 4096])，LayerNorm 后加固定的 16×16 二维正弦位置编码；
   ViT-bigG 的 1024 个图块特征 [1024, 1664] 经 kv_proj（1664 → 4096，无偏置）与 LayerNorm 得到键和值，键另加插值到 32×32 的同一套位置编码，值不加；
   一层 32 头 × 128 维的多头交叉注意力，输出 [256, 4096]，再经 LayerNorm 与 4096 × 4096 投影。 */
FIG.qvlResampler = (st, fig) => {
  const D = 4096, HALF = D / 2, NF = HALF / 2;
  const om = Float64Array.from({ length: NF }, (_, k) => Math.pow(10000, -k / NF));
  // 二维正弦位置编码：一半维度编码列坐标，一半编码行坐标（MAE 的 get_2d_sincos_pos_embed）
  const pe = (r, c) => { const v = new Float32Array(D); for (let k = 0; k < NF; k++) { v[k] = Math.sin(c * om[k]); v[NF + k] = Math.cos(c * om[k]); v[HALF + k] = Math.sin(r * om[k]); v[HALF + NF + k] = Math.cos(r * om[k]); } return v; };
  const S1 = d => { let s = 0; for (let k = 0; k < NF; k++) s += Math.cos(d * om[k]); return s; };   // 一维部分的点积只依赖坐标差
  const P16 = new Float32Array(32 * 96); { for (let i = 0; i < 32; i++) { const q = i * 8, v = pe(Math.floor(q / 16), q % 16); for (let j = 0; j < 96; j++) P16[i * 96 + j] = v[Math.floor(j * D / 96)]; } }
  const qc = cubeItem('可学习查询 query', { w: 40, hgt: 58, d: 10, fill: 'var(--q)', dims: { h: '256', w: '4096' } }, '训练得到的参数，每张图都一样', { 'data-f': '0' });
  const lnq = net('LayerNorm + 位置编码', '16 × 16 二维正弦 · 固定', { kind: 'norm', attrs: { 'data-f': '1' } });
  const qin = cubeItem('Q 输入', { w: 40, hgt: 58, d: 10, fill: '#a9d4b1', dims: { h: '256', w: '4096' } }, '每条带一个网格位置', { 'data-f': '1,3' });
  const attn = net('多头交叉注意力', '32 头 × 128 维 · 一层', { kind: 'attn', attrs: { 'data-s': '3', 'data-f': '3,4' } });
  const out = cubeItem('输出', { w: 40, hgt: 58, d: 10, fill: '#c9d9ef', dims: { h: '256', w: '4096' } }, '', { 'data-s': '5', 'data-f': '5' });
  const tok = cubeItem('256 个视觉 token', { w: 40, hgt: 58, d: 10, fill: '#c9d9ef', dims: { h: '256', w: '4096' } }, '接在文字前面送进 Qwen-7B', { 'data-s': '5', 'data-f': '5' });
  const rowQ = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, qc, car(), lnq, car(), qin, at('3', null, car()), attn, at('5', null, car()), out,
    at('5', null, link('LayerNorm + 投影', '4096 → 4096', { kind: 'lin', attrs: { 'data-f': '5' } })), tok);
  const kc = cubeItem('K（加位置）', { w: 40, hgt: 26, d: 8, fill: 'var(--k)', dims: { h: '1024', w: '4096' } }, '', { 'data-f': '2' });
  const vc = cubeItem('V（不加位置）', { w: 40, hgt: 26, d: 8, fill: 'var(--v)', dims: { h: '1024', w: '4096' } }, '', { 'data-f': '2' });
  const rowK = h('div', { class: 'cflow', 'data-s': '2', style: { flexWrap: 'nowrap', gap: '0', marginTop: '18px' } },
    h('div', { class: 'citem', 'data-f': '2' }, h('div', { class: 'cn' }, '448 × 448'), img('cat512', { style: { width: '58px', height: '58px', borderRadius: '3px' } })), car(),
    net('ViT-bigG', '1.9B · 14 像素切块', { kind: 'enc', stack: true }), car(),
    cubeItem('图块特征', { w: 30, hgt: 58, d: 10, fill: '#d9e3ee', dims: { h: '1024', w: '1664' } }, '32 × 32 个图块', { 'data-f': '2' }), car(),
    net('kv_proj + LayerNorm', '1664 → 4096 · 无偏置', { kind: 'lin', attrs: { 'data-f': '2' } }), car(),
    h('div', { class: 'vstack', style: { gap: '2px' } }, kc, vc));
  fig.wire(kc, attn, { s: '3', from: 't', to: 'b' });
  fig.wire(vc, attn, { s: '3', from: 'r', to: 'b' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('query = nn.Parameter(torch.zeros(256, 4096))，用标准差 0.02 的截断正态分布初始化'),
    ipEq('参数量 256 × 4096 = 1,048,576；和 W<sub>Q</sub>、W<sub>K</sub> 一样由反向传播更新（预训练第一阶段与 ViT 一起训练，语言模型冻结）'),
    ipNote('它不是从图片算出来的：推理时 256 条向量是固定的常数，换任何一张图都一样。和图片有关的信息全部从下面的键和值进来，靠注意力权重决定每条查询读哪些图块、读多少。'))));
  {
    const box = h('div'), picks = [[3, 4], [8, 8], [12, 11]];
    const draw = k => {
      const [r, c] = picks[k], i = r * 16 + c, sim = new Float64Array(1024);
      for (let a = 0; a < 32; a++) for (let b = 0; b < 32; b++) sim[a * 32 + b] = S1(r - (a / 2 - .25)) + S1(c - (b / 2 - .25));
      const mx = Math.max(...sim), w = Array.from(sim, s => Math.exp((s - mx) / 35)), z = w.reduce((x, y) => x + y), wn = w.map(x => x / z);
      const top = [...wn].sort((x, y) => y - x), cum = top.slice(0, 16).reduce((x, y) => x + y);
      box.innerHTML = '';
      box.append(h('div', { class: 'calc', style: { gap: '20px', flexWrap: 'nowrap' } },
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, '位置编码 P（16 × 16 个，部分行列）'), cube({ w: 110, hgt: 46, d: 8, tex: texURL(P16, 32, 96, { scale: 1 }), dims: { h: '256', w: '4096' } })),
        h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px' } }, h('span', { class: 'lbl' }, `第 ${i} 条查询 (${r}, ${c}) 与 1024 个键的位置相似度`), photoGrid('cat512', 128, { lines: false, heat: { a: wn, n: 32 }, mark: [[2 * r, 2 * c, 2, 2, '#2b8a3e']] })),
        h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '420px' } }, seg(picks.map(([a, b]) => `查询 (${a}, ${b})`), draw, k),
          ipEq(`P<sub>q</sub> · P<sub>k</sub> = Σ cos(Δ行 · ω) + Σ cos(Δ列 · ω)`),
          ipNote(`只看位置编码本身（忽略内容和 W 投影，温度为示意）：这条查询的权重集中在 32 × 32 网格上对应的 2 × 2 图块附近（绿框），前 16 个图块拿走 ${pct(cum, 0)}，越远越小。点积只依赖两者的坐标差。所以 256 条查询各自「认领」16 × 16 网格上的一个位置，键用的是插值到 32 × 32 的同一套编码。`, '420px'))));
    };
    draw(1);
    ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
      ipEq('Q 输入 = LayerNorm(query) + P<sub>16×16</sub>　　P 是固定的正弦表，不训练'), box)));
  }
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('图块特征 [1024, 1664] → kv_proj → [1024, 4096] → LayerNorm　　K = 结果 + P<sub>32×32</sub>　　V = 结果'),
    ipNote('键和值来自同一份图块特征。位置编码只加给键：它决定「去哪里读」，值是被读出来的内容，不需要带位置。448 × 448 的图固定得到 32 × 32 = 1024 个图块，位置表从 16 × 16 双三次插值到 32 × 32。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('每个头：Q<sub>h</sub> [256, 128] × K<sub>h</sub><sup>T</sup> [128, 1024] / √128 → [256, 1024] → 对 1024 个图块做 softmax → × V<sub>h</sub> [1024, 128] → [256, 128]'),
    ipEq('32 个头拼回 [256, 4096]，再乘注意力内部的输出矩阵 W<sub>O</sub>'),
    ipNote('这就是第 2 章的注意力公式，只是查询和键值来自不同的地方（交叉）：查询方 256 行，键值方 1024 行，输出行数等于查询数，所以 1024 个图块被压成 256 个向量，与图块数无关。'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('span', { class: 'lbl' }, '位置让每条查询偏向自己那一片，内容相似度让它能跨过位置去读相关的图块（示意，真实 ViT 第 11 层特征）'),
    PANEL[0]())));
  {
    const pq = 256 * D, pkv = 1664 * D, pin = 3 * D * D + 3 * D, po = D * D + D, pj = D * D, pln = 3 * 2 * D, tot = pq + pkv + pin + po + pj + pln;
    ins.append(at('5-5', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      barRows([{ t: 'query', v: pq }, { t: 'kv_proj', v: pkv }, { t: 'W_Q, W_K, W_V', v: pin }, { t: 'W_O', v: po }, { t: '输出投影', v: pj }].map(d => ({ ...d, hi: d.t === 'query' })), { f: v => fmt(v / 1e6, 2) + 'M', lw: 110, bw: 200 }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        ipEq(`连接器共约 ${fmt(tot / 1e6, 1)}M 参数，其中 256 条查询只占 ${fmt(pq / 1e6, 2)}M`),
        ipNote('输出 [256, 4096] 再经 LayerNorm 和一个 4096 × 4096 的投影，宽度正好等于 Qwen-7B 的隐藏维度，直接作为 256 个 token 接在文字前面。对比 BLIP-2 的 Q-Former：只有 32 条查询（768 维），但要过 12 层，查询之间还有自注意力。', '520px')))));
  }
  st.append(h('div', { class: 'vstack', style: { gap: '0', display: 'inline-flex' } }, rowQ, rowK), ins);
};
