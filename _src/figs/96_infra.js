/* ===== 第六部分：训练与推理系统（一）=====
   显存账本、环形 all-reduce、ZeRO / FSDP。模型尺寸取本书的 Qwen3-VL-2B 语言部分（约 1.72B：28 层、宽 2048、16 头）及 Qwen3-8B / 32B、Qwen2.5-72B 的公开配置；
   激活显存按 Megatron 论文（Korthikanti et al., 2022）的估算公式，对 SwiGLU、GQA 等结构只作量级参考。 */
const INF_MODELS = [
  { n: '本书 1.7B', P: 1.72e9, L: 28, h: 2048, a: 16 },
  { n: 'Qwen3-8B', P: 8.2e9, L: 36, h: 4096, a: 32 },
  { n: 'Qwen3-32B', P: 32.8e9, L: 64, h: 5120, a: 64 },
  { n: 'Qwen2.5-72B', P: 72.7e9, L: 80, h: 8192, a: 64 },
];
const GB = x => x / 1e9, gbf = x => fmt(GB(x), GB(x) < 10 ? 1 : 0) + ' GB';
const INF_C = { p: '#4f7fd9', g: '#c26a12', m: '#7a3fd6', o: '#b197e0', a: '#2b8a3e' };
function stackBar(segs, max, W = 520) {           // 横向堆叠条：[{v, c, t}]
  return h('div', { style: { display: 'flex', width: W + 'px', height: '22px', background: '#f3f3f1', borderRadius: '3px', position: 'relative', overflow: 'visible' } },
    ...segs.map(s => h('div', { title: s.t, style: { width: Math.max(0, s.v / max * W) + 'px', background: s.c, height: '22px', color: '#fff', fontSize: '11px', lineHeight: '22px', textAlign: 'center', overflow: 'hidden', whiteSpace: 'nowrap', opacity: s.op ?? 1 } }, s.v / max * W > 40 ? s.t : '')));
}

/* 图 28.1　训练一个模型要多少显存：参数、梯度、优化器状态、激活 */
FIG.memBudget = (st, fig) => {
  let mi = 0, si = 1, ri = 1, K = 0;
  const SEQ = [2048, 4096, 8192, 32768], REC = ['不用 FlashAttention', 'FlashAttention', '全部重计算'];
  const bytesRow = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem', 'data-f': '0,1,2' }, h('div', { class: 'cn' }, '每个参数占多少字节'),
      cube({ w: 150, hgt: 5 * 17, d: 10, lrows: ['BF16 权重', 'BF16 梯度', 'FP32 主权重', 'Adam 一阶矩 m', 'Adam 二阶矩 v'],
        rows: [['2', INF_C.p], ['2', INF_C.g], ['4', INF_C.m], ['4', INF_C.o], ['4', INF_C.o]].map(([t, c]) => ({ t: t + ' 字节', fill: c, dark: true })) }),
      h('div', { class: 'cnote' }, '合计 16 字节 / 参数')));
  const out = h('div');
  const recSeg = seg(REC, i => { ri = i; draw(); }, 1);
  const ctl = h('div', { class: 'vstack', style: { gap: '6px' } },
    h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl', style: { width: '48px' } }, '模型'), seg(INF_MODELS.map(m => m.n), i => { mi = i; draw(); }, 0)),
    h('div', { class: 'calc', style: { gap: '8px' }, 'data-s': '3' }, h('span', { class: 'lbl', style: { width: '48px' } }, '序列'), seg(SEQ.map(s => s >= 1024 ? s / 1024 + 'K' : s), i => { si = i; draw(); }, 1),
      h('span', { class: 'lbl', style: { marginLeft: '12px' } }, '激活'), recSeg));
  function draw() {
    const M = INF_MODELS[mi], s = SEQ[si], b = 1, P = M.P;
    const per = M.h * s * b, act1 = per * (34 + (ri === 0 ? 5 * M.a * s / M.h : 0));
    const act = ri === 2 ? M.L * 2 * per + 34 * per : M.L * act1;
    const segs = [{ v: 2 * P, c: INF_C.p, t: '权重' }, { v: 2 * P, c: INF_C.g, t: '梯度' }, { v: 12 * P, c: INF_C.m, t: '主权重 + Adam' }, { v: act, c: INF_C.a, t: '激活' }].slice(0, Math.min(4, K + 1));
    const tot = segs.reduce((x, y) => x + y.v, 0), max = Math.max(tot, 80e9) * 1.05;
    out.innerHTML = '';
    out.append(h('div', { class: 'vstack', style: { gap: '6px' } },
      h('div', { style: { position: 'relative' } }, stackBar(segs, max, 560), h('div', { style: { position: 'absolute', left: 80e9 / max * 560 + 'px', top: '-4px', height: '30px', borderLeft: '2px dashed #d6336c' } }),
        h('span', { class: 'note', style: { position: 'absolute', left: 80e9 / max * 560 + 4 + 'px', top: '24px', color: '#d6336c' } }, '一张 80 GB 的卡')),
      h('div', { style: { height: '14px' } }),
      ipEq(`${M.n}：${segs.map(x => `${x.t} ${gbf(x.v)}`).join(' + ')} = <b>${gbf(tot)}</b>`)));
  }
  const ins = h('div', { class: 'insets' });
  const M0 = INF_MODELS[0];
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`本书模型的语言部分：嵌入 151,936 × 2048 + 28 层 × (注意力 12.6M + MLP 37.7M) ≈ 1.72B 参数　→　BF16 权重 ${gbf(2 * M0.P)}`),
    ipNote('推理只需要这一项（外加 KV 缓存）。训练还要为每个参数存梯度和优化器状态，下面一项项加上去。'))));
  ins.append(at('1-1', null, ipNote('反向传播为每个参数算出一个梯度，和权重同样大小、同样用 BF16 存：再加 2 字节 / 参数。')));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('Adam：m ← β<sub>1</sub>m + (1 − β<sub>1</sub>)g　v ← β<sub>2</sub>v + (1 − β<sub>2</sub>)g²　w ← w − η·m̂ / (√v̂ + ε)'),
    ipNote('混合精度训练：前向反向用 BF16，但更新要在 FP32 上做（BF16 只有 8 位尾数，1e-4 量级的更新加到 1 上会被直接舍掉），所以额外存一份 FP32 主权重，再加 Adam 的 m、v 各 4 字节：12 字节 / 参数。优化器状态是权重本身的 6 倍，这正是下一章 ZeRO 首先要切分的对象。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('每层激活 ≈ s · b · h · (34 + 5 · a · s / h) 字节　（s 序列长度，b 批大小，h 宽度，a 头数）'),
    ipNote('前向时每层的中间结果要留到反向用。括号里第二项是注意力分数矩阵（s × s，每个头一份），随长度平方增长；FlashAttention（第 22 章）不存它，只剩 34 这一项。点按钮比较：本书模型在 4K 长度下，不用 FlashAttention 的激活比参数和优化器加起来还大。'))));
  ins.append(at('4-4', null, ipNote('全部重计算（activation checkpointing）：前向只存每层的输入（2·s·b·h 字节），反向时把这一层的前向重新算一遍再求梯度。激活显存从「层数 × 每层」降到「层数 × 输入 + 一层」，代价是多做约一次前向（总计算多约 33%）。实际常用选择性重计算：只重算便宜但占显存多的部分。')));
  st.append(h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, bytesRow, h('div', { class: 'vstack', style: { gap: '10px' } }, ctl, out)), ins);
  draw();
  return { step: k => { K = k; ri = k === 4 ? 2 : (k === 3 ? 1 : ri); recSeg.querySelectorAll('button').forEach((b, j) => b.classList.toggle('on', j === ri)); draw(); } };
};

/* 图 29.1　环形 all-reduce：4 张卡，每份梯度切成 4 块，逐步手算 */
FIG.ringAllReduce = (st, fig) => {
  const N = 4, G0 = [[3, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8], [9, 7, 9, 3]], SUM = [0, 1, 2, 3].map(c => G0.reduce((s, g) => s + g[c], 0));
  // 模拟：记录每个子步之后的状态、本步发送的 (卡, 块)、每块已累加了几张卡
  const snaps = []; { let S = G0.map(r => r.slice()), cnt = G0.map(r => r.map(() => 1)), done = G0.map(r => r.map(() => false));
    snaps.push({ S: S.map(r => r.slice()), cnt: cnt.map(r => r.slice()), done: done.map(r => r.slice()), send: [] });
    for (let t = 0; t < N - 1; t++) { const send = [], NS = S.map(r => r.slice()), NC = cnt.map(r => r.slice());
      for (let g = 0; g < N; g++) { const c = ((g - t) % N + N) % N, to = (g + 1) % N; NS[to][c] = S[to][c] + S[g][c]; NC[to][c] = cnt[to][c] + cnt[g][c]; send.push([g, c]); }
      S = NS; cnt = NC; done = S.map((r, g) => r.map((_, c) => cnt[g][c] === N)); snaps.push({ S: S.map(r => r.slice()), cnt: cnt.map(r => r.slice()), done: done.map(r => r.slice()), send }); }
    for (let t = 0; t < N - 1; t++) { const send = [], NS = S.map(r => r.slice());
      for (let g = 0; g < N; g++) { const c = ((g + 1 - t) % N + N) % N, to = (g + 1) % N; NS[to][c] = S[g][c]; send.push([g, c]); }
      S = NS; done = S.map((r, g) => r.map((v, c) => v === SUM[c])); snaps.push({ S: S.map(r => r.slice()), cnt, done: done.map(r => r.slice()), send }); } }
  const box = h('div'); let cur = 0;
  const gpuCol = (g, sn) => h('div', { class: 'citem' }, h('div', { class: 'cn' }, `GPU ${g}`),
    cube({ w: 46, hgt: 4 * 17, d: 10, lrows: ['块 0', '块 1', '块 2', '块 3'], rows: sn.S[g].map((v, c) => ({ t: String(v), b: sn.send.some(([x, y]) => x === g && y === c), fill: sn.done[g][c] ? '#2b8a3e' : sn.send.some(([x, y]) => (x + 1) % N === g && y === c) ? '#f2c2cf' : '#eef1f5', dark: sn.done[g][c] })) }),
    h('div', { class: 'cnote' }, sn.send.length ? `发块 ${sn.send.find(([x]) => x === g)[1]} → GPU ${(g + 1) % N}` : ''));
  const draw = k => { cur = k; const sn = snaps[k]; box.innerHTML = '';
    box.append(h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap', alignItems: 'flex-end' } }, ...[0, 1, 2, 3].flatMap(g => [gpuCol(g, sn), g < 3 ? h('span', { class: 'big-eq', style: { fontSize: '14px', marginBottom: '40px' } }, '→') : h('span', { class: 'note', style: { marginBottom: '40px' } }, '→ 回到 GPU 0')]),
      h('div', { class: 'vstack', style: { gap: '4px', marginLeft: '18px', maxWidth: '330px' } }, h('span', { class: 'lbl' }, k === 0 ? '初始：各卡自己的梯度' : k <= 3 ? `reduce-scatter 第 ${k} 步` : `all-gather 第 ${k - 3} 步`),
        h('span', { class: 'note' }, '粉色 = 本步收到并累加（或覆盖）的块，绿色 = 已是 4 张卡的总和。'), ipEq(`目标：每块的总和 [${SUM.join(', ')}]`, '12.5px')))); };
  draw(0);
  const sub = (lab, ks) => { const sg = seg(ks.map(k => k <= 3 ? `第 ${k} 步` : `第 ${k - 3} 步`), i => draw(ks[i]), 0); return h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl' }, lab), sg); };
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, ipNote('数据并行：4 张卡各放一份完整的模型，各自吃不同的数据、算出各自的梯度（左边 4 个数代表切成 4 块的整份梯度）。更新前要让每张卡都拿到 4 份梯度的平均，这一步叫 all-reduce。')));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } }, sub('reduce-scatter', [1, 2, 3]),
    ipNote('每一步，每张卡把一块发给右边的邻居，邻居把它加到自己的同一块上。走 3 步（N − 1 步）后，每张卡恰好有一块是全部 4 份的总和，而且各不相同：总和被「散」到了 4 张卡上。'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } }, sub('all-gather', [4, 5, 6]),
    ipNote('再转 3 步，这次不是相加而是覆盖：把自己那块完整的总和传下去。3 步后每张卡都有了全部 4 块的总和。all-reduce = reduce-scatter + all-gather，ZeRO 和张量并行会把这两半拆开单独用。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('每张卡发送 2 (N − 1) × (Ψ / N) = 2 (N − 1)/N · Ψ ≈ 2Ψ，与卡数几乎无关'),
    ipEq('本书模型 BF16 梯度 Ψ = 3.4 GB：每步每卡约发送 6.9 GB；节点内 NVLink（约 450 GB/s 单向）约 15 ms，跨节点 400 Gb/s 网卡（50 GB/s）约 0.14 s'),
    ipNote('如果都发给一张卡汇总再广播，那张卡要收发 (N − 1) 份，卡越多越慢；环形让每张卡的通信量固定在约 2 倍梯度大小，带宽被所有链路平均分担。NCCL 在节点内外会选环形或树形等不同算法。'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('div', { class: 'calc', style: { gap: '0', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '70px' } }, '反向计算'), ...[27, 26, 25, 24, 23, 22, 21].map(l => h('span', { style: { width: '56px', height: '18px', background: '#cfe0f5', border: '1px solid #fff', fontSize: '10.5px', textAlign: 'center', lineHeight: '18px' } }, `层 ${l}`)), h('span', { class: 'note', style: { marginLeft: '4px' } }, '…')),
    h('div', { class: 'calc', style: { gap: '0', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '70px' } }, '通信'), h('span', { style: { width: '112px' } }), ...['桶 1', '桶 2', '桶 3'].map(t => h('span', { style: { width: '112px', height: '18px', background: '#f2c2cf', border: '1px solid #fff', fontSize: '10.5px', textAlign: 'center', lineHeight: '18px' } }, `all-reduce ${t}`))),
    ipNote('不必等整个反向结束：反向是从最后一层往前算的，后面几层的梯度先算好，就先打包成一个「桶」发出去做 all-reduce，同时继续算前面的层。通信藏在计算后面，PyTorch DDP 默认每桶 25 MB。'))));
  st.append(box, ins);
  return { step: k => draw([0, 1, 4, 6, 6][k]) };
};

/* 图 29.2　DDP 与 ZeRO-1/2/3：4 张卡上，参数、梯度、优化器状态各存多少 */
FIG.zero = (st, fig) => {
  const N = 4, ROWS = [['参数 BF16', 2, INF_C.p], ['梯度 BF16', 2, INF_C.g], ['优化器 FP32', 12, INF_C.m]];
  const V = [
    { n: 'DDP', sh: [0, 0, 0], comm: '2Ψ', f: () => 16 },
    { n: 'ZeRO-1', sh: [0, 0, 1], comm: '2Ψ', f: n => 4 + 12 / n },
    { n: 'ZeRO-2', sh: [0, 1, 1], comm: '2Ψ', f: n => 2 + 14 / n },
    { n: 'ZeRO-3 / FSDP', sh: [1, 1, 1], comm: '3Ψ', f: n => 16 / n },
  ];
  const cell = (r, g, shard) => { const [, b, c] = ROWS[r], w = b * 8;
    const segs = [0, 1, 2, 3].map(k => [1, !shard || k === g ? c : '#e6e6e3']);
    return cube({ w, hgt: 14, d: 6, tex: texVBands(segs, 4), dims: {} }); };
  const panels = [
    () => ipNote('每张卡都存完整的参数、梯度和优化器状态，反向后对梯度做一次 all-reduce。最简单，但显存完全没有省：每张卡都要 16Ψ 字节。', '420px'),
    () => ipNote('把占大头的优化器状态切成 4 份，每张卡只更新自己那 1/4 的参数：梯度 all-reduce 后各卡只用自己那份去更新，再 all-gather 更新后的参数。通信量不变。', '420px'),
    () => ipNote('梯度也切：反向时直接 reduce-scatter，每张卡只收到自己负责那 1/4 的梯度总和，不必存完整梯度。通信量仍然不变（reduce-scatter + all-gather = 一次 all-reduce）。', '420px'),
    () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('div', { class: 'calc', style: { gap: '0', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '64px' } }, '前向'), ...[0, 1, 2].flatMap(l => [h('span', { style: { width: '62px', height: '18px', background: '#f2c2cf', fontSize: '10.5px', textAlign: 'center', lineHeight: '18px', border: '1px solid #fff' } }, `收集层 ${l}`), h('span', { style: { width: '62px', height: '18px', background: '#cfe0f5', fontSize: '10.5px', textAlign: 'center', lineHeight: '18px', border: '1px solid #fff' } }, `算层 ${l}`)])),
      ipNote('参数也切：平时每张卡只存 1/4，算到某一层时先 all-gather 拼出这一层的完整参数，算完立刻释放；反向时再收集一次，并 reduce-scatter 梯度。通信量变成 3Ψ（多一次参数收集），换来显存随卡数线性下降。PyTorch 的 FSDP 就是这种做法，收集下一层可以和当前层的计算重叠。', '420px')),
  ];
  let ni = 1;
  const NS = [4, 8, 64];
  const wrap = h('div', { class: 'gstack' });
  V.forEach((v, k) => {
    const grid = h('div', { style: { display: 'grid', gridTemplateColumns: `88px repeat(${N}, auto)`, gap: '6px 10px', alignItems: 'center' } },
      h('span'), ...[0, 1, 2, 3].map(g => h('span', { class: 'lbl', style: { textAlign: 'center' } }, `GPU ${g}`)),
      ...ROWS.flatMap((r, ri) => [h('span', { class: 'lbl', style: { textAlign: 'right', color: v.sh[ri] ? 'var(--accent)' : '' } }, r[0]), ...[0, 1, 2, 3].map(g => h('div', { 'data-f': v.sh[ri] && (k === 0 || !V[k - 1].sh[ri]) ? String(k) : null }, cell(ri, g, v.sh[ri])))]));
    const mem = h('div');
    const upd = () => { mem.innerHTML = ''; const n = NS[ni];
      mem.append(barRows(INF_MODELS.slice(0, 3).map(m => ({ t: m.n, v: m.P * v.f(n), c: m.P * v.f(n) > 80e9 ? '#c0392b' : 'var(--accent)' })), { f: x => gbf(x), lw: 90, bw: 200, max: 32.8e9 * 16 }),
        ipEq(`每卡 = ${['16Ψ', '4Ψ + 12Ψ/N', '2Ψ + 14Ψ/N', '16Ψ/N'][k]} 字节（N = ${n}）；每步通信 ${v.comm}`, '12.5px')); };
    upd();
    const el = at(`${k}-${k}`, null, h('div', { class: 'calc', style: { gap: '26px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, grid,
      h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '卡数 N'), seg(NS.map(String), i => { ni = i; upd(); }, ni)), mem, panels[k]())));
    wrap.append(el);
  });
  st.append(h('div', { class: 'note', style: { marginBottom: '8px' } }, '每个长方体是这张卡上的一类状态，分成 4 段；彩色 = 这张卡存着，灰色 = 存在别的卡上。只计参数、梯度、优化器状态（不含激活），超过 80 GB 的标红。'), wrap);
};
