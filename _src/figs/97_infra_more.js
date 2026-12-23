/* ===== 第六部分：训练与推理系统（补充）=====
   图 28.2 一个训练步（浮点格式与舍入在浏览器里真实计算）；图 29.3 FSDP / HSDP 的预取与重叠（按 H100 峰值与链路带宽估算）；
   图 30.2 上下文并行（分块计数为真实统计）；图 32.1 选配置（显存按 16 字节 / 参数与 Megatron 激活公式估算）。 */

/* 通用浮点量化：mb 位尾数、最小正规指数 minE、最大值 mx；超出范围返回 Infinity */
function qfloat(x, mb, minE, mx) {
  if (x === 0) return 0;
  const a = Math.abs(x), e = Math.max(Math.floor(Math.log2(a)), minE), q = 2 ** (e - mb), r = Math.round(a / q) * q;
  return r > mx ? Infinity * Math.sign(x) : Math.sign(x) * r;
}
const FMT = {
  fp32: { n: 'FP32', s: 1, e: 8, m: 23, minE: -126, mx: 3.4028e38 },
  bf16: { n: 'BF16', s: 1, e: 8, m: 7, minE: -126, mx: 3.3895e38 },
  fp16: { n: 'FP16', s: 1, e: 5, m: 10, minE: -14, mx: 65504 },
  e4m3: { n: 'FP8 E4M3', s: 1, e: 4, m: 3, minE: -6, mx: 448 },
  e5m2: { n: 'FP8 E5M2', s: 1, e: 5, m: 2, minE: -14, mx: 57344 },
};
const qf = (x, k) => { const F = FMT[k]; return k === 'fp32' ? Math.fround(x) : qfloat(x, F.m, F.minE, F.mx); };
const SUPD = n => [...String(n)].map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('');
const sci = (x, d = 2) => { if (!isFinite(x)) return '∞（溢出）'; if (x === 0) return '0（下溢）'; if (Math.abs(x) >= .01 && Math.abs(x) < 1e5) return String(+x.toPrecision(d + 2)); const [m, e] = x.toExponential(d).split('e'); return `${m}×10${SUPD(+e)}`; };

/* 图 28.2　一个训练步：流程、浮点格式、FP32 主权重、损失缩放、梯度累积、全局范数裁剪 */
FIG.trainStep = (st, fig) => {
  const STEPS = [['取微批', 'b 条序列', 'op', '4'], ['前向', 'BF16', 'llm', '1'], ['损失 ÷ k', '', 'op', '3,4'], ['反向', 'BF16 梯度', 'llm', '1,3'], ['累积 ×k', '前 k−1 次不通信', 'op', '4'],
    ['梯度同步', 'all-reduce', 'op', '5'], ['裁剪', '全局范数', 'op', '5'], ['优化器步', 'FP32 主权重', 'mlp', '1,2'], ['转回 BF16', '', 'op', '2'], ['清零梯度', '', 'op', '']];
  const flow = h('div', { class: 'lab-row', style: { flexWrap: 'wrap', gap: '3px', justifyContent: 'flex-start' } },
    ...STEPS.flatMap(([n, s, k, f], i) => [h('div', { 'data-f': f }, net(n, s, { kind: k, nolink: true })), i < STEPS.length - 1 ? h('span', { class: 'lab-arr' }, i === 4 ? '⟲→' : '→') : null]));
  // 第 1 步：格式
  const bits = F => h('div', { style: { display: 'flex', gap: '1px' } }, ...[['#c0392b', F.s], ['#4f7fd9', F.e], ['#c26a12', F.m]].flatMap(([c, n]) => Array.from({ length: n }, () => h('i', { style: { width: '6px', height: '14px', background: c, borderRadius: '1px' } }))));
  const W0 = 0.0137, USE = { fp32: '主权重、优化器状态', bf16: '前向反向、权重副本、梯度', fp16: '老一代卡的混合精度，需损失缩放', e4m3: '前向矩阵乘的输入', e5m2: '反向的梯度' };
  const fmtTab = h('div', { style: { display: 'grid', gridTemplateColumns: '78px 200px 70px 86px 92px 70px 92px 1fr', gap: '5px 10px', alignItems: 'center', fontSize: '12.5px' } },
    ...['格式', '位（符号 / 指数 / 尾数）', '指数 / 尾数', '最大值', '最小正规数', '相对精度', `${W0} 存成`, '用在哪'].map(t => h('span', { class: 'lbl', style: { fontSize: '11.5px' } }, t)),
    ...Object.entries(FMT).flatMap(([k, F]) => [h('b', null, F.n), bits(F), h('span', { class: 'num' }, `${F.e} / ${F.m}`), h('span', { class: 'num' }, sci(F.mx, 3)), h('span', { class: 'num' }, sci(2 ** F.minE, 1)),
      h('span', { class: 'num' }, sci(2 ** -F.m, 1)), h('span', { class: 'num', style: { color: Math.abs(qf(W0, k) - W0) / W0 > 1e-6 ? '#c26a12' : '' } }, String(+qf(W0, k).toPrecision(6))), h('span', { class: 'note', style: { fontSize: '12px' } }, USE[k])]));
  // 第 2 步：FP32 主权重
  const D = -3e-5, ROWS = [0, 1, 10, 100, 300];
  let wm = Math.fround(W0), wb = qf(W0, 'bf16'); const rec = {};
  for (let s = 0; s <= 300; s++) { if (ROWS.includes(s)) rec[s] = [wm, qf(wm, 'bf16'), wb]; wm = Math.fround(wm + D); wb = qf(wb + D, 'bf16'); }
  const ulp = 2 ** (Math.floor(Math.log2(W0)) - 7);
  const master = h('div', { class: 'calc', style: { gap: '24px', alignItems: 'flex-start' } },
    h('div', { style: { display: 'grid', gridTemplateColumns: '56px 110px 110px 120px', gap: '4px 10px', fontSize: '12.5px' } },
      ...['第几步', 'FP32 主权重', '它的 BF16 副本', '只用 BF16 更新'].map(t => h('span', { class: 'lbl', style: { fontSize: '11.5px' } }, t)),
      ...ROWS.flatMap(s => [h('span', { class: 'num' }, s), ...rec[s].map((v, j) => h('span', { class: 'num', style: { color: j === 2 && s > 0 ? '#c0392b' : '' } }, v.toFixed(6)))])),
    ipNote(`每步 Adam 的更新约等于学习率：Δw = −3×10⁻⁵。0.0137 附近 BF16 相邻两个数相差 2⁻¹⁴ = ${sci(ulp, 2)}，更新不到半格，<b>加上去又舍回原值</b>：只用 BF16 的那一列 300 步纹丝不动。FP32 主权重的格子细得多（${sci(2 ** (Math.floor(Math.log2(W0)) - 23), 1)}），每一步都记下来；前向用的 BF16 副本从主权重转换而来，攒够半格就跳一次。所以混合精度要多存 4 字节的 FP32 主权重。`, '420px'));
  // 第 3 步：损失缩放
  const GR = [2e-8, 3e-6, 0.4, 3.0], SC = 65536;
  const ls = h('div', { class: 'calc', style: { gap: '24px', alignItems: 'flex-start' } },
    h('div', { style: { display: 'grid', gridTemplateColumns: '70px 110px 120px 120px 110px', gap: '4px 10px', fontSize: '12.5px' } },
      ...['真实梯度', '直接存 FP16', `× ${SC} 后存 FP16`, '除回 FP32', '直接存 BF16'].map(t => h('span', { class: 'lbl', style: { fontSize: '11.5px' } }, t)),
      ...GR.flatMap(g => { const a = qf(g, 'fp16'), b = qf(g * SC, 'fp16'), c = isFinite(b) ? b / SC : b, d = qf(g, 'bf16'); const bad = v => !isFinite(v) || v === 0 || Math.abs(v - g) / g > .005;
        return [h('span', { class: 'num' }, sci(g)), h('span', { class: 'num', style: { color: bad(a) ? '#c0392b' : '' } }, sci(a)), h('span', { class: 'num', style: { color: bad(b / SC) ? '#c0392b' : '' } }, sci(b)), h('span', { class: 'num', style: { color: bad(c) ? '#c0392b' : '' } }, sci(c)), h('span', { class: 'num' }, sci(d))]; })),
    ipNote(`FP16 最小只能表示 2⁻²⁴ ≈ 6×10⁻⁸，更小的梯度直接变 0，接近它的也只剩一两位有效数字。办法是先把损失乘一个大数 S 再反传，梯度整体放大 S 倍落进 FP16 的范围，更新前再除回去。S 太大时大梯度会溢出成 ∞：<b>动态损失缩放</b>检测到 ∞ 就跳过这一步、S 减半，连续若干步（常用 2000）没溢出再翻倍。BF16 的指数位和 FP32 一样，范围够用，不需要这一套。`, '360px'));
  // 第 4 步：梯度累积
  const K = 4, mbRow = (no) => h('div', { class: 'lab-row', style: { gap: '3px', justifyContent: 'flex-start' } },
    ...Array.from({ length: K }, (_, i) => h('div', { class: 'lab-row', style: { gap: '1px' } }, h('span', { class: 'gpb', style: { background: '#4f7fd9', width: '34px' } }, 'F' + (i + 1)), h('span', { class: 'gpb', style: { background: '#2f5fb0', width: '52px' } }, 'B' + (i + 1)),
      (!no || i === K - 1) ? h('span', { class: 'gpb', style: { background: '#e0a040', width: no ? '46px' : '46px' } }, '同步') : null)), h('span', { class: 'gpb', style: { background: '#8a6fb0', width: '40px' } }, '更新'));
  const acc = h('div', { class: 'vstack', style: { gap: '6px' } },
    h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl', style: { width: '120px' } }, '每个微批都同步'), mbRow(false)),
    h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl', style: { width: '120px', color: 'var(--accent)' } }, '前 k−1 个不同步'), mbRow(true)),
    ipEq('全局批 = 微批 2 条 × 累积 4 步 × 数据并行 8 卡 = 64 条序列 × 4096 = 262,144 个 token'),
    ipNote('显存只够放 2 条序列时，连跑 4 个微批、把梯度加在一起再更新一次，等价于一次用 8 条。前 3 个微批的梯度只在本卡累加：DDP 用 <code>no_sync()</code>、DeepSpeed 自动按 <code>gradient_accumulation_steps</code> 处理，通信量降到四分之一。每个微批的损失要除以 k 才是平均；序列长短不一时，更准确的做法是先数清整个全局批的有效 token 数，再按它归一化，否则短序列里的 token 权重偏大。', '900px'));
  // 第 5 步：全局范数裁剪
  const LN = [1.1, 0.8, 1.5, 0.6], gn = Math.sqrt(LN.reduce((a, x) => a + x * x, 0)), MAXN = 1, coef = Math.min(1, MAXN / gn);
  const clip = h('div', { class: 'calc', style: { gap: '26px', alignItems: 'flex-start' } },
    h('div', { style: { display: 'grid', gridTemplateColumns: '54px 92px 92px 110px 120px', gap: '4px 10px', fontSize: '12.5px' } },
      ...['卡', '本卡分片范数', '平方', '正确：全局系数', '错误：各自裁剪'].map(t => h('span', { class: 'lbl', style: { fontSize: '11.5px' } }, t)),
      ...LN.flatMap((n, i) => [h('span', null, 'GPU ' + i), h('span', { class: 'num' }, fmt(n, 2)), h('span', { class: 'num' }, fmt(n * n, 2)), h('span', { class: 'num', style: { color: '#2b8a3e' } }, fmt(coef, 3)), h('span', { class: 'num', style: { color: '#c0392b' } }, fmt(Math.min(1, MAXN / n), 3))]),
      h('span', { class: 'lbl' }, '合计'), h('span'), h('span', { class: 'num' }, fmt(gn * gn, 2)), h('span', { class: 'num' }, `‖g‖ = ${fmt(gn, 3)}`), h('span')),
    ipNote(`裁剪要用整个模型梯度的范数。ZeRO-2/3、FSDP、张量并行下每张卡只有一部分梯度：先各自算平方和，all-reduce 求和后开方得到 ‖g‖ = ${fmt(gn, 3)}，超过上限 1.0，所有分片统一乘 ${fmt(coef, 3)}。如果各卡按自己的分片裁剪，系数各不相同，梯度方向被改变，数据并行时各副本还会逐渐不一致。框架的 <code>clip_grad_norm_</code>、DeepSpeed 的 <code>gradient_clipping</code> 都已处理好；自己写训练循环时最容易在这里出错。`, '420px'));
  const panels = h('div', { class: 'gstack', style: { marginTop: '14px' } },
    at('0-0', null, ipNote('一次参数更新背后的完整流程。后面五步分别看其中的关键环节：用什么精度、为什么要 FP32 主权重、FP16 为什么要损失缩放、梯度累积怎样省通信、裁剪为什么必须用全局范数。', '900px')),
    at('1-1', null, fmtTab), at('2-2', null, master), at('3-3', null, ls), at('4-4', null, acc), at('5-5', null, clip));
  st.append(flow, panels);
};

/* 图 29.3　FSDP / ZeRO-3 的一步：每层临时收集参数；预取让通信藏到计算后面；HSDP 把分片限制在机内 */
FIG.fsdpOverlap = (st, fig) => {
  const PEAK = 989e12, EFF = .5, NVL = 450e9, IB = 50e9;
  const MS = [{ ...INF_MODELS[0], tied: 1 }, { ...INF_MODELS[1], tied: 0 }, { ...INF_MODELS[2], tied: 0 }], TOPO = ['单机 8 卡', '8 机 64 卡：全分片', '8 机 64 卡：HSDP'], TOK = [4096, 16384];
  let mi = 1, ti = 1, ki = 0;
  const out = h('div', { class: 'vstack', style: { gap: '8px' } });
  st.append(h('div', { class: 'calc', style: { gap: '14px', marginBottom: '10px' } },
    h('span', { class: 'lbl' }, '模型'), seg(MS.map(m => m.n), i => { mi = i; draw(); }, mi),
    h('span', { class: 'lbl' }, '布局'), seg(TOPO, i => { ti = i; draw(); }, ti),
    h('span', { class: 'lbl' }, '每卡每微批'), seg(TOK.map(t => t / 1024 + 'K token'), i => { ki = i; draw(); }, ki)), out);
  function sim(L, AG, RS, AR, F, B, pre) {
    const ev = []; let tk = 0, tc = 0, ti2 = 0;
    const comm = (s0, d, kind, i) => { const s = Math.max(s0, tc); tc = s + d; ev.push({ lane: 1, s, e: tc, kind, i }); return tc; };
    const ar = (s0, i) => { if (!AR) return s0; const s = Math.max(s0, ti2); ti2 = s + AR; ev.push({ lane: 2, s, e: ti2, kind: 'ar', i }); return ti2; };
    if (!pre) {
      for (let i = 0; i < L; i++) { const a = comm(tk, AG, 'ag', i); ev.push({ lane: 0, s: a, e: a + F, kind: 'f', i }); tk = a + F; }
      for (let i = L - 1; i >= 0; i--) { const a = comm(tk, AG, 'ag', i); ev.push({ lane: 0, s: a, e: a + B, kind: 'b', i }); tk = a + B; tk = ar(comm(tk, RS, 'rs', i), i); }
    } else {
      const agE = [comm(0, AG, 'ag', 0)];
      for (let i = 0; i < L; i++) { const s = Math.max(agE[i], tk); if (i + 1 < L) agE[i + 1] = comm(s, AG, 'ag', i + 1); ev.push({ lane: 0, s, e: s + F, kind: 'f', i }); tk = s + F; }
      const bE = {}; bE[L - 1] = comm(tk, AG, 'ag', L - 1);
      for (let i = L - 1; i >= 0; i--) { const s = Math.max(bE[i], tk); if (i > 0) bE[i - 1] = comm(s, AG, 'ag', i - 1); ev.push({ lane: 0, s, e: s + B, kind: 'b', i }); tk = s + B; ar(comm(tk, RS, 'rs', i), i); }
    }
    return { ev, end: Math.max(tk, tc, ti2), comp: L * (F + B) };
  }
  const COL = { f: '#4f7fd9', b: '#2f5fb0', ag: '#e0a040', rs: '#b07ad0', ar: '#2b9a8a' };
  function lane(R, scale, title, lanes) {
    const NS = 'http://www.w3.org/2000/svg', Wd = 940, LH = 16, svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('width', Wd + 70); svg.setAttribute('height', lanes.length * (LH + 4) + 4);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    lanes.forEach((nm, j) => { add('text', { x: 64, y: j * (LH + 4) + 13, 'text-anchor': 'end', 'font-size': 11, fill: '#5b6670' }, nm); add('rect', { x: 70, y: j * (LH + 4) + 2, width: Wd, height: LH, fill: '#f5f4f0' }); });
    R.ev.forEach(e => { if (e.lane >= lanes.length) return; add('rect', { x: 70 + e.s * scale, y: e.lane * (LH + 4) + 2, width: Math.max(.6, (e.e - e.s) * scale - .3), height: LH, fill: COL[e.kind] }); });
    add('line', { x1: 70 + R.end * scale, y1: 0, x2: 70 + R.end * scale, y2: lanes.length * (LH + 4) + 2, stroke: '#c0392b', 'stroke-width': 1.5 });
    return h('div', { class: 'vstack', style: { gap: '2px' } }, h('span', { class: 'lbl' }, title), svg);
  }
  function draw() {
    const M = MS[mi], N = ti === 0 ? 8 : 64, T = TOK[ki], V = 151936, Pl = (M.P - (M.tied ? 1 : 2) * V * M.h) / M.L, Pb = 2 * Pl, ACH = PEAK * EFF;
    const F = 2 * Pl * T / ACH, B = 4 * Pl * T / ACH;
    let AG, RS, AR = 0, mem;
    if (ti === 0) { AG = RS = (N - 1) / N * Pb / NVL; mem = 16 * M.P / N; }
    else if (ti === 1) { AG = RS = (N - 1) / N * Pb / IB; mem = 16 * M.P / N; }
    else { AG = RS = 7 / 8 * Pb / NVL; const R = N / 8; AR = 2 * (R - 1) / R * (Pb / 8) / IB; mem = 16 * M.P / 8; }
    const off = sim(M.L, AG, RS, AR, F, B, false), on = sim(M.L, AG, RS, AR, F, B, true), scale = 940 / off.end;
    const lanes = ti === 2 ? ['计算', '机内通信', '机间通信'] : ['计算', ti === 0 ? '机内通信' : '通信'];
    const ms = x => fmt(x * 1e3, x * 1e3 < 10 ? 2 : 1) + ' ms', key = (c, t) => h('span', { class: 'lab-key' }, h('i', { style: { borderTop: `8px solid ${c}`, width: '14px' } }), t);
    out.innerHTML = '';
    out.append(h('div', { class: 'lab-keys' }, key(COL.f, '前向'), key(COL.b, '反向'), key(COL.ag, 'all-gather 参数'), key(COL.rs, 'reduce-scatter 梯度'), ti === 2 ? key(COL.ar, '机间 all-reduce 梯度分片') : null, h('span', { style: { color: '#c0392b' } }, '| 一步结束')),
      lane(off, scale, `不预取：先收集这一层的参数，再算　一步 ${ms(off.end)}，计算只占 ${pct(off.comp / off.end, 0)}`, lanes),
      lane(on, scale, `预取 + 重叠：算第 i 层时就去收集第 i+1 层　一步 ${ms(on.end)}，计算占 ${pct(on.comp / on.end, 0)}`, lanes),
      h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } },
        ipEq(`每层 ${nf(Pl / 1e6)}M 参数：前向 ${ms(F)}、反向 ${ms(B)}；all-gather / reduce-scatter 各 ${ms(AG)}${AR ? `，机间 all-reduce ${ms(AR)}` : ''}　·　每卡模型状态 ${gbf(mem)}`),
        ipNote(ti === 0 ? '机内 NVLink 很快，收集一层参数的时间远小于算这一层，预取后通信几乎完全藏在计算后面。' : ti === 1 ? '64 卡全分片：每层的收集都要走 50 GB/s 的机间网卡，比计算还慢，预取也藏不住，通信成了瓶颈。加大每卡的 token 数（计算变多）能缓解。' : 'HSDP：机内 8 卡分片（走 NVLink），8 台机器之间复制，只在反向时对 1/8 的梯度分片做一次机间 all-reduce。每卡多存一些状态（按 8 卡分而不是 64 卡），换来通信基本藏住。', '360px')));
  }
  draw();
};

/* 图 30.2　上下文并行：Ring Attention、因果负载不均衡与 zigzag 切法、Ulysses */
FIG.ctxPar = (st, fig) => {
  const GC = ['#4f7fd9', '#c26a12', '#2b8a3e', '#8a3fb0'], N = 4, C = 8;
  const CONT = [0, 0, 1, 1, 2, 2, 3, 3], ZIG = [0, 1, 2, 3, 3, 2, 1, 0];
  let ring = 0;
  const blockGrid = (own, rs) => { const g = h('div', { style: { display: 'grid', gridTemplateColumns: `30px repeat(${C}, 26px)`, gap: '2px' } });
    g.append(h('span', { class: 'note', style: { fontSize: '10.5px' } }, 'Q＼KV'), ...Array.from({ length: C }, (_, c) => h('span', { style: { height: '16px', background: GC[own[c]], opacity: .85, borderRadius: '2px', color: '#fff', fontSize: '10px', textAlign: 'center' } }, c)));
    for (let r = 0; r < C; r++) { g.append(h('span', { style: { background: GC[own[r]], opacity: .85, borderRadius: '2px', color: '#fff', fontSize: '10px', textAlign: 'center', lineHeight: '24px' } }, r));
      for (let c = 0; c < C; c++) { const step = ((own[r] - own[c]) % N + N) % N, cur = rs == null ? true : step === rs, done = rs == null ? true : step < rs;
        g.append(h('span', { style: { height: '24px', borderRadius: '2px', background: c > r ? '#f6f5f1' : GC[own[r]], opacity: c > r ? 1 : cur ? .95 : done ? .35 : .12, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '10px', color: '#fff', clipPath: c === r ? 'polygon(0 0, 0 100%, 100% 100%)' : '' } }, c > r ? '' : rs != null && cur ? '●' : '')); } }
    return g; };
  const work = (own, rs) => { const w = Array(N).fill(0); for (let r = 0; r < C; r++) for (let c = 0; c <= r; c++) { const step = ((own[r] - own[c]) % N + N) % N; if (rs == null || step === rs) w[own[r]] += c === r ? .5 : 1; } return w; };
  const bars = (w, title) => h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, title),
    barRows(w.map((v, g) => ({ t: 'GPU ' + g, v, c: GC[g] })), { lw: 50, bw: 160, max: 14, f: v => fmt(v, 1) + ' 块' }),
    h('span', { class: 'note', style: { fontSize: '12px' } }, `最慢的卡 ${fmt(Math.max(...w), 1)} 块，平均 ${fmt(w.reduce((a, b) => a + b) / N, 1)} 块：效率 ${pct(w.reduce((a, b) => a + b) / N / Math.max(...w), 0)}`));
  const ringPanel = (own, label) => { const box = h('div');
    const draw = () => { box.innerHTML = ''; box.append(h('div', { class: 'calc', style: { gap: '26px', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, 'Ring 第几步'), seg(['1', '2', '3', '4', '合计'], i => { ring = i; draw(); }, ring)), blockGrid(own, ring === 4 ? null : ring)),
      h('div', { class: 'vstack', style: { gap: '10px' } }, bars(work(own, ring === 4 ? null : ring), ring === 4 ? `${label}：每张卡总共算的块数` : `${label}：这一步每张卡算的块数`),
        ipNote(ring === 4 ? '下三角每格是一块 Q × K<sup>T</sup>（对角块只算一半，记 0.5）。' : `第 ${ring + 1} 步：每张卡用自己的 Q 和手里的 K、V 块算（●），然后把 K、V 发给下一张卡。${ring === 0 ? '第 1 步用的是自己的 K、V。' : ''}发送与计算重叠，和 FlashAttention 一样用在线 softmax 把各步的结果合起来。`, '330px')))); };
    draw(); return box; };
  // Ulysses
  const ulg = (byHead) => { const g = h('div', { style: { display: 'grid', gridTemplateColumns: `36px repeat(8, 20px)`, gap: '2px' } });
    g.append(h('span', { class: 'note', style: { fontSize: '10.5px' } }, ''), ...Array.from({ length: 8 }, (_, j) => h('span', { class: 'note', style: { fontSize: '10px', textAlign: 'center' } }, 'h' + j)));
    for (let r = 0; r < 8; r++) { g.append(h('span', { class: 'note', style: { fontSize: '10.5px' } }, 't块' + r)); for (let j = 0; j < 8; j++) g.append(h('span', { style: { height: '16px', borderRadius: '2px', background: GC[byHead ? j >> 1 : r >> 1], opacity: .85 } })); }
    return g; };
  const uly = h('div', { class: 'calc', style: { gap: '18px', alignItems: 'center' } },
    h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '按序列切：每卡 1/4 的 token、全部 8 个头'), ulg(false)),
    h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px' } }, h('span', { class: 'tag2' }, 'all-to-all'), h('span', { class: 'lab-arr' }, '⇄')),
    h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '按头切：每卡全部 token、2 个头'), ulg(true)),
    ipNote('DeepSpeed-Ulysses：投影出 Q、K、V 后做一次 all-to-all，从「每卡一段 token、所有头」换成「每卡所有 token、几个头」，各卡对完整序列算自己那几个头的注意力（可直接用 FlashAttention），再 all-to-all 换回来。每卡通信量约 4 · s · h / N，序列长度和卡数同比增加时保持不变；但并行度不能超过头数，GQA 下受 KV 头数限制（Qwen3-8B 只有 8 个 KV 头）。', '330px'));
  const M = INF_MODELS[1], s = 131072, per = 34 * s * M.h, full = 2 * s * M.h * M.L + per;
  st.append(h('div', { class: 'gstack' },
    at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } }, ipEq(`Qwen3-8B，128K token：每层激活 34 · s · h = ${gbf(per)}；36 层全部重计算后仍要 2 · s · h · L + 一层 = ${gbf(full)}，加上模型状态已逼近 80 GB`),
      ipNote('张量并行只能把激活切到机内 8 卡，而且头数有限；长序列时激活随长度线性增长、注意力计算随长度平方增长，单卡放不下也算不完。上下文并行（CP）把序列切成几段分到不同的卡上：除注意力外的层都逐 token 独立，各算各的；只有注意力需要看到别的段的 K、V。', '900px'))),
    at('1-1', null, ringPanel(CONT, '连续切法')),
    at('2-2', null, h('div', { class: 'calc', style: { gap: '26px', alignItems: 'flex-start' } }, blockGrid(CONT, null), bars(work(CONT, null), '连续切法：每张卡总共算的块数'),
      ipNote('因果掩码下，后面的 token 要看的前文更多。按顺序切成 4 段，GPU 3 拿到最后两段，要算 14 块；GPU 0 只算 2 块，大部分时间在等。', '300px'))),
    at('3-3', null, ringPanel(ZIG, 'zigzag 切法')),
    at('4-4', null, uly)));
  return { step: k => { if (k === 1 || k === 3) { ring = 0; } } };
};

/* 图 32.1　选配置：给定模型、卡数、序列长度，每种方案每卡要多少显存，先选能放下的最简单方案 */
FIG.planner = (st, fig) => {
  const MS = INF_MODELS, NG = [8, 16, 64, 256], SQ = [4096, 32768], MEM = [80e9, 141e9];
  let mi = 1, gi = 0, si = 0, ri = 0, mem = 0;
  const out = h('div');
  st.append(h('div', { class: 'vstack', style: { gap: '6px', marginBottom: '10px' } },
    h('div', { class: 'calc', style: { gap: '12px' } }, h('span', { class: 'lbl' }, '模型'), seg(MS.map(m => m.n), i => { mi = i; draw(); }, mi), h('span', { class: 'lbl' }, '卡数'), seg(NG.map(n => n + ' 卡'), i => { gi = i; draw(); }, gi)),
    h('div', { class: 'calc', style: { gap: '12px' } }, h('span', { class: 'lbl' }, '序列'), seg(SQ.map(s => s / 1024 + 'K'), i => { si = i; draw(); }, si), h('span', { class: 'lbl' }, '激活'), seg(['选择性重计算', '全部重计算'], i => { ri = i; draw(); }, ri),
      h('span', { class: 'lbl' }, '每卡显存'), seg(['80 GB（H100）', '141 GB（H200）'], i => { mem = i; draw(); }, mem))), out);
  function draw() {
    const M = MS[mi], N = NG[gi], s = SQ[si], P = M.P, per = 34 * s * M.h, act = ri ? 2 * s * M.h * M.L + per : per * M.L, Pl = P / M.L, cap = MEM[mem] * .85;
    const tp = 8, dpT = Math.max(1, N / tp);
    // 1F1B 下第一级要同时存约 pp 个微批、每个 L/pp 层的激活，合起来仍约等于整个模型的激活 ÷ tp
    const ppNeed = (() => { for (const pp of [2, 4, 8, 16]) { if (pp * tp > N) break; if (4 * P / tp / pp + 12 * P / N + act / tp < cap) return pp; } return 0; })();
    const S = [
      { n: 'DDP', fw: 'PyTorch DDP', m: 16 * P + act, c: '每步 all-reduce 一次梯度' },
      { n: 'ZeRO-1', fw: 'DeepSpeed stage 1', m: (4 + 12 / N) * P + act, c: '同 DDP；梯度累积时也只在最后通信' },
      { n: 'ZeRO-2', fw: 'DeepSpeed stage 2', m: (2 + 14 / N) * P + act, c: '单步同 DDP；梯度累积时每个微批都要 reduce-scatter' },
      { n: 'ZeRO-3 / FSDP', fw: 'FSDP2 · DeepSpeed stage 3', m: 16 * P / N + act + 2 * 2 * Pl, c: '约 1.5 倍 DDP，每层临时收集参数' },
      { n: 'ZeRO-3 + CPU 卸载', fw: 'DeepSpeed offload_optimizer', m: 4 * P / N + act + 2 * 2 * Pl, c: '优化器在 CPU 上算，慢；每卡另需内存 ' + gbf(12 * P / N), slow: 1 },
      { n: `TP 8 + 分布式优化器（DP ${dpT}）`, fw: 'Megatron-Core', m: 4 * P / tp + 12 * P / (tp * dpT) + act / tp, c: '每层 4 次机内 all-reduce；激活随序列并行 ÷ 8', need: N >= 8 },
      { n: ppNeed > 1 ? `TP 8 × PP ${ppNeed}` : 'TP 8 × PP', fw: 'Megatron-Core', m: ppNeed ? 4 * P / tp / ppNeed + 12 * P / N + act / tp : Infinity, c: '流水线气泡；1F1B 下激活并不随 PP 减少', need: ppNeed > 1 },
    ];
    const ok = S.map(x => x.need !== false && x.m < cap), rec = S.findIndex((x, i) => ok[i] && !x.slow), recI = rec >= 0 ? rec : S.findIndex((x, i) => ok[i]);
    const maxM = Math.max(MEM[mem] * 1.25, ...S.filter((x, i) => isFinite(x.m) && x.need !== false).map(x => Math.min(x.m, MEM[mem] * 6)));
    const W = 380;
    out.innerHTML = '';
    const rows = h('div', { style: { display: 'grid', gridTemplateColumns: '190px 150px ' + (W + 10) + 'px 1fr', gap: '5px 10px', alignItems: 'center', fontSize: '12.5px' } },
      h('span', { class: 'lbl' }, '方案'), h('span', { class: 'lbl' }, '框架 / 开关'), h('span', { class: 'lbl' }, `每卡显存（红线：${MEM[mem] / 1e9} GB × 85%）`), h('span', { class: 'lbl' }, '通信与代价'));
    S.forEach((x, i) => { const na = x.need === false || !isFinite(x.m);
      rows.append(h('b', { style: { color: i === recI ? 'var(--accent)' : na ? '#aaa' : '' } }, (i === recI ? '★ ' : '') + x.n), h('span', { class: 'note', style: { fontSize: '12px' } }, x.fw),
        h('div', { style: { position: 'relative', width: W + 'px', height: '16px', background: '#f3f3f1', borderRadius: '2px' } },
          na ? h('span', { class: 'note', style: { fontSize: '11px', paddingLeft: '4px' } }, '卡数不够，不适用') : h('div', { style: { width: Math.min(W, x.m / maxM * W) + 'px', height: '16px', borderRadius: '2px', background: ok[i] ? (i === recI ? '#8a2b1f' : '#6f9a6a') : '#d9a09a' } }),
          na ? null : h('span', { class: 'num', style: { position: 'absolute', left: Math.min(W - 60, x.m / maxM * W + 4) + 'px', top: 0, fontSize: '11px', lineHeight: '16px', color: x.m / maxM * W > W - 60 ? '#fff' : '#333' } }, gbf(x.m)),
          h('div', { style: { position: 'absolute', left: cap / maxM * W + 'px', top: '-3px', height: '22px', borderLeft: '2px dashed #d6336c' } })),
        h('span', { class: 'note', style: { fontSize: '12px' } }, x.c)); });
    const R = recI >= 0 ? S[recI] : null;
    out.append(rows, h('div', { class: 'vstack', style: { marginTop: '10px', gap: '6px' } }, R ? ipEq(`推荐：<b>${R.n}</b>　·　激活 ${gbf(act)}（${ri ? '全部重计算' : '选择性重计算'}，微批 1 条）`) : ipEq('这些方案都放不下：换全部重计算、加卡、或再加上下文并行（图 30.2）切序列。'),
      ipNote('选择顺序：能用 DDP 就用 DDP（最快、最简单）；放不下先切优化器状态（ZeRO-1，通信不变），再切梯度（ZeRO-2：梯度只存一份分片，累积时每个微批都得 reduce-scatter）；还不够切参数（ZeRO-3 / FSDP），卡多跨机时用 HSDP；模型大到单层都很重、或要更长序列时上 Megatron 的张量 + 流水线并行；CPU 卸载只在卡太少时兜底。估算只计模型状态和激活，实际还要留出通信缓冲、临时显存和碎片，所以按 85% 判断。', '980px')));
  }
  draw();
};
