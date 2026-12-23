/* ===== 第六部分：训练与推理系统（二）=====
   张量并行（小矩阵手算验证）、流水线调度（浏览器里按依赖关系实时排程）、多维并行布局、RL 训练系统的时间线。 */
const mm = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
function matCube(nm, M, o = {}) {
  return h('div', { class: 'citem', 'data-f': o.f || null }, h('div', { class: 'cn', html: nm }),
    cube({ w: o.w || M[0].length * 26, hgt: M.length * 16, d: 8, rows: M.map(r => ({ t: r.map(x => String(Math.round(x * 100) / 100)).join('  '), fill: o.fill || '#eef1f5' })), dims: o.dims || {} }),
    o.note ? h('div', { class: 'cnote', html: o.note }) : null);
}

/* 图 30.1　张量并行：MLP 按列切、按行切，一次 all-reduce */
FIG.tpMLP = (st, fig) => {
  const X = [[1, 2], [-1, 1]], W1 = [[1, 0, 2, -1], [0, 1, 1, 1]], W2 = [[1, 0], [0, 1], [1, 1], [-1, 2]];
  const relu = M => M.map(r => r.map(x => Math.max(0, x)));
  const cols = (M, a, b) => M.map(r => r.slice(a, b)), rowsOf = (M, a, b) => M.slice(a, b);
  const Y = relu(mm(X, W1)), Z = mm(Y, W2);
  const Y0 = relu(mm(X, cols(W1, 0, 2))), Y1 = relu(mm(X, cols(W1, 2, 4))), Z0 = mm(Y0, rowsOf(W2, 0, 2)), Z1 = mm(Y1, rowsOf(W2, 2, 4));
  const add = (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j]));
  const gpu = (g, W1g, Yg, W2g, Zg) => h('div', { class: 'vstack', style: { gap: '2px', padding: '6px 10px', border: '1px dashed var(--line2)', borderRadius: '6px' } },
    h('span', { class: 'lbl' }, `GPU ${g}`),
    h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '6px' } },
      matCube('X', X, { fill: '#c9d9ef', f: '0,1' }), h('span', { class: 'big-eq' }, '×'),
      matCube(`W<sub>1</sub> 第 ${g * 2}–${g * 2 + 1} 列`, W1g, { fill: '#e7dcf1', f: '1' }), h('span', { class: 'big-eq', 'data-s': '1' }, '→'),
      h('div', { 'data-s': '1' }, matCube('ReLU 后 Y<sub>' + g + '</sub>', Yg, { f: '1' })), h('span', { class: 'big-eq', 'data-s': '2' }, '×'),
      h('div', { 'data-s': '2' }, matCube(`W<sub>2</sub> 第 ${g * 2}–${g * 2 + 1} 行`, W2g, { fill: '#e7dcf1', f: '2' })), h('span', { class: 'big-eq', 'data-s': '2' }, '='),
      h('div', { 'data-s': '2' }, matCube('部分和 Z<sub>' + g + '</sub>', Zg, { fill: '#f6e3c8', f: '2,3' }))));
  const g0 = gpu(0, cols(W1, 0, 2), Y0, rowsOf(W2, 0, 2), Z0), g1 = gpu(1, cols(W1, 2, 4), Y1, rowsOf(W2, 2, 4), Z1);
  const ar = h('div', { class: 'citem', 'data-s': '3', 'data-f': '3' }, h('div', { class: 'cn' }, 'all-reduce：Z<sub>0</sub> + Z<sub>1</sub>'), matCube('Z', add(Z0, Z1), { fill: '#d9e6c9' }));
  ar.querySelector('.cn').innerHTML = 'all-reduce：Z<sub>0</sub> + Z<sub>1</sub>';
  fig.wire(g0, ar, { s: '3' }); fig.wire(g1, ar, { s: '3' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('本书模型一层 MLP：X [s, 2048] × W<sub>gate/up</sub> [2048, 6144] → SwiGLU → × W<sub>down</sub> [6144, 2048]'),
    ipNote('模型大到一张卡放不下一层，或者想让一层算得更快，就把这一层的矩阵切到几张卡上（张量并行，TP）。下面用 2 张卡、2 × 2 的小矩阵手算；激活函数换成 ReLU 便于手算，SwiGLU 同样是逐元素的，结论不变。'))));
  ins.append(at('1-1', null, ipNote('W<sub>1</sub> 按列切：每张卡算隐藏层的一半（X 每张卡都有一份）。激活函数逐元素作用，每张卡在自己那一半上算就行，不需要通信。')));
  ins.append(at('2-2', null, ipNote('W<sub>2</sub> 按行切，正好接上一步切出的那一半隐藏层：每张卡得到的是完整形状、但只算了一半求和项的「部分和」。')));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`单卡直接算：Z = ReLU(X W<sub>1</sub>) W<sub>2</sub> = [[${Z[0].join(', ')}], [${Z[1].join(', ')}]]　　两卡部分和相加：[[${add(Z0, Z1)[0].join(', ')}], [${add(Z0, Z1)[1].join(', ')}]]`),
    ipNote('先列切、再行切，整个 MLP 前向只需要一次 all-reduce；反向同样一次。如果两层都按列切，中间就要多一次通信。这就是 Megatron-LM 的切法。'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('注意力按头切：16 个查询头、8 组 KV → TP = 2 时每卡 8 个查询头、4 组 KV；W<sub>O</sub> 按行切，再一次 all-reduce'),
    ipNote('每个头的计算本来就互相独立，按头切天然不需要通信；QKV 投影相当于按列切，输出投影 W<sub>O</sub> 按行切，和 MLP 一个道理。所以每层前向 2 次 all-reduce（注意力一次、MLP 一次），反向 2 次。TP 的度数不能超过 KV 组数，否则 KV 头要复制。'))));
  ins.append(at('5-5', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('每次 all-reduce 的数据量 = s · b · h × 2 字节；s = 4096，h = 2048 时 16 MB，每层前向反向共 4 次'),
    ipNote('序列并行（Megatron 的 SP）：LayerNorm、dropout 这些部分在 TP 的各卡上本来是重复计算、重复存储的，把它们沿序列维度切开，每卡只算 1/t 的 token；原来的 all-reduce 拆成 reduce-scatter + all-gather，通信量不变，激活显存再降为 1/t。TP 每层都要通信、量也大，所以通常限制在一台机器内（NVLink），度数不超过 8。'))));
  st.append(h('div', { class: 'calc', style: { gap: '30px', flexWrap: 'nowrap', alignItems: 'center' } }, h('div', { class: 'vstack', style: { gap: '10px' } }, g0, g1), ar), ins);
};

/* 图 31.1　流水线并行：按依赖关系排程，比较 GPipe 与 1F1B 的气泡和显存 */
FIG.pipeline = (st, fig) => {
  const schedule = (p, m, kind) => {        // F 耗时 1，B 耗时 2
    const ord = Array.from({ length: p }, (_, i) => {
      if (kind === 'gpipe') return [...Array(m).keys()].map(j => ['F', j]).concat([...Array(m).keys()].map(j => ['B', j]));
      const w = Math.min(m, p - 1 - i), o = []; let f = 0, b = 0;
      for (; f < w; f++) o.push(['F', f]);
      while (b < m) { if (f < m) o.push(['F', f++]); o.push(['B', b++]); }
      return o;
    });
    const end = {}, ev = [], free = Array(p).fill(0), idx = Array(p).fill(0); let left = p * 2 * m, guard = 0;
    while (left && guard++ < 100000) {
      for (let i = 0; i < p; i++) { if (idx[i] >= ord[i].length) continue; const [t, j] = ord[i][idx[i]];
        const dep = t === 'F' ? (i ? end[`F${i - 1},${j}`] : 0) : (i < p - 1 ? end[`B${i + 1},${j}`] : end[`F${i},${j}`]);
        if (dep === undefined) continue; const s = Math.max(free[i], dep), d = t === 'F' ? 1 : 2;
        end[`${t}${i},${j}`] = s + d; free[i] = s + d; ev.push({ i, t, j, s, d }); idx[i]++; left--; }
    }
    const T = Math.max(...free), busy = p * m * 3;
    let peak = 0; for (let i = 0; i < p; i++) { let c = 0, pk = 0; ev.filter(e => e.i === i).sort((a, b) => a.s - b.s).forEach(e => { c += e.t === 'F' ? 1 : -1; pk = Math.max(pk, c); }); peak = Math.max(peak, pk); }
    return { ev, T, bubble: 1 - busy / (p * T), peak };
  };
  const COL = ['#4f7fd9', '#2b8a3e', '#c26a12', '#7a3fd6', '#c0392b', '#0b7285', '#a61e4d', '#5c940d'];
  const gantt = (S, p, u) => h('div', { class: 'vstack', style: { gap: '3px' } }, ...Array.from({ length: p }, (_, i) => h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } },
    h('span', { class: 'lbl', style: { width: '52px' } }, `GPU ${i}`),
    h('div', { style: { position: 'relative', width: S.T * u + 'px', height: '18px', background: '#f3f3f1', borderRadius: '2px' } },
      ...S.ev.filter(e => e.i === i).map(e => h('span', { style: { position: 'absolute', left: e.s * u + 'px', width: e.d * u - 1 + 'px', top: 0, height: '18px', borderRadius: '2px', background: COL[e.j % 8], opacity: e.t === 'F' ? .55 : 1, color: '#fff', fontSize: '10px', textAlign: 'center', lineHeight: '18px' } }, (e.t === 'F' ? 'F' : 'B') + e.j))))));
  const box = h('div'); let cfg = { p: 4, m: 1, kind: 'gpipe' };
  const draw = () => { const { p, m, kind } = cfg, S = schedule(p, m, kind), u = Math.min(22, 860 / S.T); box.innerHTML = '';
    box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, gantt(S, p, u),
      ipEq(`p = ${p} 个阶段，m = ${m} 个微批次（F 耗时 1，B 耗时 2）：总时长 ${S.T}，气泡 ${pct(S.bubble, 0)}（公式 (p − 1)/(m + p − 1) = ${pct((p - 1) / (m + p - 1), 0)}）；单卡最多同时存 ${S.peak} 个微批次的激活`))); };
  const ctlM = seg(['m = 1', 'm = 4', 'm = 8', 'm = 16'], i => { cfg.m = [1, 4, 8, 16][i]; draw(); }, 0);
  const ctlK = seg(['GPipe', '1F1B'], i => { cfg.kind = ['gpipe', '1f1b'][i]; draw(); }, 0);
  const setSeg = (sg, i) => sg.querySelectorAll('button').forEach((b, j) => b.classList.toggle('on', i === j));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, ipNote('流水线并行（PP）：把 28 层按顺序切成 4 段放到 4 张卡上，卡之间只传边界上的激活（和梯度），通信量小，适合跨机器。问题是依赖：GPU 1 要等 GPU 0 算完才能开始，只有 1 个批次时，任一时刻只有一张卡在干活。')));
  ins.append(at('1-1', null, ipNote('GPipe：把一个批次切成 m 个微批次，GPU 0 算完第 1 个就交给 GPU 1，自己接着算第 2 个，流水线就转起来了。气泡（空闲）只剩开头和结尾的斜坡。代价是先做完全部前向，要同时存 m 个微批次的激活。')));
  ins.append(at('2-2', null, ipNote('1F1B：每张卡先做几个前向「预热」，之后一前一后交替，算完一个微批次的反向就能释放它的激活。气泡和 GPipe 一样，但每张卡同时存的激活从 m 个降到最多 p 个，m 可以开得很大。Megatron 默认用它。')));
  ins.append(at('3-3', null, ipNote('气泡比例 (p − 1)/(m + p − 1)：微批次越多越小。交错式（interleaved）让每张卡负责几段不相邻的层（虚拟阶段 v），气泡再降为原来的 1/v，代价是通信次数变多。DeepSeek-V3 的 DualPipe 让前向和反向的计算与通信互相重叠，进一步压缩气泡。')));
  st.append(h('div', { class: 'calc', style: { gap: '12px', marginBottom: '8px' } }, ctlK, ctlM), box, ins);
  draw();
  return { step: k => { const C = [[1, 'gpipe'], [8, 'gpipe'], [8, '1f1b'], [16, '1f1b']][k]; cfg.m = C[0]; cfg.kind = C[1]; setSeg(ctlM, [1, 4, 8, 16].indexOf(C[0])); setSeg(ctlK, C[1] === 'gpipe' ? 0 : 1); draw(); } };
};

/* 图 31.2　把并行方式摆到 64 张卡上：张量并行在机内，流水线跨机，数据并行在最外层 */
FIG.parallel4d = (st, fig) => {
  const NODES = 8, G = 8;
  const COLS = ['#4f7fd9', '#2b8a3e', '#c26a12', '#7a3fd6', '#c0392b', '#0b7285', '#a61e4d', '#5c940d'];
  const grid = (colorOf, labelOf) => h('div', { class: 'vstack', style: { gap: '4px' } }, ...Array.from({ length: NODES }, (_, n) => h('div', { class: 'calc', style: { gap: '3px', flexWrap: 'nowrap' } },
    h('span', { class: 'lbl', style: { width: '48px' } }, `机器 ${n}`),
    h('div', { style: { display: 'flex', gap: '3px', padding: '3px', border: '1px solid var(--line2)', borderRadius: '5px' } }, ...Array.from({ length: G }, (_, g) => { const r = n * G + g;
      return h('span', { style: { width: '26px', height: '22px', borderRadius: '3px', background: colorOf(r), color: '#fff', fontSize: '10px', textAlign: 'center', lineHeight: '22px' } }, labelOf(r)); })))));
  const TP = 8, PP = 4, DP = 2;
  const views = [
    [r => '#9aa3ab', r => r, '64 张卡：8 台机器，每台 8 张，机内 NVLink 互联（约 450 GB/s 单向），机器之间走网卡（400 Gb/s ≈ 50 GB/s），机内快约 9 倍。'],
    [r => COLS[Math.floor(r / TP) % 8], r => 'T' + (r % TP), `张量并行 TP = ${TP}：同一台机器的 8 张卡切同一层的矩阵（颜色相同 = 同一个 TP 组）。TP 每层都要 all-reduce，必须放在最快的机内链路上。`],
    [r => COLS[Math.floor(r / TP) % PP], r => 'S' + (Math.floor(r / TP) % PP), `流水线 PP = ${PP}：每 4 台机器串成一条流水线，每台负责 1/4 的层（S0–S3）。PP 只在相邻阶段之间传激活，量小，可以跨机器。`],
    [r => Math.floor(r / (TP * PP)) ? '#c26a12' : '#4f7fd9', r => 'D' + Math.floor(r / (TP * PP)), `数据并行 DP = ${DP}：上下两组各是一份完整的模型副本，吃不同的数据，梯度在对应的卡之间 all-reduce（或用 ZeRO 切分）。8 × 4 × 2 = 64。`],
  ];
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  views.forEach(([c, l, t], k) => ins.append(at(`${k}-${k}`, null, h('div', { class: 'calc', style: { gap: '26px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, grid(c, l), ipNote(t, '400px')))));
  {
    const ep = h('div', { class: 'calc', style: { gap: '20px', flexWrap: 'nowrap', alignItems: 'center' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, ...[0, 1, 2, 3].map(g => h('div', { class: 'calc', style: { gap: '4px', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '48px' } }, `GPU ${g}`),
        ...[0, 1, 2, 3, 4, 5].map(t => h('span', { style: { width: '16px', height: '16px', borderRadius: '50%', background: COLS[(g * 3 + t * 5) % 4] } })),
        h('span', { class: 'note', style: { margin: '0 6px' } }, '→ all-to-all →'),
        net(`专家 ${g * 2}、${g * 2 + 1}`, '', { kind: 'mlp', attrs: { style: { padding: '1px 8px', minWidth: '0', background: COLS[g] + '33' } } })))),
      ipNote('MoE 再加一维专家并行（EP）：不同的专家放在不同的卡上。每张卡上的 token 按路由结果（圆点颜色 = 要去的专家所在的卡）通过 all-to-all 发到对应的卡，算完再 all-to-all 发回来（第 23 章）。这两次 all-to-all 是 MoE 训练和推理的主要通信开销。', '380px'));
    ins.append(at('4-4', null, ep));
  }
  ins.append(at('5-5', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, ...['', '规模', 'TP', 'PP', 'DP', '其他'].map(t => h('th', null, t))),
      h('tr', null, h('td', null, 'Llama 3 405B'), h('td', null, '16K 张 H100'), h('td', null, '8'), h('td', null, '16'), h('td', null, '最多 128（FSDP）'), h('td', null, '长上下文阶段加上下文并行 CP')),
      h('tr', null, h('td', null, 'DeepSeek-V3'), h('td', null, '2048 张 H800'), h('td', null, '不用'), h('td', null, '16（DualPipe）'), h('td', null, 'ZeRO-1'), h('td', null, 'EP = 64，跨 8 台机器'))),
    ipNote('选择的顺序：先看一层能否放进一张卡、能否接受机内 TP；层数太多再加 PP 跨机；剩下的卡做 DP（配合 ZeRO 省显存）；序列很长时加上下文并行（CP，把序列切到多卡，注意力用 Ring Attention 或 Ulysses）；MoE 加 EP。DeepSeek-V3 的显存足够省（MLA、FP8、重计算），干脆不用 TP，避免它昂贵的通信。'))));
  st.append(ins);
};

/* 图 33.1　RL 训练系统：一轮 GRPO 的时间都花在哪 */
FIG.rlSystem = (st, fig) => {
  const r = RL.rng(11), gs = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const NG = 8, PER = 8, lens = Array.from({ length: NG * PER }, () => Math.round(Math.min(16000, Math.exp(7.2 + .7 * gs()))));
  const gpuMax = Array.from({ length: NG }, (_, g) => Math.max(...lens.slice(g * PER, g * PER + PER)));
  const T = Math.max(...gpuMax), meanLen = lens.reduce((a, b) => a + b) / lens.length;
  const COLR = { roll: '#4f7fd9', lp: '#c26a12', train: '#2b8a3e', sync: '#7a3fd6', idle: '#e9e9e6' };
  const phase = { roll: T / 1000 * 2.0, lp: 6, train: 22, sync: 3 };
  const bar = (segs, W = 640, tot) => { tot = tot || segs.reduce((a, s) => a + s[0], 0); return h('div', { style: { display: 'flex', width: W + 'px', height: '20px', borderRadius: '3px', overflow: 'hidden' } }, ...segs.map(([v, c, t]) => h('span', { title: t, style: { width: v / tot * W + 'px', background: c, color: '#fff', fontSize: '10.5px', lineHeight: '20px', textAlign: 'center', whiteSpace: 'nowrap', overflow: 'hidden' } }, v / tot * W > 50 ? t : ''))); };
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  const tot = phase.roll + phase.lp + phase.train + phase.sync;
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '8px' } },
    bar([[phase.roll, COLR.roll, `生成 rollout ${Math.round(phase.roll / tot * 100)}%`], [phase.lp, COLR.lp, '算 log π'], [phase.train, COLR.train, '训练'], [phase.sync, COLR.sync, '同步']]),
    h('div', { class: 'calc', style: { gap: '18px' } }, ...[['生成', COLR.roll, '推理引擎（vLLM / SGLang）逐 token 解码 64 条回答'], ['算 log π', COLR.lp, '训练引擎对回答算 π_old、π_ref 的概率'], ['训练', COLR.train, 'FSDP / Megatron 前向反向、更新'], ['同步', COLR.sync, '新权重发回推理引擎']].map(([a, c, t]) => h('span', { class: 'note' }, h('b', { style: { color: c } }, a), '：' + t))),
    ipNote('一轮 GRPO（第 13 章）分四段，用两套引擎：生成用推理引擎（分页缓存、连续批处理，第 27 章），训练用训练框架（ZeRO、TP、PP，前几章）。推理模型的回答动辄上万 token，生成通常占一轮时间的大半。各段耗时为示意。'))));
  {
    const u = 540 / T;
    const rows = gpuMax.map((mx, g) => h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '52px' } }, `GPU ${g}`),
      h('div', { style: { position: 'relative', width: '540px', height: '16px', background: COLR.idle, borderRadius: '2px' } },
        ...lens.slice(g * PER, g * PER + PER).sort((a, b) => b - a).slice(0, 1).map(l => h('span', { style: { position: 'absolute', left: 0, width: l * u + 'px', height: '16px', background: COLR.roll, opacity: .9, borderRadius: '2px' } })),
        h('span', { style: { position: 'absolute', left: (lens.slice(g * PER, g * PER + PER).reduce((a, b) => a + b) / PER) * u + 'px', top: '-2px', height: '20px', borderLeft: '2px solid #fff' } })),
      h('span', { class: 'num', style: { fontSize: '11px', whiteSpace: 'nowrap', width: '80px' } }, `最长 ${nf(mx)}`)));
    const util = lens.reduce((a, b) => a + b) / (NG * PER) / T;
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '64 条回答分到 8 张卡（蓝 = 这张卡在生成，白线 = 本卡平均长度，灰 = 空等）'), ...rows),
      ipNote(`回答长度是长尾分布（这里平均 ${nf(meanLen)} token，最长 ${nf(T)}）。一张卡上只要有一条特别长，整张卡就要一直解码到它结束，而全体都要等最慢的那张卡。按 token 算，生成阶段的利用率只有约 ${pct(util, 0)}。缓解办法：连续批处理让短的先退出、换新请求；把超长的回答截断到下一轮接着生成（partial rollout，Kimi k1.5）。`, '300px'))));
  }
  {
    const W = 640, ph = phase, cyc = ph.roll + ph.lp + ph.train + ph.sync;
    const colo = h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '共置：同一批卡轮流当推理引擎和训练引擎（2 轮）'),
      bar([[ph.roll, COLR.roll, '生成'], [ph.lp, COLR.lp, 'log π'], [ph.train, COLR.train, '训练'], [ph.sync, COLR.sync, '切换'], [ph.roll, COLR.roll, '生成'], [ph.lp, COLR.lp, 'log π'], [ph.train, COLR.train, '训练'], [ph.sync, COLR.sync, '切换']], W, cyc * 2));
    const dis = h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '分离：推理卡和训练卡各干各的，训练用上一轮的回答（相差 1 步）'),
      bar([[ph.roll, COLR.roll, '生成 1'], [ph.sync, COLR.sync, '收权重'], [ph.roll, COLR.roll, '生成 2'], [ph.sync, COLR.sync, '收权重'], [Math.max(0, cyc * 2 - 2 * (ph.roll + ph.sync)), COLR.idle, '']], W, cyc * 2),
      bar([[ph.roll, COLR.idle, '等第 1 批'], [ph.lp, COLR.lp, 'log π'], [ph.train, COLR.train, '训练 1'], [ph.sync, COLR.sync, '发权重'], [ph.roll - ph.lp - ph.train - ph.sync > 0 ? ph.roll - ph.lp - ph.train - ph.sync : 0, COLR.idle, '空等'], [ph.lp, COLR.lp, 'log π'], [ph.train, COLR.train, '训练 2']], W, cyc * 2));
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, h('div', { class: 'vstack', style: { gap: '10px' } }, colo, dis),
      ipNote('共置（verl 的 HybridEngine）：同一批卡先当推理引擎生成，再把权重重新切分（reshard）成训练布局去训练，显存里两种状态要来回腾挪，但没有卡闲着等别的卡。分离（OpenRLHF 等用 Ray 编排）：推理和训练用不同的卡同时工作，生成下一批时训练这一批，代价是训练用的回答来自旧一步的策略。', '320px'))));
  }
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('本书模型 BF16 权重 3.4 GB：机内 NVLink 约 7.5 ms，跨机 50 GB/s 约 0.07 s；72B 模型 145 GB，跨机约 2.9 s'),
    ipNote('每轮训练完都要把新权重送到推理引擎。两边的切分方式不同（训练端 FSDP 按参数平铺切，推理端按 TP 切矩阵），所以要么先收集再按推理布局重切，要么逐层流式发送。模型越大，这一步越不能忽略；共置时它变成显存里的重切分，分离时是跨机器的广播。'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('ρ = π<sub>θ</sub>(y) / π<sub>old</sub>(y)：回答由落后 k 步的策略生成时，π<sub>old</sub> 就取当时那个版本的概率'),
    ipNote('异步之后，训练用的数据不再是当前策略生成的（off-policy）。PPO / GRPO 的重要性比率和裁剪（第 12 章）本来就是为「数据来自稍旧的策略」设计的，落后 1–2 步通常没问题；落后太多时比率被大量裁剪，梯度失效。完全异步的系统（如 AReaL）会限制最大落后步数，并按版本记录每条回答的 π<sub>old</sub>。'))));
  st.append(ins);
};
