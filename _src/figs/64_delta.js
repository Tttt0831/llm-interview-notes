/* 图 8.3　Gated DeltaNet：从线性注意力到 delta 规则再到门控
   手算用 2 维的小例子；存取效果借用第 20 层第 13 号头对 7 个 token 的真实 k、v（它们来自 softmax 注意力层，不是 Qwen3.5 的参数）。 */
FIG.qwenDelta = (st, fig) => {
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0), sc = (a, s) => a.map(x => x * s), add = (a, b) => a.map((x, i) => x + b[i]), sub = (a, b) => a.map((x, i) => x - b[i]);
  const mv = (S, k) => S.map(r => dot(r, k)), outer = (v, k) => v.map(x => k.map(y => x * y)), madd = (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j])), msc = (A, s) => A.map(r => r.map(x => x * s));
  // 手算：k1 = [1, 0]，v1 = [2, 1]；k2 = [0.8, 0.6]（单位向量），v2 = [−1, 3]
  const k1 = [1, 0], v1 = [2, 1], k2 = [.8, .6], v2 = [-1, 3], a = .5;
  const Slin = madd(outer(v1, k1), outer(v2, k2)), rLin = mv(Slin, k1);
  const S1 = outer(v1, k1), old = mv(S1, k2), err = sub(v2, old), Sd = madd(S1, outer(err, k2)), rd2 = mv(Sd, k2), rd1 = mv(Sd, k1);
  const proj = msc(S1, a).map(r => { const rk = dot(r, k2); return r.map((x, j) => x - rk * k2[j]); }), Sg = madd(proj, outer(v2, k2)), rg2 = mv(Sg, k2), rg1 = mv(Sg, k1);
  const f2 = v => `[${v.map(x => fmt(x, 2)).join(', ')}]`;
  const vec = (nm, v, col, att = {}) => h('div', Object.assign({ class: 'citem' }, att), h('div', { class: 'cn', html: nm }), numCube(v, { w: 44, rh: 15, dp: 2, cube: col ? { fill: col } : {} }));
  const mat = (nm, M, att = {}) => h('div', Object.assign({ class: 'citem' }, att), h('div', { class: 'cn', html: nm }),
    cube({ w: 92, hgt: 34, d: 8, rows: M.map(r => ({ t: r.map(x => fmt(x, 2)).join('   '), fill: '#e3efe3' })), dims: { h: 'd_v', w: 'd_k' } }));
  // 主图：一个 token 进来时的计算
  const row = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    cubeItem('当前 token x<sub>t</sub>', { w: 70, hgt: 12, d: 8, fill: '#c9d9ef', dims: { w: 'd' } }),
    link('W<sub>q</sub>、W<sub>k</sub>、W<sub>v</sub>', '短卷积 · q、k 做 L2 归一化', { kind: 'lin' }),
    h('div', { class: 'vstack', style: { gap: '2px' } },
      cubeItem('q<sub>t</sub>', { w: 40, hgt: 10, d: 6, fill: 'var(--q)', dims: {} }), cubeItem('k<sub>t</sub>、v<sub>t</sub>', { w: 40, hgt: 10, d: 6, fill: 'var(--k)', dims: {} }),
      h('div', { 'data-s': '4' }, cubeItem('α<sub>t</sub>、β<sub>t</sub>', { w: 14, hgt: 10, d: 6, fill: '#f1dcc2', dims: {} }, '门控，由 x<sub>t</sub> 算出', { 'data-f': '4' }))),
    h('div', { class: 'gstack' },
      at('1-2', null, h('div', { style: { display: 'flex', justifyContent: 'center' } }, link('写入', 'S ← S + v k<sup>T</sup>', { kind: 'op', attrs: { 'data-f': '1,2' } }))),
      at('3-3', null, h('div', { style: { display: 'flex', justifyContent: 'center' } }, link('写入', 'S ← S + β (v − S k) k<sup>T</sup>', { kind: 'op', attrs: { 'data-f': '3' } }))),
      at('4', null, h('div', { style: { display: 'flex', justifyContent: 'center' } }, link('写入', 'S ← α S (I − β k k<sup>T</sup>) + β v k<sup>T</sup>', { kind: 'op', attrs: { 'data-f': '4' } })))),
    h('div', { class: 'citem', 'data-s': '1', 'data-f': '1,3,4' }, h('div', { class: 'cn' }, '状态 S'), cube({ w: 46, hgt: 46, d: 10, fill: '#9cc39f', dims: { h: 'd_v', w: 'd_k' } }), h('div', { class: 'cnote' }, '大小固定，不随长度增长')),
    at('1', null, link('读出', 'o<sub>t</sub> = S q<sub>t</sub>', { kind: 'op' })),
    cubeItem('o<sub>t</sub>', { w: 40, hgt: 10, d: 6, fill: '#c9d9ef', dims: { w: 'd_v' } }, '', { 'data-s': '1' }));
  // 真实 k、v 的存取实验
  const K = T('llm.cat.k'), V = T('llm.cat.v'), toks = ND('llm.cat').toks, n = toks.length, dk = 128;
  const ks = Array.from({ length: n }, (_, i) => { const k = Array.from(K.a.subarray(i * dk, (i + 1) * dk)), r = Math.hypot(...k); return k.map(x => x / r); });
  const vs = Array.from({ length: n }, (_, i) => Array.from(V.a.subarray(i * dk, (i + 1) * dk)));
  const cos = (x, y) => dot(x, y) / (Math.hypot(...x) * Math.hypot(...y) || 1);
  const zeroM = () => Array.from({ length: dk }, () => new Array(dk).fill(0));
  let SL = zeroM(); ks.forEach((k, i) => { SL = madd(SL, outer(vs[i], k)); });
  let SD = zeroM(); ks.forEach((k, i) => { const e = sub(vs[i], mv(SD, k)); SD = madd(SD, outer(e, k)); });
  const cL = ks.map((k, i) => cos(mv(SL, k), vs[i])), cD = ks.map((k, i) => cos(mv(SD, k), vs[i]));
  const kc = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) kc.push(dot(ks[i], ks[j]));
  const meanK = kc.reduce((x, y) => x + y) / kc.length;
  const readBars = (c, col) => barRows(toks.map((t, i) => ({ t, v: Math.max(0, c[i]), c: col })), { f: v => fmt(v, 2), lw: 44, bw: 160, max: 1 });
  const ins = h('div', { class: 'insets' });
  {
    const ts = [...Array(9).keys()].map(i => i * 32768);
    ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      ipPlot({ w: 300, h: 160, xr: [0, 262144], yr: [0, 30], xt: [0, 131072, 262144], xtf: v => v ? v / 1024 + 'K' : '0', yt: [0, 10, 20, 30], ytf: v => v + ' GB', xl: '上下文长度', yl: '一条序列的缓存',
        series: [{ x: ts, y: ts.map(t => t * 112 / 1048576), c: '#9aa3ab', label: '全注意力 112 KB/token', lx: 4, ldx: -150, ldy: -6 }, { x: ts, y: ts.map(t => t * 12 / 1048576), c: '#2b8a3e', label: 'Qwen3.5 12 KB/token', lx: 7, ldx: -120, ldy: -8 }] }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '600px' } },
        ipEq('softmax 注意力：o<sub>t</sub> = Σ<sub>i≤t</sub> softmax<sub>i</sub>(q<sub>t</sub>·k<sub>i</sub>) v<sub>i</sub>'),
        ipNote('每生成一个 token，都要和之前所有的 k、v 重新算一遍 softmax，所以必须把它们全部留着：KV 缓存随长度线性增长，每步的计算也随长度增长。视觉 token 很多（尤其是视频）时，这是最大的负担。Qwen3.5 每 4 层只留 1 层这样的注意力，所以每 token 的缓存从 112 KB 降到 12 KB；其余 3 层换成下面的 Gated DeltaNet。', '600px')))));
  }
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '18px', flexWrap: 'nowrap' } },
    vec('k<sub>1</sub>', k1, '#cfe0f5'), vec('v<sub>1</sub>', v1, '#e3d4f5'), vec('k<sub>2</sub>', k2, '#cfe0f5'), vec('v<sub>2</sub>', v2, '#e3d4f5'), h('span', { class: 'big-eq' }, '→'), mat('S = v<sub>1</sub>k<sub>1</sub><sup>T</sup> + v<sub>2</sub>k<sub>2</sub><sup>T</sup>', Slin),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '440px' } },
      ipEq('去掉 softmax：o<sub>t</sub> = Σ (q<sub>t</sub>·k<sub>i</sub>) v<sub>i</sub> = (Σ v<sub>i</sub> k<sub>i</sub><sup>T</sup>) q<sub>t</sub> = S<sub>t</sub> q<sub>t</sub>'),
      ipNote('这又是一次结合律：先把所有 v k<sup>T</sup> 加成一个 d<sub>v</sub> × d<sub>k</sub> 的矩阵 S，读的时候乘 q 就行。S 可以逐个 token 累加（S<sub>t</sub> = S<sub>t−1</sub> + v<sub>t</sub>k<sub>t</sub><sup>T</sup>），大小固定：这就是「状态」。把 S 看成一张键值表：写入是把 v 存到 k 这个「地址」，读出是用 q 去查。', '440px')))));
  ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '400px' } },
      ipEq(`用 k<sub>1</sub> 去读：S k<sub>1</sub> = v<sub>1</sub> + (k<sub>2</sub>·k<sub>1</sub>) v<sub>2</sub> = ${f2(rLin)}，不是 v<sub>1</sub> = ${f2(v1)}`),
      ipNote('只加不减：k<sub>2</sub> 和 k<sub>1</sub> 有 0.8 的重叠，写 v<sub>2</sub> 时也污染了 k<sub>1</sub> 的地址。d<sub>k</sub> 维的空间最多只能放 d<sub>k</sub> 个互相正交的键，上下文一长，记忆必然混在一起。', '400px')),
    h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, `真实 k、v：写入 7 个 token 后，用各自的 k 读回，与原 v 的余弦（键之间平均余弦 ${fmt(meanK, 2)}）`), readBars(cL, '#9aa3ab')),
    ipNote('借用第 20 层第 13 号头的真实 k、v（128 维）做实验：这些键彼此很像，简单累加之后，用谁的 k 去读，读出来的都差不多是同一个混合，和原来的 v 对不上。', '240px'))));
  ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '420px' } },
      ipEq(`写 v<sub>2</sub> 前先读：S k<sub>2</sub> = ${f2(old)}，误差 v<sub>2</sub> − S k<sub>2</sub> = ${f2(err)}`),
      ipEq(`S ← S + β (v<sub>2</sub> − S k<sub>2</sub>) k<sub>2</sub><sup>T</sup>（β = 1）：再读 k<sub>2</sub> 得 ${f2(rd2)} = v<sub>2</sub>`),
      ipNote(`delta 规则：不是直接加 v，而是只写入「想存的值」与「这个地址现在读出来的值」之差。写完再读这个键，正好得到 v<sub>2</sub>。代价是旧记忆被部分覆盖：读 k<sub>1</sub> 变成 ${f2(rd1)}。这一步其实是对 ‖S k − v‖² 做了一步梯度下降，β 就是学习率。`, '420px')),
    h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '同样 7 个 token，改用 delta 规则（β = 1）'), readBars(cD, '#2b8a3e')),
    ipNote(`最后写入的「“」读回余弦 ${fmt(cD[n - 1], 2)}；越早写入的越被后来的覆盖。记忆总量没变（仍是 128 × 128），但它会主动修正，而不是一味堆叠。`, '230px'))));
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('S<sub>t</sub> = α<sub>t</sub> S<sub>t−1</sub> (I − β<sub>t</sub> k<sub>t</sub>k<sub>t</sub><sup>T</sup>) + β<sub>t</sub> v<sub>t</sub>k<sub>t</sub><sup>T</sup>　　α<sub>t</sub> ∈ (0, 1)，由当前 token 算出'),
    ipEq(`手算 α = 0.5：读 k<sub>2</sub> 仍得 ${f2(rg2)}；读 k<sub>1</sub> 从 ${f2(rd1)} 变成 ${f2(rg1)}，旧内容按 α 衰减`),
    ipNote('门控（来自 Mamba2）给整个状态乘一个衰减系数 α<sub>t</sub>：话题切换时 α 小，快速清空旧记忆；需要长期保留时 α 接近 1。delta 规则负责精确地改写某个地址，门控负责整体遗忘，两者互补，这就是 Gated DeltaNet。训练时用分块并行的算法（chunkwise），和注意力一样能整段并行；推理时逐 token 递推，每步计算和显存都是常数。输出前还有一个门控和 RMSNorm。'))));
  ins.append(at('5-5', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, 'Qwen3.5-2B 的 24 层（Δ = Gated DeltaNet，F = 全注意力）'),
      h('div', { style: { display: 'flex', gap: '2px' } }, ...Array.from({ length: 24 }, (_, i) => h('span', { style: { width: '18px', height: '26px', borderRadius: '3px', background: i % 4 === 3 ? '#5f8f62' : '#dbe8dc', border: '1px solid #5f8f62', fontSize: '10px', color: i % 4 === 3 ? '#fff' : '#2f5d33', textAlign: 'center', lineHeight: '26px' } }, i % 4 === 3 ? 'F' : 'Δ')))),
    ipNote('为什么不全换成 DeltaNet？固定大小的状态总有装不下的时候，「原文照抄某个很早的数字」这类精确检索仍要靠全注意力。所以每 4 层留 1 层全注意力兜底，其余 3 层用常数大小的状态，长上下文时显存和速度都接近线性注意力。Qwen3-Next 最先采用这种 3:1 混合，Qwen3.5 沿用。', '520px'))));
  st.append(row, ins);
};
