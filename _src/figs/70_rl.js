/* ===== 第三部分：强化学习后训练 =====
   贯穿例子：第 5 章狗的照片，「图里动物的叫声是什么？用一个字回答。」
   起点是 Qwen3-VL-2B 的真实输出：汪 57.9%，呜 30.8%……
   为了能在浏览器里逐步手算，把前 10 个候选的真实 logits 加一个「其他」桶，当作可训练的参数。 */
const RL = (() => {
  const sm = z => { const m = Math.max(...z), e = z.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };
  const ent = p => -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0);
  function dist(ph) {
    const top = ND('vlm.' + ph).top.filter(x => !x.extra);
    const lse = top[0].lg - Math.log(top[0].p);
    const po = 1 - top.reduce((a, x) => a + Math.exp(x.lg - lse), 0);
    const z = [...top.map(x => x.lg), lse + Math.log(po)], t = [...top.map(x => x.t), '其他'];
    return { t, z, p: sm(z) };
  }
  const pick = (p, u) => { let k = 0; while (k < p.length - 1 && (u -= p[k]) >= 0) k++; return k; };
  const strat = (p, G) => Array.from({ length: G }, (_, i) => pick(p, (i + .5) / G));   // 分层抽样，结果可复现
  function rng(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  return { sm, ent, dist, pick, strat, rng };
})();

/* 图 11.1　一轮策略梯度：采样 → 打分 → 优势 → 梯度 → 更新 */
FIG.pgLoop = (st, fig) => {
  const D = RL.dist('dog'), G = 8, S = RL.strat(D.p, G), ans = S.map(k => D.t[k]), V = D.t.length;
  const R = ans.map(a => +(a === '汪')), mu = R.reduce((a, b) => a + b) / G, A = R.map(r => r - mu);
  const one = (k, j) => +(j === k) - D.p[j];
  const g = D.z.map((_, j) => S.reduce((s, k, i) => s + A[i] * one(k, j), 0) / G);
  const eta = 1, z1 = D.z.map((x, j) => x + eta * g[j]), p1 = RL.sm(z1);
  const RH = 15, R8 = 17;

  const input = h('div', { class: 'citem' }, h('div', { class: 'cn' }, '图 + 问题'), img('dog512', { style: { width: '62px', height: '62px', borderRadius: '3px' } }),
    h('div', { class: 'cnote', style: { whiteSpace: 'normal', width: '96px', textAlign: 'center' } }, '「叫声是什么？用一个字回答」'));
  const c8 = (nm, el, s, f) => h('div', { class: 'citem', 'data-s': s, 'data-f': f }, h('div', { class: 'cn', html: nm }), el);
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    input, link('策略 π<sub>θ</sub>', 'Qwen3-VL-2B', { kind: 'llm', stack: true }),
    c8('概率 p', probCube(D.t, D.p), '0', '0'),
    at('1', null, link('采样 ×8', '温度 1', { kind: 'op' })),
    c8('回答 a', tokCube(ans, { rh: R8, lrows: ans.map((_, i) => i + 1) }), '1', '1'),
    at('2', null, link('判题器', '= 汪 ? 1 : 0', { kind: 'code' })),
    c8('奖励 r', numCube(R, { rh: R8, w: 36, dp: 0, scale: 1.6 }), '2', '2'),
    at('3', null, link('减组均值', 'μ = ' + fmt(mu, 3), { kind: 'op' })),
    c8('优势 A', numCube(A, { rh: R8, w: 50, scale: 1 }), '3', '3'));
  const rowB = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '6px' } },
    h('span', { class: 'lab', style: { width: '96px', font: '600 13px var(--sans)', color: 'var(--sub)' } }, '用 A 更新策略'),
    at('4', null, link('Σ A·∇log π / 8', '对 logits 求导', { kind: 'op' })),
    c8('梯度 g', numCube(g, { lrows: D.t, rh: RH, w: 54, scale: .3 }), '4', '4'),
    at('5', null, link('z ← z + η g', 'η = 1', { kind: 'lin' })),
    c8('新概率 p′', probCube(D.t, p1, { nolab: true }), '5', '5'),
    at('6', null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, car(), h('span', { class: 'note', style: { width: '110px' } }, '回到 πθ，下一轮重新采样'))));

  const ins = h('div', { class: 'insets' });
  // 0：分布
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '30px', alignItems: 'flex-start' } },
    pbars(D.t.map((t, i) => ({ t, p: D.p[i] })), 6, { max: 1 }),
    h('div', { class: 'vstack' }, h('span', { class: 'big-eq' }, `J(θ) = Σ π(a)·r(a) = P(汪) = ${pct(D.p[0])}`),
      h('span', { class: 'note', style: { maxWidth: '420px' } }, '奖励只有对错两种，期望奖励就是答对的概率。强化学习要做的，就是在看不到「标准答案的梯度」的情况下，让这个数变大。')))));
  // 1：分层抽样
  {
    const W = 620, bar = h('div', { style: { position: 'relative', width: W + 'px', height: '30px', display: 'flex', border: '1px solid var(--line2)' } });
    const pal = ['#8a2b1f', '#c9a227', '#7b9e6b', '#5b84b1', '#9b6fb0', '#c97b5a', '#6aa3a0', '#a0a0a0', '#b0b0b0', '#c0c0c0', '#d0d0d0'];
    D.p.forEach((x, i) => bar.append(h('div', { title: `${D.t[i]} ${pct(x)}`, style: { width: x * W + 'px', background: pal[i], color: '#fff', font: '600 12px var(--sans)', display: 'grid', placeItems: 'center', overflow: 'hidden' } }, x > .03 ? D.t[i] : '')));
    for (let i = 0; i < G; i++) bar.append(h('div', { style: { position: 'absolute', left: (i + .5) / G * W - 1 + 'px', top: '-6px', width: '2px', height: '42px', background: 'var(--track)' } }));
    const lab = h('div', { style: { position: 'relative', width: W + 'px', height: '18px' } }, ...Array.from({ length: G }, (_, i) => h('span', { class: 'num', style: { position: 'absolute', left: (i + .5) / G * W - 16 + 'px', fontSize: '11px', color: 'var(--track)' } }, 'u=' + fmt((i + .5) / G, 3).replace(/0+$/, ''))));
    ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '把 [0, 1) 按概率切成区间，8 根竖线各落在一个候选上'), bar, lab,
      h('span', { class: 'note' }, `→ ${ans.join('、')}。采样时同时记下每条的 log π_old(a)，例如 log 0.579 = ${fmt(Math.log(D.p[0]), 3)}。`))));
  }
  // 2：判题
  ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px' } },
    h('pre', { class: 'big-eq', style: { margin: 0 } }, 'def reward(answer):\n    return 1 if answer.strip() == "汪" else 0'),
    h('span', { class: 'note', style: { maxWidth: '460px' } }, '判题器只是一段程序，不可导，也不需要可导：梯度只经过模型给出的 log 概率。r = [' + R.join(', ') + ']。'))));
  // 3：优势
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('span', { class: 'big-eq' }, `μ = (${R.join(' + ')}) / 8 = ${fmt(mu, 3)}　　A = r − μ　→　答对 ${fmt(1 - mu, 3)}，答错 ${fmt(-mu, 3)}`),
    h('span', { class: 'note', style: { maxWidth: '820px' } }, `ΣA = 0。如果不减基线，答错的 r = 0 不产生任何梯度，只靠答对的被推高；减掉以后，答错的会被主动压低。基线不改变梯度的期望，只降低方差。`))));
  // 4：一条的梯度，再 ×8
  {
    const e0 = D.p.map((_, j) => +(j === S[0])), d0 = D.p.map((_, j) => one(S[0], j)), c0 = d0.map(x => x * A[0]);
    const ob = (s) => h('span', { class: 'big-eq', style: { padding: '2px 8px', fontSize: '15px' } }, s);
    ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
      h('span', { class: 'lbl' }, `先把第 1 条（「${ans[0]}」，A = ${fmt(A[0], 3)}）算完整：∂ log π(a) / ∂z = e_a − p`),
      h('div', { class: 'calc', style: { flexWrap: 'nowrap', gap: '8px' } },
        cubeItem('e<sub>汪</sub>', { w: 30, hgt: V * 13, d: 8, lrows: D.t, rows: e0.map(x => ({ t: x ? '1' : '0', fill: x ? '#f2c7b8' : '#fff' })) }), ob('−'),
        cubeItem('p', { w: 52, hgt: V * 13, d: 8, rows: D.p.map(x => ({ t: fmt(x, 3), fill: css(seqc(Math.sqrt(x) * .85)), dark: x > .2 })) }), ob('='),
        cubeItem('e − p', { w: 52, hgt: V * 13, d: 8, rows: d0.map(x => ({ t: fmt(x, 3), fill: css(div(x, .6)) })) }), ob('× ' + fmt(A[0], 3)),
        cubeItem('这一条的贡献', { w: 52, hgt: V * 13, d: 8, rows: c0.map(x => ({ t: fmt(x, 3), fill: css(div(x, .3)) })) }),
        ob('8 条求平均 →'),
        cubeItem('g', { w: 52, hgt: V * 13, d: 8, rows: g.map(x => ({ t: fmt(x, 3), fill: css(div(x, .3)) })) }),
        h('span', { class: 'note', style: { maxWidth: '230px', marginLeft: '6px' } }, 'ΣA = 0，所有 −p 项抵消：g 只在抽中过的候选上不为 0。')))));
  }
  // 5：更新前后
  {
    const gt = h('div', { class: 'gridt', style: { gridTemplateColumns: 'auto repeat(5, auto)' } },
      ...['候选', 'z', 'g', 'z′ = z + g', 'p', 'p′'].map(x => h('span', { class: 'h' }, x)));
    [0, 1, 2, 4, 3].forEach(j => gt.append(h('b', null, D.t[j]), h('span', { class: 'num' }, fmt(D.z[j], 3)), h('span', { class: 'num', style: { color: g[j] > 1e-9 ? '#b2182b' : g[j] < -1e-9 ? '#2166ac' : 'var(--dim)' } }, (g[j] >= 0 ? '+' : '') + fmt(g[j], 3)),
      h('span', { class: 'num' }, fmt(z1[j], 3)), h('span', { class: 'num' }, pct(D.p[j])), h('b', { class: 'num' }, pct(p1[j]))));
    ins.append(at('5-5', null, h('div', { class: 'calc', style: { gap: '30px', alignItems: 'flex-start' } }, gt,
      h('span', { class: 'note', style: { maxWidth: '420px' } }, '「吠」「嗯」没被抽中，z 不变，但分母变大，概率略降。真实训练中 g 会继续反向传播到网络的全部参数；这里只把 11 个 logits 当成参数，相当于只训练输出头上的一个偏置。'))));
  }
  // 6：多轮（真随机，固定种子）
  {
    const r = RL.rng(7), N = 31, ys = [], hs = [], dead = [];
    let z = D.z.slice();
    for (let it = 0; it < N; it++) {
      const p = RL.sm(z); ys.push(p[0]); hs.push(RL.ent(p));
      const s = Array.from({ length: G }, () => RL.pick(p, r())), rr = s.map(k => +(k === 0)), m = rr.reduce((a, b) => a + b) / G;
      if (m === 1 || m === 0) dead.push(it);
      z = z.map((x, j) => x + eta * s.reduce((acc, k, i) => acc + (rr[i] - m) * (+(j === k) - p[j]), 0) / G);
    }
    ins.append(at('6-6', null, h('div', { class: 'calc', style: { gap: '24px', alignItems: 'center' } },
      lineChart({ n: N, w: 560, h: 200, xlabel: '轮数（每轮 8 条回答）', series: [
        { y: ys, lo: 0, hi: 1, color: '#8a2b1f', ticks: [0, .5, 1], tf: v => pct(v, 0), label: 'P(汪)', dots: dead, lx: 12, ldy: 24 },
        { y: hs, lo: 0, hi: 1.2, color: '#7b8590', axis: 'r', ticks: [0, .6, 1.2], tf: v => fmt(v, 1), label: '熵', dash: '5 4', lx: 8, ldy: -2 }] }),
      h('span', { class: 'note', style: { maxWidth: '330px' } }, `第 ${N - 1} 轮后 P(汪) = ${pct(ys[N - 1])}，熵从 ${fmt(hs[0], 2)} 降到 ${fmt(hs[N - 1], 2)}。圆点是 8 条全答「汪」的轮次：A 全为 0，这一轮没有梯度。`))));
  }
  st.append(h('div', { class: 'vstack', style: { gap: '6px' } }, rowA, rowB), ins);
};

/* 图 12.1　RLHF 的四个模型：一条回答怎样变成逐 token 的优势 */
FIG.rlhf = (st, fig) => {
  const steps = ND('gen.steps').slice(0, 4), toks = steps.map(s => s.pick);
  const pref = steps.map(s => s.top.find(x => x.t === s.pick).p);        // 真实：训练前模型给这几个字的概率
  const pold = [.90, .60, .55, .88];                                     // 示意：训练若干步后的策略
  const lref = pref.map(Math.log), lold = pold.map(Math.log), kl = lold.map((x, i) => x - lref[i]);
  const beta = .05, score = .8, Vv = [.55, .62, .70, .78], gam = 1, lam = .95, T = 4;
  const rw = kl.map((k, i) => -beta * k + (i === T - 1 ? score : 0));
  const dl = rw.map((r, i) => r + gam * (i + 1 < T ? Vv[i + 1] : 0) - Vv[i]);
  const Ad = Array(T); for (let i = T - 1; i >= 0; i--) Ad[i] = dl[i] + (i + 1 < T ? gam * lam * Ad[i + 1] : 0);
  const Rt = Ad.map((a, i) => a + Vv[i]);
  const RH = 18, lr = toks;
  const tag = (t, c) => `<span class="u-tag ${c}">${t}</span>`;
  const col = (nm, el, s, f) => h('div', { class: 'citem', 'data-s': s, 'data-f': f }, h('div', { class: 'cn', html: nm }), el);

  const head = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '提示词'), h('span', { class: 'tok' }, '一只小猫的叫声是“')),
    link('策略 π<sub>θ</sub>' + tag('训练', 'train'), '生成回答', { kind: 'llm', stack: true }),
    col('回答（4 个 token）', tokCube(toks, { rh: RH, w: 40 }), '0', '0'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '330px' } }, '把「提示词 + 回答」整段再送进下面四个模型，各做一次前向。'));
  const ev = (s, nm, sub, kind, outName, el, extra) => [
    at(s, null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'flex-end' } }, net(nm, sub, { kind, stack: kind !== 'code' }), car())),
    col(outName, el, s, s), extra || h('span')];
  const evRM = ev('2', '奖励模型' + tag('冻结', 'frz'), '读整段 → 1 个分数', 'rm', '分数', numCube([score], { rh: RH, w: 40, scale: 1.2, dp: 2 }),
    at('2', null, h('span', { class: 'note' }, '只加在最后一个 token 的奖励上')));
  const grid = h('div', { style: { display: 'grid', gridTemplateColumns: 'auto auto 1fr', alignItems: 'center', gap: '6px 4px', marginTop: '8px' } },
    ...ev('0', 'π<sub>old</sub>' + tag('同一个策略', 'train'), '采样时的快照', 'llm', 'log π<sub>old</sub>', numCube(lold, { lrows: lr, rh: RH, w: 56, scale: 1.2 })),
    ...ev('1', '参考模型 π<sub>ref</sub>' + tag('冻结', 'frz'), 'RL 开始前的模型', 'ref', 'log π<sub>ref</sub>', numCube(lref, { lrows: lr, rh: RH, w: 56, scale: 1.2 }),
      at('1', null, h('span', { class: 'note' }, `KL 惩罚：r_t = −β(log π_old − log π_ref)，β = ${beta}`))),
    ...evRM,
    ...ev('3', '价值模型 V' + tag('训练', 'train'), '每个前缀 → 预期得分', 'val', 'V<sub>t</sub>', numCube(Vv, { lrows: lr, rh: RH, w: 50, scale: 1.2, dp: 2 }),
      at('3', null, h('span', { class: 'note' }, '通常从奖励模型初始化，结构 = 语言模型 + 标量头'))));
  const klp = kl.map(k => -beta * k);
  const rmCol = col('奖励模型分数', cube({ w: 48, hgt: T * RH, d: 10, rows: toks.map((_, i) => i === T - 1 ? { t: fmt(score, 2), fill: '#d9a066', dark: true, b: true } : { t: '0', fill: '#f1f1ee' }) }), '2', '2');
  fig.wire(evRM[1], rmCol, { s: '2-3', from: 'b', to: 't', label: '只进最后一格', color: '#c26a12' });
  const tail = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '26px' } },
    col('KL 惩罚 −β·KL<sub>t</sub>', numCube(klp, { lrows: lr, rh: RH, w: 62, scale: .05, dp: 4 }), '2', '2'), h('span', { class: 'big-eq', 'data-s': '2', style: { margin: '0 4px' } }, '+'),
    rmCol, h('span', { class: 'big-eq', 'data-s': '2', style: { margin: '0 4px' } }, '='),
    col('逐 token 奖励 r<sub>t</sub>', numCube(rw, { rh: RH, w: 62, scale: 1, dp: 4, cube: { mark: [.75, 1] } }), '2', '2,4'),
    at('4', null, link('GAE', 'γ = 1，λ = 0.95', { kind: 'op' })),
    col('优势 A<sub>t</sub>', numCube(Ad, { rh: RH, w: 50, scale: .3 }), '4', '4'),
    col('回报 R<sub>t</sub> = A<sub>t</sub> + V<sub>t</sub>', numCube(Rt, { rh: RH, w: 50, scale: 1.2 }), '4', null),
    at('5', null, h('div', { class: 'vstack', style: { marginLeft: '14px', gap: '6px' } },
      h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, car(), net('PPO 裁剪损失', '更新 π<sub>θ</sub>', { kind: 'llm', attrs: { 'data-f': '5' } })),
      h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, car(), net('(V − R)² 损失', '更新 V', { kind: 'val', attrs: { 'data-f': '5' } })))));

  const ins = h('div', { class: 'insets' });
  const eq = s => h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, s);
  ins.append(at('0-0', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, `「${toks.join('')}」是第 4 章真实生成的前 4 个 token，训练前的模型给它们的概率是 ${pref.map(x => pct(x)).join('、')}。下面假设训练了若干步，策略变成 ${pold.map(x => pct(x, 0)).join('、')}（示意）。`)));
  ins.append(at('1-1', null, h('div', { class: 'vstack' }, eq(`log π_old − log π_ref = [${kl.map(x => fmt(x, 3)).join(', ')}]　×(−${beta})　→　[${kl.map(x => fmt(-beta * x, 4)).join(', ')}]`),
    h('span', { class: 'note' }, '策略比参考模型更偏爱第 2、3 个「喵」，被扣分最多。这一项防止策略为了奖励跑得离原模型太远（奖励模型只在原模型的分布附近可靠）。'))));
  {
    const strip = h('div', { class: 'calc', style: { gap: '10px', flexWrap: 'nowrap', alignItems: 'flex-end' } },
      ...toks.map((t, i) => h('div', { class: 'vstack', style: { alignItems: 'center', gap: '3px', width: '150px' } },
        h('span', { class: 'note', style: { fontSize: '11.5px', textAlign: 'center' } }, i < T - 1 ? `写到第 ${i + 1} 个 token：回答还没完，奖励模型无从打分` : '写完了：奖励模型读完整段'),
        h('span', { class: 'tok', style: { fontSize: '13px', height: '24px', background: i === T - 1 ? '#f6e3c8' : 'var(--text-bg)' } }, `${i + 1}「${t}」`),
        h('span', { class: 'num', style: { fontSize: '12px', fontWeight: i === T - 1 ? 700 : 400, color: i === T - 1 ? '#c26a12' : 'var(--dim)' } }, i === T - 1 ? `+ ${score}` : '+ 0'))));
    ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '8px' } }, strip,
      eq(`r = [${rw.slice(0, 3).map(x => fmt(x, 4)).join(', ')}, ${fmt(-beta * kl[3], 4)} + ${score}] = [${rw.map(x => fmt(x, 4)).join(', ')}]`),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '奖励模型（第 14 章用偏好对训练的打分器）和判题器一样，评判的是整段回答，只能在结束时给一次分，所以逐 token 的奖励里它只出现在最后一格（稀疏奖励）。前面的 token 只有很小的 KL 惩罚。可每一步都给分的是过程奖励模型（PRM），需要逐步标注，较少用。'))));
  }
  ins.append(at('3-3', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, 'V_t 预测「从这个前缀往后，最终能拿多少奖励」。有了它，每个 token 都能和自己的预期比较，而不是只在句末知道好坏。代价是又多一个和策略一样大的模型要训练。')));
  {
    const g4 = h('div', { class: 'gridt', style: { gridTemplateColumns: 'auto auto auto' } }, h('span', { class: 'h' }, 't'), h('span', { class: 'h' }, 'δ_t = r_t + γV_{t+1} − V_t'), h('span', { class: 'h' }, 'A_t = δ_t + γλA_{t+1}（从后往前）'));
    for (let i = 0; i < T; i++) g4.append(h('b', null, `${i}「${toks[i]}」`),
      h('span', { class: 'num' }, `${fmt(rw[i], 4)} + ${fmt(i + 1 < T ? Vv[i + 1] : 0, 2)} − ${fmt(Vv[i], 2)} = ${fmt(dl[i], 4)}`),
      h('span', { class: 'num' }, i + 1 < T ? `${fmt(dl[i], 4)} + 0.95 × ${fmt(Ad[i + 1], 4)} = ${fmt(Ad[i], 4)}` : `${fmt(dl[i], 4)}（最后一个，后面为 0）`));
    const bars = (vals, col, mx) => h('div', { style: { display: 'grid', gridTemplateColumns: '58px 150px auto', gap: '3px 6px', alignItems: 'center' } },
      ...vals.flatMap((v, i) => [h('span', { class: 'lbl', style: { textAlign: 'right' } }, `${i + 1}「${toks[i]}」`), h('div', { style: { width: Math.max(2, v / mx * 150) + 'px', height: '12px', background: v > 0 ? col : '#bbb', borderRadius: '2px' } }), h('span', { class: 'num', style: { fontSize: '11.5px' } }, fmt(v, 3))]));
    ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '10px' } },
      h('div', { class: 'calc', style: { gap: '28px', alignItems: 'flex-start', flexWrap: 'nowrap' } }, g4,
        h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl', html: '奖励 r<sub>t</sub>：几乎全在最后一格' }), bars(rw, '#c26a12', .8),
          h('span', { class: 'lbl', style: { marginTop: '6px' }, html: '优势 A<sub>t</sub>：分到了每个 token' }), bars(Ad, 'var(--accent)', .8))),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '左表从最后一个 token 往前算：δ_t 是「这一步之后比预期好了多少」，A_t 把后面所有的 δ 按 γλ 累加回来。句末的 0.8 就这样传到了前面，越早的 token 后面接的「比预期好一点」的步骤越多，优势越大。λ = 1 时 A_t 就是实际回报减 V_t（方差大），λ = 0 时只看一步（偏差大），0.95 是常用折中。GRPO 不用价值模型，直接把整条回答的优势复制给每个 token（图 13.1）。'))));
  }
  ins.append(at('5-5', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, '同一批回答会被重复用几个小批次、几轮更新，每次用新的 π_θ 重算 log π，与 π_old 比较（图 12.2）。显存里要同时放下策略、参考、奖励、价值四个模型，这是 PPO 最大的工程负担：GRPO 去掉价值模型，DPO 连奖励模型也去掉。')));
  st.append(head, grid, tail, ins);
};

/* 图 12.2　PPO 的裁剪：比率超出 [1−ε, 1+ε] 后，往有利方向继续走不再得分 */
FIG.ppoClip = (st, fig) => {
  const eps = .2, W = 420, H = 230, L = 46, B = 34, T0 = 14, xr = [.4, 1.8];
  let A = .15, rho = 1.1;
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', W); svg.setAttribute('height', H);
  const sl = h('input', { type: 'range', min: xr[0], max: xr[1], step: .01, value: rho, style: { width: '300px' } });
  const sg = seg(['A > 0（这条比预期好）', 'A < 0（比预期差）'], i => { A = i ? -.15 : .15; draw(); });
  const out = h('div', { class: 'vstack', style: { gap: '6px', minWidth: '360px' } });
  const clip = r => Math.min(1 + eps, Math.max(1 - eps, r));
  const J = r => Math.min(r * A, clip(r) * A);
  function draw() {
    svg.innerHTML = '';
    const yr = [-.3, .3], X = r => L + (r - xr[0]) / (xr[1] - xr[0]) * (W - L - 10), Y = v => T0 + (yr[1] - v) / (yr[1] - yr[0]) * (H - T0 - B);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    add('rect', { x: X(1 - eps), y: T0, width: X(1 + eps) - X(1 - eps), height: H - T0 - B, fill: '#f3efe6' });
    add('line', { x1: L, y1: Y(0), x2: W - 10, y2: Y(0), stroke: '#9aa3ab' });
    add('line', { x1: L, y1: T0, x2: L, y2: H - B, stroke: '#9aa3ab' });
    for (const v of [.4, .8, 1, 1.2, 1.6]) add('text', { x: X(v), y: H - B + 15, 'text-anchor': 'middle', 'font-size': 11, fill: '#7b8590' }, v);
    add('text', { x: (L + W) / 2, y: H - 3, 'text-anchor': 'middle', 'font-size': 12, fill: '#5b6670' }, '比率 ρ = π_θ / π_old');
    for (const v of [-.2, 0, .2]) add('text', { x: L - 5, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#7b8590' }, v);
    const pts = f => Array.from({ length: 141 }, (_, i) => { const r = xr[0] + i / 140 * (xr[1] - xr[0]); return `${X(r)},${Y(f(r))}`; }).join(' ');
    add('polyline', { points: pts(r => r * A), fill: 'none', stroke: '#9aa3ab', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' });
    add('polyline', { points: pts(J), fill: 'none', stroke: '#8a2b1f', 'stroke-width': 2.5 });
    add('text', { x: X(1.75), y: Y(1.75 * A) + (A > 0 ? -6 : 14), 'text-anchor': 'end', 'font-size': 11.5, fill: '#7b8590' }, 'ρA（不裁剪）');
    add('circle', { cx: X(rho), cy: Y(J(rho)), r: 5, fill: 'var(--track)' }).style.fill = 'var(--track)';
    const flat = Math.abs(J(rho) - rho * A) > 1e-9;
    out.innerHTML = '';
    out.append(h('span', { class: 'big-eq' }, `ρA = ${fmt(rho, 2)} × ${fmt(A, 2)} = ${fmt(rho * A, 3)}`),
      h('span', { class: 'big-eq' }, `clip(ρ, 0.8, 1.2)·A = ${fmt(clip(rho), 2)} × ${fmt(A, 2)} = ${fmt(clip(rho) * A, 3)}`),
      h('span', { class: 'big-eq', style: { background: '#fde8ef' } }, `J = min(两者) = ${fmt(J(rho), 3)}　→　对 θ 的梯度${flat ? '为 0' : '照常（斜率 ' + fmt(A, 2) + '）'}`),
      h('span', { class: 'note' }, flat ? (A > 0 ? '这个 token 的概率已经比采样时高出 20% 以上，再推高也不加分：防止一批数据把策略推得太远。' : '已经压低了 20% 以上，不再继续压。')
        : (A < 0 && rho > 1 + eps ? '注意：A < 0 而 ρ 已经变大（坏 token 反而更可能了），min 选中未裁剪的那一项，惩罚不封顶，梯度照常把它压回去。' : '在信任区间内，和普通策略梯度一样。')));
  }
  sl.addEventListener('input', () => { rho = +sl.value; draw(); });
  draw();
  st.append(h('div', { class: 'fhead' }, sg, h('span', { class: 'lbl' }, '拖动 ρ'), sl),
    h('div', { class: 'calc', style: { gap: '28px', alignItems: 'flex-start' } }, svg, out));
  const preset = [[.15, 1.1], [.15, 1.35], [-.15, .65], [-.15, 1.4]];
  return {
    step: k => {
      [A, rho] = preset[k]; sl.value = rho;
      sg.querySelectorAll('button').forEach((b, i) => b.classList.toggle('on', i === (A > 0 ? 0 : 1)));
      draw();
    }
  };
};
