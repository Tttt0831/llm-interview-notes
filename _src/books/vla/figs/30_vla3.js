/* 图 6.1　从 RT-2 到 π*0.6：同一条骨架，点选看每一代改了哪里 */
FIG.vlaEvo = (st, fig) => {
  const B = { vis: ['ViT', ''], llm: ['VLM 骨干', ''], head: ['动作接口', ''], act: { h: '1', w: '7' }, data: '' };
  const G = [
    { vis: ['ViT', 'PaLI-X / PaLM-E 自带'], llm: ['VLM · 55B / 12B', '网页数据与机器人数据联合微调'], head: ['文本 token', '每维 256 箱 · 8 个数'], act: { h: '1', w: '8' }, data: 'RT-1 数据 13 万条', ch: ['llm', 'head'] },
    { vis: ['DINOv2 + SigLIP', '两路特征拼接'], llm: ['Llama 2 · 7B', '开源'], head: ['文本 token', '每维 256 箱 · 7 个数'], act: { h: '1', w: '7' }, data: 'Open X-Embodiment 97 万条', ch: ['vis', 'data'] },
    { vis: ['SigLIP', '3 路相机'], llm: ['PaliGemma · 3B', '+ 动作专家 300M'], head: ['流匹配', '50 步连续动作 · 10 次积分'], act: { h: '50', w: '32' }, data: '7 种机器人 · 约 1 万小时', ch: ['llm', 'head', 'data'] },
    { vis: ['SigLIP', '3 路相机'], llm: ['PaliGemma · 3B', '无动作专家'], head: ['FAST token', 'DCT + BPE · 自回归'], act: { h: '50', w: '32' }, data: '同 π0', ch: ['head'] },
    { vis: ['SigLIP', '3 路相机'], llm: ['PaliGemma · 3B', '先输出子任务文字'], head: ['流匹配 + 知识隔离', 'VLM 学 FAST，动作梯度不回传'], act: { h: '50', w: '32' }, data: '+ 网页数据、子任务标注、多场景移动机器人', ch: ['llm', 'head', 'data'] },
    { vis: ['SigLIP', ''], llm: ['π0.6 基座', '+ 优势条件文字'], head: ['流匹配', '条件：「优势为正」'], act: { h: '50', w: '32' }, data: '+ 自主执行的经验 + 人工纠正', ch: ['llm', 'data'] },
  ];
  const wrap = h('div', { class: 'gstack' });
  const panels = [
    () => h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, 'RT-2 的一个动作就是一串数字文本'),
      h('div', { class: 'calc', style: { gap: '6px' } }, ...[['1', '终止'], ['128', 'Δx'], ['91', 'Δy'], ['241', 'Δz'], ['5', 'Δ横滚'], ['101', 'Δ俯仰'], ['127', 'Δ偏航'], ['217', '夹爪']].map(([v, l]) => h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'tok', style: { fontFamily: 'var(--mono)' } }, v), h('span', { class: 'note', style: { fontSize: '11.5px' } }, l)))),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '每个数是某一维的箱号（0–255），直接用模型词表里已有的数字 token 输出。箱号 128 还原为 (128 + 0.5)/256 × 2 − 1 = 0.004（归一化单位）。好处是完全复用 VLM 的训练方式；代价是一次只出一步，55B 模型只能跑到 1–3 Hz。')),
    () => h('span', { class: 'note', style: { maxWidth: '900px' } }, '第一个广泛使用的开源 VLA。动作仍是 7 个离散 token（范围取每维的 1%–99% 分位数，覆盖词表里最少用的 256 个 token）。视觉端把 DINOv2（空间细节）和 SigLIP（语义）的特征拼起来，对定位很有帮助。后续的 OpenVLA-OFT 改为并行解码、动作分块和连续回归，速度提升一个数量级以上。'),
    () => h('span', { class: 'note', style: { maxWidth: '900px' } }, '两处关键改动：动作改成连续的 50 步动作块，用流匹配生成（第 4 章）；动作由单独的一套小权重（动作专家）处理，和 VLM 在每一层共享注意力（第 5 章）。这使控制频率可以达到 50 Hz，能完成叠衣服这类灵巧任务。'),
    () => h('span', { class: 'note', style: { maxWidth: '900px' } }, '并列的离散路线：用 FAST（第 3 章）把动作块压成几十个 token，整个模型只做下一个 token 预测，训练和 VLM 完全一致，论文报告训练快约 5 倍。代价是推理要自回归地解码几十个 token，比 10 次并行积分慢。'),
    () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'tok' }, '收拾桌面'), car(), net('同一个模型', '先生成文字', { kind: 'llm' }), car(), h('span', { class: 'tok', style: { background: '#eef5ee', color: '#2f6b33' } }, '拿起蓝杯'), car(), net('动作专家', '流匹配', { kind: 'llm' }), car(), h('span', { class: 'tok', style: { background: '#f4effc', color: '#7a3fd6' } }, '50 步动作')),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '同一个模型先说出下一个子任务，再按子任务生成动作。训练数据混入网页图文、子任务标注和许多不同场景，目标是在没见过的家里也能干活。知识隔离：VLM 骨干用 FAST token 的下一词损失训练，动作专家用流匹配训练，但动作专家的梯度不传回 VLM，避免破坏它的语言能力。')),
    () => h('span', { class: 'note', style: { maxWidth: '900px' } }, 'RECAP：先训练一个价值函数估计「离完成还有多远」，算出每段经验的优势；训练时把「优势为正 / 为负」写进提示，好坏经验都能用；部署时永远写「优势为正」。这样不需要对流匹配策略求 log 概率，就能从自己的失败和人工纠正里继续提升（第 8 章）。'),
  ];
  G.forEach((g0, k) => {
    const g = Object.assign({}, B, g0), f = key => g.ch.includes(key) ? String(k) : null;
    const sk = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'center' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '观测 + 指令'), scene(84, { label: false })),
      car(), net(g.vis[0], g.vis[1], { kind: 'enc', attrs: { 'data-f': f('vis') } }), car(),
      net(g.llm[0], g.llm[1], { kind: 'llm', stack: true, attrs: { 'data-f': f('llm') } }), car(),
      net(g.head[0], g.head[1], { kind: g.head[0].includes('流匹配') ? 'mlp' : 'emb', attrs: { 'data-f': f('head') } }), car(),
      cubeItem('动作', { w: g.act.h === '1' ? 30 : 34, hgt: g.act.h === '1' ? 12 : 50, d: 8, fill: '#c9b8e8', dims: { h: g.act.h, w: g.act.w } }));
    const data = h('div', { class: 'calc', style: { justifyContent: 'center', gap: '8px', marginTop: '4px' } }, h('span', { class: 'lbl' }, '训练数据'), h('span', { class: 'note', 'data-f': f('data'), style: { padding: '1px 8px', borderRadius: '4px' } }, g.data));
    const el = at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '8px' } }, sk, data, h('div', { class: 'insets', style: { marginTop: '6px' } }, h('div', null, panels[k]()))));
    el.style.gridArea = '1/1'; wrap.append(el);
  });
  st.append(wrap);
};

/* 图 7.1　部署：推理延迟 vs 控制周期，以及新旧动作块怎样接上 */
FIG.rtc = (st, fig) => {
  const dt = 20, H = 50, lat = 120, d = Math.ceil(lat / dt), s0 = 25 - d, NS = 'http://www.w3.org/2000/svg';
  const sm = u => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
  const A = Array.from({ length: H }, (_, i) => 1.0 * sm(i / 40));                     // 旧块：伸向 1.0
  const Braw = Array.from({ length: H }, (_, j) => { const i = s0 + j; return .78 + (1.3 - .78) * sm(j / 32) + .06 * Math.sin(j / 4); });  // 新观测：目标挪到 1.3
  const w = i => i < 25 ? 1 : i < H ? Math.exp(-(i - 25) / 6) : 0;                          // 已执行 = 1，重叠区指数衰减
  const Brtc = Braw.map((b, j) => { const i = s0 + j, wi = w(i); return wi * (i < H ? A[i] : b) + (1 - wi) * b; });
  const W = 640, Hh = 200, L = 40, X = i => L + i / 75 * (W - L - 10), Y = v => 14 + (1.45 - v) / 1.55 * (Hh - 44);
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', Hh);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  const line = (pts, a) => add('polyline', Object.assign({ points: pts.map(([i, v]) => `${X(i)},${Y(v)}`).join(' '), fill: 'none', 'stroke-width': 2 }, a));
  const lay = s => { const gEl = document.createElementNS(NS, 'g'); gEl.setAttribute('data-s', s); svg.append(gEl); return gEl; };
  add('line', { x1: L, y1: Hh - 30, x2: W - 10, y2: Hh - 30, stroke: '#9aa3ab' });
  for (let i = 0; i <= 75; i += 25) add('text', { x: X(i), y: Hh - 14, 'text-anchor': i === 75 ? 'end' : 'middle', 'font-size': 11, fill: '#7b8590' }, `${i * dt} ms`);
  add('rect', { x: X(s0), y: 10, width: X(25) - X(s0), height: Hh - 40, fill: '#fde8ef' }).setAttribute('data-s', '1');
  add('text', { x: (X(s0) + X(25)) / 2, y: 22, 'text-anchor': 'middle', 'font-size': 11, fill: '#b0245a' }, `推理 ${lat} ms`).setAttribute('data-s', '1');
  line(A.map((v, i) => [i, v]), { stroke: '#5b84b1' });
  add('text', { x: X(49) + 4, y: Y(A[49]) + 4, 'font-size': 11.5, fill: '#5b84b1' }, '旧块 A');
  const gN = lay('2-2'), gR = lay('3');
  const put = (gEl, pts, a) => { const e = document.createElementNS(NS, 'polyline'); e.setAttribute('points', pts.map(([i, v]) => `${X(i)},${Y(v)}`).join(' ')); e.setAttribute('fill', 'none'); e.setAttribute('stroke-width', 2); for (const k in a) e.setAttribute(k, a[k]); gEl.append(e); };
  put(gN, Braw.map((b, j) => [s0 + j, b]), { stroke: '#c26a12', 'stroke-dasharray': '5 4' });
  put(gN, [[25, A[25]], [25, Braw[25 - s0]]], { stroke: '#d6336c', 'stroke-width': 3 });
  put(gR, Brtc.map((b, j) => [s0 + j, b]), { stroke: '#2b8a3e' });
  st.append(svg);
  const ins = h('div', { class: 'insets' });
  const eq = s => h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, s);
  ins.append(at('0-0', null, h('div', { class: 'vstack' }, eq(`50 Hz → 每步 ${dt} ms；一块 ${H} 步覆盖 ${H * dt} ms`), h('span', { class: 'note' }, '执行频率（每秒多少个动作）和推理频率（每秒调用几次模型）是两回事。动作块让两者解耦。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack' }, eq(`推理延迟 ${lat} ms → d = ⌈${lat} / ${dt}⌉ = ${d} 步`), h('span', { class: 'note' }, `第 ${s0} 步拍下观测开始推理，新块到达时已是第 25 步：新块的前 ${d} 个动作对应的时刻已经过去了，必须跳过。`))));
  ins.append(at('2-2', null, h('div', { class: 'vstack' }, eq(`直接切换：第 25 步从 A = ${fmt(A[25], 2)} 跳到 B = ${fmt(Braw[25 - s0], 2)}`), h('span', { class: 'note' }, '新块是独立采样的，没理由和旧块在接缝处对齐（甚至可能选了另一种走法）。跳变会让机械臂抖动或急停。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack' }, eq('实时分块（RTC）：已执行的部分冻结为 A，重叠区权重指数衰减，之后完全由 B 决定'),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, 'RTC 把生成新块看成「补全」：积分的每一步都用引导把新块的开头拉向已提交的动作，相当于图像修复。绿线用加权混合近似它的效果。好处是不用等推理结束才能继续动，延迟被完全藏在执行过程里。'))));
  st.append(ins);
};

/* 图 8.1　对流匹配 VLA 做强化学习：三种绕开「算不出 log 概率」的办法 */
FIG.vlaRL = (st, fig) => {
  const xk = .5, v = -3, dtt = -.1, sig = .5, sd = sig * Math.sqrt(Math.abs(dtt)), mu = xk + dtt * v, xs = .85;
  const lp = -.5 * ((xs - mu) / sd) ** 2 - Math.log(sd * Math.sqrt(2 * Math.PI));
  const P = [
    { t: '问题', body: () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' }, html: 'PPO / GRPO 需要 log π(a | o)；流匹配是一个确定性的 ODE：x<sub>0</sub> = ε + Σ Δt·v' }),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '同一个 ε 总是得到同一个动作，动作的概率密度要通过变量替换算，需要速度场的散度沿路径积分，代价很高。离散 token 的 VLA（OpenVLA、π0-FAST）没有这个问题，可以直接用主线第 13 章的 GRPO。')) },
    { t: '改成 SDE', body: () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `每步加噪声：x' = x + Δt·v + σ·√|Δt|·ξ　→　x' ~ N(μ, (σ√|Δt|)²)`),
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `x = ${xk}，v = ${v}，Δt = ${dtt}：μ = ${fmt(mu, 2)}，标准差 = ${fmt(sd, 3)}；采到 x' = ${xs}　→　log p = ${fmt(lp, 3)}`),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '每一步都是已知均值和方差的高斯，整条去噪链的 log 概率 = 10 步之和，于是能直接算 PPO 的比率。漂移项要加一个与得分有关的修正，保证每个 t 的分布和原 ODE 一样（Flow-GRPO、πRL 的做法）。')) },
    { t: '优势条件', body: () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('div', { class: 'calc', style: { gap: '0', flexWrap: 'nowrap' } }, net('经验', '自主执行 + 人工纠正', { kind: 'op' }), car(), net('价值函数', '估计离完成还有几步', { kind: 'val' }), car(), net('优势', 'A > 0 ?', { kind: 'op' }), car(), net('写进提示', '「优势：正 / 负」', { kind: 'emb' }), car(), net('照常训练流匹配', '', { kind: 'llm' })),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, 'π*0.6 的 RECAP：不改训练损失，只给每段数据打上「好 / 不好」的文字条件，部署时只用「好」。这和图像生成里的无分类器引导是同一个思路：条件模型学会了两种分布，推理时选想要的那一种。')) },
    { t: '在噪声里学', body: () => h('div', { class: 'vstack', style: { gap: '6px' } },
      h('div', { class: 'calc', style: { gap: '0', flexWrap: 'nowrap' } }, net('观测 o', '', { kind: 'op' }), car(), net('小策略 π<sub>w</sub>(ε | o)', '可训练 · 输出初始噪声', { kind: 'mlp' }), car(), net('冻结的 VLA', 'ε → 积分 → 动作', { kind: 'llm', stack: true }), car(), net('环境', '奖励', { kind: 'op' })),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, 'DSRL：VLA 完全冻结，把「初始噪声 ε」当作新的动作空间，用普通 RL（如 SAC）训练一个只输出 ε 的小网络。不碰大模型的梯度，样本效率高；上限受限于原策略能生成的动作。')) },
  ];
  const wrap = h('div', { class: 'gstack' });
  P.forEach((p, k) => { const e = at(`${k}-${k}`, null, p.body()); e.style.gridArea = '1/1'; wrap.append(e); });
  st.append(wrap);
};
