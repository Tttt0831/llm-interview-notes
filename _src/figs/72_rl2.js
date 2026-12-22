/* 图 13.1　GRPO：同一题采样一组，组内互为基线。猫的照片太简单，整组全对，没有梯度 */
FIG.grpo = (st, fig) => {
  const G = 8, RH = 15;
  const mk = (ph, ok) => {
    const D = RL.dist(ph), S = RL.strat(D.p, G), ans = S.map(k => D.t[k]), R = ans.map(a => +(a === ok));
    const mu = R.reduce((a, b) => a + b) / G, sd = Math.sqrt(R.reduce((a, r) => a + (r - mu) ** 2, 0) / G);
    const A = R.map(r => sd > 0 ? (r - mu) / sd : 0), pc = D.p[0];
    return { ph, ok, D, ans, R, mu, sd, A, pc, pAll: pc ** G + (1 - pc) ** G };
  };
  const C = [mk('cat', '喵'), mk('dog', '汪')];
  const col = (nm, el, s, f) => h('div', { class: 'citem', 'data-s': s, 'data-f': f }, h('div', { class: 'cn', html: nm }), el);
  const rowOf = (c) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem' }, img(c.ph + '512', { style: { width: '54px', height: '54px', borderRadius: '3px' } }), h('div', { class: 'cnote' }, `P(${c.ok}) = ${pct(c.pc)}`)),
    link('π<sub>θ</sub>', '采样 G = 8', { kind: 'llm', stack: true }),
    col('一组回答', tokCube(c.ans, { rh: RH, w: 40, lrows: c.ans.map((_, i) => i + 1) }), '0', '0'),
    at('1', null, link('判题', `= ${c.ok} ? 1 : 0`, { kind: 'code' })),
    col('r', numCube(c.R, { rh: RH, w: 32, dp: 0, scale: 1.6 }), '1', null),
    at('1', null, link('(r − μ) / σ', `μ = ${fmt(c.mu, 3)}　σ = ${fmt(c.sd, 3)}`, { kind: 'op' })),
    h('div', { class: 'citem', 'data-s': '1', 'data-f': '1' }, h('div', { class: 'cn' }, '优势 A'), numCube(c.A, { rh: RH, w: 52, scale: 1.4 }), c.sd === 0 ? h('div', { class: 'cnote', style: { color: 'var(--track)', fontWeight: 600 } }, 'σ = 0，整组无梯度') : null),
    at('2', null, link('广播', '到每个 token', { kind: 'op' })),
    col('A：[8, 2]', cube({ w: 84, hgt: G * RH, d: 10, rows: c.A.map(a => ({ t: `${fmt(a, 2)}  ${fmt(a, 2)}`, fill: css(div(a, 1.4)), dark: Math.abs(a) > 1 })), dims: { w: c.ok + ' | 结束符' } }), '2', '2'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, `同一个问题，两张照片，各采样 8 次（分层抽样，可复现）。猫的照片模型几乎不会错，8 次都是「喵」；狗的照片 5 次「汪」、2 次「呜」、1 次「不」。GRPO 不训练价值模型，而是让同一组回答互相作为基线。`)));
  const d = C[1];
  ins.append(at('1-1', null, h('div', { class: 'vstack' },
    h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `狗：μ = 5/8 = ${fmt(d.mu, 3)}，σ = √(0.625 × 0.375) = ${fmt(d.sd, 3)}　→　答对 (1 − 0.625)/0.484 = ${fmt(d.A[0], 3)}，答错 ${fmt(d.A[7], 3)}`),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, '与第 11 章只减均值相比，多除了一个标准差，使每道题的优势尺度相近。猫：μ = 1，σ = 0，分母加了一个很小的 ε，A 全为 0。'))));
  ins.append(at('2-2', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, '每条回答实际有 2 个 token：答案字和结束符 <|im_end|>（结束符也是模型生成的，要算损失）。一条回答的优势复制给它的每一个 token；推理模型一条回答几千个 token，也都拿同一个 A。这是 GRPO 与 PPO 的关键区别：PPO 用价值模型给每个 token 各自的优势。')));
  {
    const rho = .9, k3 = rho - 1 - Math.log(rho);
    ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '5px' } },
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' }, html: 'J = (1/G) Σ<sub>i</sub> (1/|o<sub>i</sub>|) Σ<sub>t</sub> [ min(ρ<sub>it</sub>A<sub>i</sub>, clip(ρ<sub>it</sub>, 1−ε, 1+ε)A<sub>i</sub>) − β·KL<sub>it</sub> ]' }),
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `KL 用 k3 估计：x = π_ref/π_θ = ${rho}　→　x − 1 − ln x = ${fmt(k3, 5)}（恒 ≥ 0）`),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '第一次更新时 ρ = 1，组内 ΣA = 0 且每条长度相同，J 的数值正好是 0，但梯度不是 0：和第 11 章一样，答对的被推高、答错的被压低。KL 不放进奖励，而是直接加在损失上。'))));
  }
  {
    const n = 101, ys = Array.from({ length: n }, (_, i) => { const p = i / 100; return p ** G + (1 - p) ** G; });
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { gap: '24px' } },
      lineChart({ n, w: 470, h: 190, xstep: 20, xf: i => fmt(i / 100, 1), xlabel: '这道题答对的概率 p', rr: 14,
        xmarks: [[Math.round(d.pc * 100), '狗'], [Math.round(C[0].pc * 100), '猫']],
        series: [{ y: ys, lo: 0, hi: 1, color: '#8a2b1f', ticks: [0, .5, 1], tf: v => pct(v, 0) }] }),
      h('div', { class: 'vstack', style: { maxWidth: '400px' } }, h('span', { class: 'lbl' }, '整组 8 条奖励全相同（无效组）的概率 p⁸ + (1−p)⁸'),
        h('span', { class: 'note' }, `猫：${pct(C[0].pAll)}；狗：${pct(d.pAll, 2)}。太容易和太难的题几乎都在产生无效组，算力白花。DAPO 的「动态采样」把这些组丢掉，继续补采直到批次填满（图 13.2）。`)))));
  }
  st.append(h('div', { class: 'vstack', style: { gap: '10px' } }, rowOf(C[0]), rowOf(C[1])), ins);
};

/* 图 13.2　GRPO 之后的改动：同一组两条回答（2 个 token 和 8 个 token），每个 token 在损失里占多大权重 */
FIG.grpoVar = (st, fig) => {
  const RH = 14, o1 = ['汪', '结束'], o2 = ['先', '看', '耳', '朵', '…', '汪', '吧', '结束'];
  const F = (a, b) => `${a}/${b}`;
  const M = [
    { w1: F(1, 4), w2: F(1, 16), s1: '1/2', s2: '1/2', eq: 'Σ<sub>i</sub> (1/G)·(1/|o<sub>i</sub>|)·Σ<sub>t</sub> ℓ<sub>it</sub>', note: '先在每条回答内部平均，再在组内平均。每条回答总权重相同，所以长回答里的每个 token 权重更小。若两条都答错（A < 0），长的那条每个 token 挨罚只有短的 1/4：模型学到「错的时候写长一点」，回答越来越长。另外除以组内标准差，会放大那些几乎全对或全错的题。' },
    { w1: F(1, 16), w2: F(1, 16), s1: '2/16', s2: '8/16', eq: 'Σ<sub>i</sub> Σ<sub>t</sub> ℓ<sub>it</sub> / (G × L<sub>max</sub>)', note: 'Dr. GRPO（2025.03）：把 1/|oᵢ| 换成固定常数 1/L_max（这里 L_max = 8），每个 token 权重相同，长度不再影响单个 token 受到的奖惩。同时去掉除以标准差这一步，消除对题目难度的偏好。' },
    { w1: F(1, 10), w2: F(1, 10), s1: '2/10', s2: '8/10', eq: 'Σ<sub>i</sub> Σ<sub>t</sub> ℓ<sub>it</sub> / Σ<sub>i</sub> |o<sub>i</sub>|', note: 'DAPO（2025.03）：整个批次的有效 token 一起平均（token 级损失）。另三处改动：裁剪上界放宽到 1 + 0.28（clip-higher），给低概率 token 更多上升空间，防止熵塌缩；丢掉全对或全错的组再补采（动态采样）；超长回答按超出量逐渐扣分。去掉 KL 项。' },
    { w1: 'ρ̄ = 1.00', w2: 'ρ̄ = 1.00', s1: '整条', s2: '整条', eq: 's<sub>i</sub> = exp( mean<sub>t</sub> log ρ<sub>it</sub> )，目标 min(s<sub>i</sub>A<sub>i</sub>, clip(s<sub>i</sub>)A<sub>i</sub>)', note: 'GSPO（2025.07，Qwen3 使用）：重要性比率按整条回答算，取几何平均，裁剪也作用在整条回答上。短回答两个 token 的比率是 0.8 和 1.25：逐 token 裁剪时 1.25 > 1.2 被截断，这个 token 不再有梯度；按整条算 s = √(0.8 × 1.25) = 1.00，没有超界。奖励本来就是给整条回答的，比率也应该按整条算；MoE 模型路由变化时，逐 token 比率波动很大，按整条算更稳定。' },
  ];
  const wrap = h('div', { class: 'gstack' });
  M.forEach((m, k) => {
    const gs = k === 3;
    const c1 = cube({ w: 64, hgt: o1.length * RH, d: 10, lrows: o1, rows: o1.map((_, i) => ({ t: gs ? ['ρ 0.80', 'ρ 1.25'][i] : m.w1, fill: gs ? '#f3e1c7' : '#f6d8cf' })) });
    const c2 = cube({ w: 64, hgt: o2.length * RH, d: 10, lrows: o2, rows: o2.map(() => ({ t: gs ? 'ρ 1.00' : m.w2, fill: gs ? '#f3e1c7' : '#f6d8cf' })) });
    const el = at(`${k}-${k}`, null, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '28px', flexWrap: 'nowrap' } },
      h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '14px', alignItems: 'flex-start' } },
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, '回答 1（2 个 token）'), c1, h('div', { class: 'cnote' }, gs ? 's = 1.00，不裁剪' : '合计 ' + m.s1)),
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, '回答 2（8 个 token）'), c2, h('div', { class: 'cnote' }, gs ? 's = 1.00' : '合计 ' + m.s2))),
      h('div', { class: 'vstack', style: { gap: '8px', maxWidth: '600px' } }, h('span', { class: 'big-eq', style: { fontSize: '14px' }, html: m.eq }), h('span', { class: 'note' }, m.note),
        k === 2 ? h('div', { class: 'vstack', style: { gap: '6px' } },
          h('span', { class: 'big-eq', style: { fontSize: '12.5px' }, html: 'clip-higher：ρ 的上界 1 + ε。p<sub>old</sub> = 0.01 的 token，ε = 0.2 时这一轮最多升到 0.012，ε<sub>high</sub> = 0.28 时可到 0.0128；p<sub>old</sub> = 0.9 的 token 两种上界都超过 1，不受影响' }),
          h('span', { class: 'big-eq', style: { fontSize: '12.5px' }, html: '超长惩罚：|y| ≤ L<sub>max</sub> − L<sub>cache</sub> 时 0；超出部分线性扣到 −1：R = ((L<sub>max</sub> − L<sub>cache</sub>) − |y|) / L<sub>cache</sub>；超过 L<sub>max</sub> 为 −1。论文 L<sub>max</sub> = 20,480，L<sub>cache</sub> = 4,096：18,432 个 token 扣 0.5' }),
          h('span', { class: 'note' }, '裁剪对低概率 token 限制得最狠，而新的解法恰恰要从它们里面长出来；只放宽上界（下界仍是 0.2），低概率 token 能涨得更多，熵不容易塌缩。被截断的回答直接判错会误伤推理正确、只是写得长的回答，所以在接近上限的一段里逐渐扣分。')) : null)));
    el.style.gridArea = '1/1'; wrap.append(el);
  });
  st.append(h('div', { class: 'note', style: { marginBottom: '10px' } }, '同一组里两条回答都答对（A 相同），G = 2。立方体每一行是一个 token，正面写它在损失里的权重（GSPO 一栏写的是重要性比率）。ℓ_it 是第 i 条回答第 t 个 token 的裁剪目标 min(ρA, clip(ρ)A)。'), wrap);
};

/* 图 14.1　DPO：不训练奖励模型，直接用偏好对更新策略（真实初始 logits，在浏览器里迭代） */
FIG.dpo = (st, fig) => {
  const D = RL.dist('dog'), lr0 = D.p.map(Math.log), w = 0, l = 1, eta = 2, N = 41, RH = 15;
  const tag = (t, c) => `<span class="u-tag ${c}">${t}</span>`;
  const rlhfRow = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('span', { class: 'lab', style: { width: '64px' } }, 'RLHF'),
    net('偏好对', '(x, y<sub>w</sub>, y<sub>l</sub>)', { kind: 'op' }), car(), net('训练奖励模型', '−log σ(r<sub>w</sub> − r<sub>l</sub>)', { kind: 'rm' }), car(),
    net('PPO', '策略 + 参考 + 奖励 + 价值', { kind: 'llm', stack: true }), car(), net('π<sub>θ</sub>', '', { kind: 'llm' }));
  const dpoRow = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('span', { class: 'lab', style: { width: '64px' } }, 'DPO'),
    net('偏好对', '(x, y<sub>w</sub>, y<sub>l</sub>)', { kind: 'op' }), car(),
    net('直接优化策略', '−log σ(β·Δ)', { kind: 'llm', stack: true, attrs: { 'data-f': '2,3' } }), car(), net('π<sub>θ</sub>', '', { kind: 'llm' }),
    h('span', { class: 'note', style: { marginLeft: '12px' } }, '只需要 πθ 和冻结的 π_ref 两个模型，离线数据即可'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '20px' } },
    img('dog512', { style: { width: '64px', height: '64px', borderRadius: '3px' } }),
    h('span', { class: 'note', style: { maxWidth: '760px' } }, '没有判题器，只有人的比较：同一张狗的照片，标注者认为「汪」（y_w，优选）比「呜」（y_l，劣选）好。经典 RLHF 先用很多这样的偏好对训练一个奖励模型，再用 PPO 去优化它；DPO 证明这两步可以合成一个分类损失。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack' },
    h('span', { class: 'big-eq' }, 'P(y_w ≻ y_l) = σ(r_w − r_l)　　例：r_w = 1.3，r_l = 0.3 → σ(1) = 0.731，损失 −ln 0.731 = 0.313'),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, 'Bradley–Terry 模型：只关心两个分数的差，两个都加 10 结果不变，所以奖励的绝对零点无法确定。奖励模型通常是语言模型加一个标量头，读最后一个 token 的隐藏状态。'))));
  {
    const pc = (nm, p, hi) => cubeItem(nm, { w: 54, hgt: D.t.length * RH, d: 10, lrows: hi ? D.t : null, padL: hi ? undefined : 2,
      rows: p.map((x, i) => ({ t: fmt(Math.log(x), 2), fill: i === w ? '#cfe8d2' : i === l ? '#f6d0d0' : '#f4f4f2' })) });
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '14px', flexWrap: 'nowrap' } },
      pc('log π<sub>θ</sub>', D.p, true), h('span', { class: 'big-eq' }, '−'), pc('log π<sub>ref</sub>', D.p), h('span', { class: 'big-eq' }, '='),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `隐式奖励 r̂(y) = β·log(π_θ(y)/π_ref(y))：汪 0，呜 0`),
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, 'Δ = [log π_θ(汪) − log π_ref(汪)] − [log π_θ(呜) − log π_ref(呜)] = 0'),
        h('span', { class: 'big-eq', style: { fontSize: '13.5px', background: '#fde8ef' } }, 'L = −log σ(β·0) = ln 2 = 0.693'),
        h('span', { class: 'note' }, '训练开始时 π_θ 就是 π_ref 的拷贝，两个对数比都是 0。DPO 把「策略相对参考模型的对数比」当成奖励，所以不需要单独的奖励模型。')))));
  }
  {
    const b = .1, s = 1 / (1 + Math.exp(0));
    ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `∂L/∂z_汪 = −β·σ(−βΔ) = −${b} × ${fmt(s, 1)} = −0.05　　∂L/∂z_呜 = +0.05　　其余 9 个 logits：0`),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, 'log π(汪) − log π(呜) = z_汪 − z_呜，softmax 的分母正好约掉，所以梯度只落在这两个 logit 上。σ(−βΔ) 是「模型还把这对排错了多少」：排得越对，梯度越小，这让 DPO 自带刹车。'))));
  }
  {
    const box = h('div');
    const run = b => {
      let z = D.z.slice(); const pw = [], pl = [], L = [], mg = [];
      for (let it = 0; it < N; it++) {
        const p = RL.sm(z), Dl = (Math.log(p[w]) - lr0[w]) - (Math.log(p[l]) - lr0[l]), sg = 1 / (1 + Math.exp(b * Dl));
        pw.push(p[w]); pl.push(p[l]); L.push(-Math.log(1 - sg)); mg.push(Dl);
        z[w] += eta * b * sg; z[l] -= eta * b * sg;
      }
      return { pw, pl, L, mg };
    };
    const draw = b => {
      const r = run(b);
      box.innerHTML = '';
      box.append(h('div', { class: 'calc', style: { gap: '24px' } },
        lineChart({ n: N, w: 520, h: 200, xstep: 10, xlabel: `更新步数（学习率 ${eta}）`, series: [
          { y: r.pw, lo: 0, hi: 1, color: '#2b8a3e', ticks: [0, .5, 1], tf: v => pct(v, 0), label: 'P(汪)', lx: 40, ldy: 18 },
          { y: r.pl, lo: 0, hi: 1, color: '#c0392b', axis: false, label: 'P(呜)', lx: 12, ldy: 26 },
          { y: r.L, lo: 0, hi: .8, color: '#7b8590', axis: 'r', ticks: [0, .4, .8], tf: v => fmt(v, 1), label: '损失', dash: '5 4', lx: 40, ldy: -2 }] }),
        h('span', { class: 'note', style: { maxWidth: '330px' } }, `β = ${b}：第 ${N - 1} 步 P(汪) = ${pct(r.pw[N - 1])}，损失 ${fmt(r.L[N - 1], 3)}，对数比之差 Δ = ${fmt(r.mg[N - 1], 1)}。β 越大，同样的 Δ 损失降得越快，策略不必离参考模型太远就能把损失压低；β 越小，模型会被推得越远。`)));
    };
    const sg = seg(['β = 0.1', 'β = 0.5'], i => draw([.1, .5][i]));
    draw(.1);
    ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', null, sg), box)));
  }
  st.append(rlhfRow, dpoRow, ins);
};
