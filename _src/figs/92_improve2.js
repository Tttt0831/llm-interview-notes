/* ===== 第五部分：关键改进算法（二）=====
   长上下文用 Qwen3-VL-2B 的真实 RoPE 频率表（inv_freq，64 个旋转平面）；
   投机解码的目标分布是本模型续写「一只小猫的叫声是“」时真实的逐步输出，草稿模型的分布为示意；
   量化用「猫」这个 token 在第 20 层的真实 k 向量。 */

/* 图 25.1　RoPE 外推：每个旋转平面的波长，以及 PI、NTK、YaRN 各怎样缩放 */
FIG.ropeScale = (st, fig) => {
  const inv = ND('llm.meta').inv_freq, P = inv.length, d = P * 2, Ltr = 32768, s = 4, al = 1, be = 32;
  const lam = inv.map(t => 2 * Math.PI / t), idx = [...Array(P).keys()];
  const nLong = lam.filter(l => l > Ltr).length, first = lam.findIndex(l => l > Ltr);
  const fPI = idx.map(() => 1 / s), fNTK = idx.map(i => Math.pow(s, -2 * i / (d - 2)));
  const ramp = i => { const r = Ltr / lam[i]; return r < al ? 0 : r > be ? 1 : (r - al) / (be - al); };
  const fYa = idx.map(i => { const g = ramp(i); return (1 - g) / s + g; });
  const temp = .1 * Math.log(s) + 1;
  const lg = idx.map(i => Math.log10(lam[i]));
  const lamPlot = () => ipPlot({ w: 330, h: 170, xr: [0, P - 1], yr: [0, 8], xt: [0, 16, 32, 48, 63], yt: [0, 2, 4, 6, 8], ytf: v => '10^' + v, xl: '旋转平面 i', yl: '波长（token）',
    hl: [[Math.log10(Ltr), '训练长度 32K'], [Math.log10(Ltr * s), '目标 128K', '#c26a12']], series: [{ x: idx, y: lg, c: '#1c6fd6' }] });
  const facPlot = (hi) => ipPlot({ w: 330, h: 170, xr: [0, P - 1], yr: [0, 1.05], xt: [0, 16, 32, 48, 63], yt: [0, .25, .5, 1], xl: '旋转平面 i', yl: '频率缩放系数',
    series: [{ x: idx, y: fPI, c: hi === 0 ? '#8a2b1f' : '#ddd', w: hi === 0 ? 2.4 : 1.5, label: 'PI', lx: 6, ldy: -6 }, { x: idx, y: fNTK, c: hi === 1 ? '#8a2b1f' : '#ddd', w: hi === 1 ? 2.4 : 1.5, label: hi === 1 ? 'NTK' : '', lx: 30, ldy: -6 }, { x: idx, y: fYa, c: hi === 2 ? '#8a2b1f' : '#ddd', w: hi === 2 ? 2.4 : 1.5, label: hi === 2 ? 'YaRN' : '', lx: 20, ldy: -6 }] });
  const row = (a, b, note) => h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, a, b, note);
  const W6 = '640px';
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  ins.append(at('0-0', null, row(lamPlot(), h('div', { class: 'vstack', style: { gap: '6px', maxWidth: W6 } },
    ipEq(`θ<sub>i</sub> = base<sup>−2i/128</sup>，base ≈ 5 × 10<sup>6</sup>　　波长 λ<sub>i</sub> = 2π / θ<sub>i</sub>：${fmt(lam[0], 2)} 到 ${(lam[P - 1]).toExponential(1).replace('e+', ' × 10^')} 个 token`),
    ipNote(`这是本模型真实的 64 个旋转频率（第 2 章）。前面的平面转得快，管相邻几个 token 的细节；后面的转得极慢，管远距离。假设训练长度是 32K：从第 ${first} 个平面起，共 ${nLong} 个平面的波长超过 32K，训练中连一整圈都没转完。`, W6)))));
  {
    const seen = idx.map(i => Math.min(1, Ltr * inv[i] / (2 * Math.PI))), at128 = idx.map(i => Math.min(1, Ltr * s * inv[i] / (2 * Math.PI)));
    ins.append(at('1-1', null, row(ipPlot({ w: 330, h: 170, xr: [0, P - 1], yr: [0, 1.05], xt: [0, 16, 32, 48, 63], yt: [0, .5, 1], ytf: v => v === 1 ? '≥1 圈' : v + ' 圈', xl: '旋转平面 i', yl: '最大转角（蓝 = 训练见过，橙 = 推到 128K）',
      series: [{ x: idx, y: at128, c: '#c26a12' }, { x: idx, y: seen, c: '#1c6fd6' }] }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: W6 } },
        ipEq('位置 m 的第 i 个平面转过 m·θ<sub>i</sub>；训练时 m < 32K'),
        ipNote('直接拿到 128K 上用：后面那些慢平面会转到训练中从没出现过的角度（橙线高于蓝线的部分），注意力分数随之失常，困惑度爆炸。前面的快平面早就转过很多圈了，任何角度都见过，没有问题。所以问题只出在低频平面。', W6)))));
  }
  ins.append(at('2-2', null, row(facPlot(0), h('div', { class: 'vstack', style: { gap: '6px', maxWidth: W6 } },
    ipEq('位置插值 PI：m → m / s，s = 4　⇔　所有 θ<sub>i</sub> 乘 1/4'),
    ipNote(`128K 被压回 32K 的角度范围，慢平面不再越界。代价是快平面也被压了：相邻两个 token 在第 0 个平面上的角度差从 1 弧度变成 0.25，模型分辨近处位置的能力下降，需要较多的长文本微调才能恢复。`, W6)))));
  ins.append(at('3-3', null, row(facPlot(1), h('div', { class: 'vstack', style: { gap: '6px', maxWidth: W6 } },
    ipEq(`NTK-aware：base′ = base · s<sup>d/(d−2)</sup>　⇔　第 i 个平面乘 s<sup>−2i/(d−2)</sup>：第 0 个 ×1，第 63 个 ×${fmt(fNTK[P - 1], 3)}`),
    ipNote('只改 base：快平面几乎不变（保留近处分辨率），慢平面被压到约 1/4。不微调也能外推一段，所以最早在社区里流行。但中间的平面被「半压缩」，有的仍会转出训练范围。', W6)))));
  ins.append(at('4-4', null, row(facPlot(2), h('div', { class: 'vstack', style: { gap: '6px', maxWidth: W6 } },
    ipEq(`YaRN：按 r<sub>i</sub> = 32K / λ<sub>i</sub> 分三段：r > ${be} 不变，r < ${al} 压 1/4，中间线性过渡`),
    ipEq(`再把注意力 logits 乘 (0.1 ln s + 1)² = ${fmt(temp * temp, 3)}（等价于 q、k 各乘 ${fmt(temp, 3)}）`),
    ipNote('在训练长度内转过很多圈的平面完全不动，没转满一圈的平面按 PI 压缩，中间平滑过渡。上下文变长后注意力分布会变平，乘一个温度系数把它重新拉尖。Qwen3 原生 32K，开启 YaRN（factor = 4）到 128K；DeepSeek-V3 用 YaRN 两段扩到 128K。', W6)))));
  st.append(ins);
};

/* 图 26.1　投机解码：草稿猜 4 个，目标模型一次前向验证（目标分布为真实输出） */
FIG.specDec = (st, fig) => {
  const G = ND('gen.steps');
  const dist = j => { const t = G[j].top.map(x => x.t), p = G[j].top.map(x => x.p); return { t: [...t, '其他'], p: [...p, Math.max(0, 1 - p.reduce((a, b) => a + b, 0))] }; };
  // 草稿模型（示意）：在每个位置给出的分布与它猜的 token
  const Q = [[.92, .03, .01, .01, .01, .02], [.55, .30, .08, .02, .01, .04], [.30, .62, .05, .01, .01, .01], [.05, .20, .60, .05, .05, .05]];
  const guess = [0, 0, 1, 2], U = [.31, .52, .83], u2 = .40;
  const Pd = [0, 1, 2, 3].map(j => dist(Math.min(j, 5)));
  const acc = [0, 1, 2].map(j => Math.min(1, Pd[j].p[guess[j]] / Q[j][guess[j]]));
  const res = Pd[2].p.map((p, i) => Math.max(0, p - Q[2][i])), rs = res.reduce((a, b) => a + b, 0), resN = res.map(v => v / rs);
  let cum = 0, pickR = 0; for (let i = 0; i < resN.length; i++) { cum += resN[i]; if (u2 < cum) { pickR = i; break; } }
  const cols = [0, 1, 2, 3].map(j => {
    const t = Pd[j].t, g = guess[j];
    return h('div', { class: 'vstack', style: { gap: '3px', alignItems: 'center' } },
      h('span', { class: 'lbl' }, `位置 ${j + 1}`),
      h('span', { class: 'tok', 'data-s': '1', style: { fontSize: '13px', height: '24px', background: '#eef0f8' } }, `草稿：${t[g]}`),
      h('div', { class: 'calc', style: { gap: '4px', flexWrap: 'nowrap', alignItems: 'flex-end' } },
        h('div', { class: 'vstack', 'data-s': '1', style: { alignItems: 'center' } }, h('span', { class: 'note' }, 'q 草稿'), probCube(t, Q[j], { w: 46, rh: 14, hi: g })),
        j < 3 ? h('div', { class: 'vstack', 'data-s': '2', 'data-f': '2', style: { alignItems: 'center' } }, h('span', { class: 'note' }, 'p 目标（真实）'), probCube(t, Pd[j].p, { w: 46, rh: 14, hi: g, nolab: true }))
          : h('div', { class: 'vstack', 'data-s': '2', style: { alignItems: 'center', width: '60px' } }, h('span', { class: 'note', style: { whiteSpace: 'normal' } }, '这一位的 p 以被拒的草稿为前文，用不上'))),
      h('div', { 'data-s': '3', style: { minHeight: '46px', textAlign: 'center' } }, j < 3 ? h('div', { class: 'vstack', style: { alignItems: 'center', gap: '1px' } },
        h('span', { class: 'num', style: { fontSize: '11.5px' } }, `min(1, ${fmt(Pd[j].p[g], 3)}/${fmt(Q[j][g], 2)}) = ${fmt(acc[j], 3)}`),
        h('span', { class: 'num', style: { fontSize: '11.5px' } }, `u = ${U[j]}`),
        h('b', { style: { color: U[j] < acc[j] ? '#2b8a3e' : '#c0392b', fontSize: '12.5px' } }, U[j] < acc[j] ? '✓ 接受' : `✗ 拒绝 → 重采样「${t[pickR]}」`)) : h('span', { class: 'note' }, '前面已拒绝，丢弃')));
  });
  const head = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginBottom: '6px' } },
    h('span', { class: 'tok', style: { fontSize: '13px' } }, '一只小猫的叫声是“'), car(),
    at('1', null, net('草稿模型', '小 · 自回归猜 4 个', { kind: 'llm', attrs: { 'data-f': '1' } })), at('1', null, car()),
    at('2', null, net('目标模型 2B', '1 次前向验证 4 个位置', { kind: 'llm', stack: true, attrs: { 'data-f': '2' } })), at('3', null, car()),
    at('3', null, h('span', { class: 'tok', 'data-f': '3', style: { fontSize: '13px', background: '#e9f3ea', color: '#2b8a3e' } }, '输出：喵 喵 喵')));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('普通解码：每个 token 一次完整前向，每次都要把约 4.3 GB 权重从显存读一遍'),
    ipNote('解码时每步只算 1 个 token，GPU 的算力大部分闲着，瓶颈在读权重和 KV 缓存。一次前向算 1 个位置和算 5 个位置，耗时几乎一样。投机解码利用的就是这一点。'))));
  ins.append(at('1-1', null, ipNote('一个小得多的草稿模型（同词表，比如 0.5B）先自回归地猜 4 个 token，记下每一步的分布 q。草稿很便宜，猜错也没关系。草稿的分布是示意。')));
  ins.append(at('2-2', null, ipNote('目标模型把「前文 + 4 个草稿 token」一次送进去，因果掩码保证第 j 个位置只看到前面的草稿，于是一次前向就得到 4 个位置各自的真实分布 p。这里的 p 是本模型续写这句话时真实的逐步输出。')));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`位置 3 的剩余分布 max(0, p − q) 归一化：${Pd[2].t.map((t, i) => resN[i] > 0 ? `${t} ${fmt(resN[i], 3)}` : null).filter(Boolean).join('，')}；u′ = ${u2} → 「${Pd[2].t[pickR]}」`),
    ipNote('从左到右逐个检查：以 min(1, p/q) 的概率接受草稿；第一次拒绝时，从 max(0, p − q) 归一化后的分布里重采样一个 token，后面的草稿全部丢弃。可以证明，这样输出的每个 token 恰好服从目标分布 p（接受部分贡献 min(p, q)，重采样部分补上 p − min(p, q)），所以加速不改变结果分布。本例 1 次目标前向得到 3 个 token；若 4 个全被接受，还能从第 5 个位置的 p 免费多采 1 个。'))));
  {
    const out = h('div'); let al = .8, K = 4, c = .05;
    const draw = () => {
      const Ek = k => (1 - Math.pow(al, k + 1)) / (1 - al), xs = [...Array(11).keys()].map(i => i / 10 * .98);
      out.innerHTML = '';
      out.append(h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
        ipPlot({ w: 340, h: 160, padR: 52, xr: [0, 1], yr: [1, 9], xt: [0, .5, 1], yt: [1, 3, 5, 7, 9], xl: '接受率 α', yl: '每次目标前向产出的 token',
          series: [2, 4, 8].map((k, j) => ({ x: xs, y: xs.map(a => (1 - Math.pow(a, k + 1)) / (1 - a)), c: ['#9aa3ab', '#8a2b1f', '#1c6fd6'][j], label: `k = ${k}`, lx: 10, ldy: [8, 4, 0][j] })), pts: [[al, Ek(K), '', '#8a2b1f']] }),
        h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '600px' } },
          ipEq(`E[每次产出] = (1 − α<sup>k+1</sup>) / (1 − α) = ${fmt(Ek(K), 2)}`), ipEq(`草稿每次成本是目标的 ${pct(c, 0)}：加速 ≈ ${fmt(Ek(K), 2)} / (1 + ${K} × ${c}) = ${fmt(Ek(K) / (1 + K * c), 2)} 倍`),
          ipNote('α 是草稿被接受的平均概率，取决于草稿和目标有多像。k 越大，一次可能产出越多，但后面的草稿越容易被丢弃，草稿本身的成本也越高。实际 α 常在 0.6–0.9。', '600px'))));
    };
    const sa = seg(['α = 0.6', 'α = 0.8', 'α = 0.9'], i => { al = [.6, .8, .9][i]; draw(); }, 1), sk = seg(['k = 2', 'k = 4', 'k = 8'], i => { K = [2, 4, 8][i]; draw(); }, 1);
    draw();
    ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { gap: '12px' } }, sa, sk), out)));
  }
  ins.append(at('5-5', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
    h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
      h('span', { class: 'tok', style: { fontSize: '12.5px' }, html: 'x<sub>≤t</sub>' }), car(), net('主模型', '最后一层隐状态 h<sub>t</sub>', { kind: 'llm', stack: true }), car(),
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'tok', style: { fontSize: '12px', height: '24px' } }, '头 → token t+1'),
        h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, net('MTP 模块', 'h<sub>t</sub> + emb(t+1) → 1 个块', { kind: 'mlp' }), car(), h('span', { class: 'tok', style: { fontSize: '12px', height: '24px' } }, 'token t+2')))),
    ipNote('不用单独的草稿模型：DeepSeek-V3 训练时多接一个 MTP 模块，用主模型的隐状态加上「下一个 token」的嵌入，再预测「下下个 token」，作为额外的训练信号；推理时它就是现成的草稿，报告的接受率 85%–90%，生成速度约 1.8 倍。EAGLE 也在隐状态（特征）层面做草稿，Medusa 则在最后一层上并联多个预测头。', '420px'))));
  st.append(head, h('div', { class: 'calc', style: { gap: '18px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, ...cols), ins);
};

/* 图 27.1　PagedAttention、前缀共享与连续批处理 */
FIG.paged = (st, fig) => {
  const B = 16, NB = 48, R = [{ n: 'A', len: 70, c: '#1c6fd6' }, { n: 'B', len: 25, c: '#2b8a3e' }, { n: 'C', len: 110, c: '#c26a12' }];
  const cell = (c, o = {}) => h('span', { title: o.t || '', style: { width: '15px', height: '15px', borderRadius: '2px', background: c || '#f1f1f1', opacity: o.op ?? 1, backgroundImage: o.hatch ? 'repeating-linear-gradient(45deg,#ffffffaa 0 2px,transparent 2px 5px)' : '', outline: o.ol ? '1.5px solid #222' : '' } });
  const memGrid = cells => h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(16, 15px)', gap: '2px' } }, ...cells);
  const rnd = RL.rng(3), perm = [...Array(NB).keys()].sort(() => rnd() - .5);
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  { // 0 预分配
    const cells = []; let used = 0;
    R.forEach(r => { const nb = Math.ceil(r.len / B); for (let k = 0; k < 16; k++) cells.push(cell(r.c, { op: k < nb ? 1 : .25, hatch: k >= nb })); used += nb; });
    const w = 48 - used;
    ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } }, h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, 'KV 显存：48 块 × 16 个 token'), memGrid(cells)),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        ipEq(`每个请求按最大长度 256 预留连续的 16 块：A 用 ${Math.ceil(70 / B)} 块、B 用 ${Math.ceil(25 / B)} 块、C 用 ${Math.ceil(110 / B)} 块，浪费 ${w} 块（${pct(w / 48, 0)}）`),
        ipNote('生成之前不知道会多长，只能按上限预留连续空间。浅色斜纹是被预留却没用上的部分。显存满了，第 4 个请求就进不来，并发数被浪费掉的显存限制住了。', '520px')))));
  }
  { // 1 分页
    const own = Array(NB).fill(null), tables = {}; let p = 0;
    R.forEach(r => { tables[r.n] = []; for (let k = 0; k < Math.ceil(r.len / B); k++) { const b = perm[p++]; own[b] = r; tables[r.n].push(b); } });
    const cells = own.map((r, b) => r ? cell(r.c, { hatch: tables[r.n].at(-1) === b && r.len % B !== 0, t: `物理块 ${b}` }) : cell(null));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } }, h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '按块分配，散落在任意位置'), memGrid(cells)),
      h('div', { class: 'vstack', style: { gap: '4px', maxWidth: '520px' } },
        ...R.map(r => ipEq(`${r.n}（${r.len} 个 token）块表：[${tables[r.n].join(', ')}]，最后一块空 ${Math.ceil(r.len / B) * B - r.len} 格`, '12.5px')),
        ipNote(`像操作系统的虚拟内存：每个请求有一张块表，把逻辑上第几块映射到物理块。用到哪分到哪，浪费只剩每个请求最后半块，空出 ${NB - p} 块可以接更多请求。注意力核按块表去取 K、V，这就是 vLLM 的 PagedAttention（默认每块 16 个 token）。`, '520px')))));
  }
  { // 2 前缀共享
    const G = 8, pr = 3, gen = 2, cells = [];
    for (let k = 0; k < pr; k++) cells.push(cell('#7a3fd6', { ol: true, t: '共享的提示词块（引用计数 8）' }));
    for (let g = 0; g < G; g++) for (let k = 0; k < gen; k++) cells.push(cell(['#1c6fd6', '#2b8a3e', '#c26a12', '#c0392b', '#0b7285', '#a61e4d', '#5c940d', '#364fc7'][g]));
    while (cells.length < NB) cells.push(cell(null));
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap' } }, h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, 'GRPO 一组 8 个回答（第 13 章）'), memGrid(cells)),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        ipEq(`不共享：8 × (3 + 2) = 40 块　　共享提示词：3 + 8 × 2 = ${pr + G * gen} 块`),
        ipNote('同一个提示词采样 8 次，提示词部分的 K、V 完全相同。块表里让 8 个回答指向同一组物理块（引用计数 8），写到第一个不同的 token 时才复制（写时复制）。多轮对话、Agent 的长系统提示也一样：SGLang 的 RadixAttention 用前缀树在请求之间复用已经算过的前缀。', '520px')))));
  }
  { // 3 连续批处理
    const L = [6, 14, 4, 9, 5, 7, 3, 8], S = 4;
    const stat = []; { let t = 0; for (let i = 0; i < L.length; i += S) { const g = L.slice(i, i + S), m = Math.max(...g); g.forEach((l, j) => stat.push({ i: i + j, s: j, a: t, b: t + l, end: t + m })); t += m; } }
    const cont = []; { const free = Array(S).fill(0); L.forEach((l, i) => { const s = free.indexOf(Math.min(...free)); cont.push({ i, s, a: free[s], b: free[s] + l }); free[s] += l; }); }
    const Tst = Math.max(...stat.map(x => x.end)), Tc = Math.max(...cont.map(x => x.b)), work = L.reduce((a, b) => a + b);
    const COL = ['#1c6fd6', '#2b8a3e', '#c26a12', '#c0392b', '#0b7285', '#a61e4d', '#5c940d', '#7a3fd6'], u = 13;
    const gantt = (items, T, idle) => h('div', { style: { position: 'relative', width: T * u + 'px', height: S * 18 + 'px', background: '#f7f7f7', borderRadius: '3px' } },
      ...items.flatMap(x => [h('span', { style: { position: 'absolute', left: x.a * u + 'px', top: x.s * 18 + 2 + 'px', width: (x.b - x.a) * u - 1 + 'px', height: '14px', borderRadius: '2px', background: COL[x.i], color: '#fff', fontSize: '10px', textAlign: 'center', lineHeight: '14px' } }, 'R' + (x.i + 1)),
        idle && x.end > x.b ? h('span', { style: { position: 'absolute', left: x.b * u + 'px', top: x.s * 18 + 2 + 'px', width: (x.end - x.b) * u - 1 + 'px', height: '14px', borderRadius: '2px', backgroundImage: 'repeating-linear-gradient(45deg,#ccc 0 2px,transparent 2px 5px)' } }) : null]));
    ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, `静态批处理：${Tst} 步，利用率 ${pct(work / (Tst * S), 0)}`), gantt(stat, Tst, true),
        h('span', { class: 'lbl' }, `连续批处理：${Tc} 步，利用率 ${pct(work / (Tc * S), 0)}`), gantt(cont, Tst, false)),
      ipNote('8 个请求、4 个槽位，每格是一个解码步。静态批处理要等一批里最长的请求结束才换下一批，斜纹是空等。连续批处理（Orca 提出的按迭代调度）在每个解码步检查，谁结束了马上换新请求进来。它依赖分页的 KV 缓存：请求随时进出，显存也要随时分配和回收。', '400px'))));
  }
  st.append(ins);
};

/* 图 27.2　量化：真实 k 向量的 INT8 / INT4，按张量与按组 */
FIG.quant = (st, fig) => {
  const K = T('llm.cat.k'), x = Array.from(K.a.subarray(2 * 128, 3 * 128)), n = 128;
  const q = (v, bits, gsz) => { const qm = 2 ** (bits - 1) - 1, out = [], sc = [];
    for (let g = 0; g < n; g += gsz) { const blk = v.slice(g, g + gsz), s = Math.max(...blk.map(Math.abs)) / qm || 1; sc.push(s); blk.forEach(y => out.push(Math.max(-qm - 1, Math.min(qm, Math.round(y / s))))); }
    return { codes: out, sc, deq: out.map((c, i) => c * sc[Math.floor(i / gsz)]) }; };
  const err = r => { const e = r.deq.map((y, i) => y - x[i]); return { e, mae: e.reduce((a, b) => a + Math.abs(b), 0) / n, mx: Math.max(...e.map(Math.abs)) }; };
  const Q8 = q(x, 8, n), Q4t = q(x, 4, n), Q4g = q(x, 4, 32), E8 = err(Q8), E4t = err(Q4t), E4g = err(Q4g);
  const sx = Math.max(...x.map(Math.abs)), med = [...x.map(Math.abs)].sort((a, b) => a - b)[64];
  const slab = (v, sc, nm, note, f) => h('div', { class: 'calc', style: { gap: '14px', flexWrap: 'nowrap' }, 'data-f': f }, h('span', { class: 'lbl', style: { width: '210px', textAlign: 'right', whiteSpace: 'normal' } }, nm),
    cube({ w: 420, hgt: 16, d: 8, tex: texURL(Float32Array.from(v), 1, n, { scale: sc, maxC: n }), dims: { w: '128' } }), note ? h('span', { class: 'note', html: note }) : null);
  const stackAt = (s_, el) => { const e = at(s_, null, el); e.style.gridArea = '1/1'; return e; };
  const top = h('div', { class: 'vstack', style: { gap: '6px' } },
    slab(x, sx * .6, '「猫」的 k（第 20 层，真实）', `最大 |x| ${fmt(sx, 2)}<br>中位数 |x| ${fmt(med, 2)}`, '0'),
    h('div', { class: 'gstack' },
      stackAt('0-0', slab(E8.e, 1, 'INT8 的误差（色阶 ±1）', `平均 |误差| ${fmt(E8.mae, 4)}`, '0')),
      stackAt('1-1', slab(E4t.e, 1, 'INT4 · 整个向量一个 scale 的误差', `平均 |误差| ${fmt(E4t.mae, 3)}`, '1')),
      stackAt('2', slab(E4g.e, 1, 'INT4 · 每 32 个一组的误差', `平均 |误差| ${fmt(E4g.mae, 3)}`, '2'))));
  const show8 = [0, 1, 2, 3, 4, 5].map(i => `${fmt(x[i], 3)}→${Q8.codes[i]}→${fmt(Q8.deq[i], 3)}`).join('　');
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`对称 INT8：scale = max|x| / 127 = ${fmt(Q8.sc[0], 4)}　q = round(x / scale) ∈ [−128, 127]　x̂ = q · scale`),
    ipEq(`前 6 维：${show8}`, '12.5px'),
    ipNote('KV 缓存和权重都可以这样存：每个数从 16 位降到 8 位，再附一个 scale。INT8 的误差很小，几乎无损。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`INT4 只有 −8 … 7 共 16 个格：scale = ${fmt(sx, 2)} / 7 = ${fmt(Q4t.sc[0], 3)}，比中位数 ${fmt(med, 2)} 还大`),
    ipNote(`这个向量里有少数几个很大的值（离群值），一个 scale 要照顾最大的那个，于是大部分小数值都被量化成 0 或 ±1，平均误差是 INT8 的 ${Math.round(E4t.mae / E8.mae)} 倍。大模型的激活和 K 普遍有这种离群通道。`))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`每 32 个数一个 scale：[${Q4g.sc.map(s => fmt(s, 3)).join(', ')}]　平均误差降到 ${fmt(E4g.mae, 3)}（每个数多摊 16 / 32 = 0.5 位）`),
    ipNote('分组（group-wise）让离群值只影响自己那一组。权重的 INT4 量化几乎都按组做（常见每组 64 或 128 个）。GPTQ 在此基础上逐列量化，并用二阶信息把误差补偿到还没量化的列上；AWQ 先找出对激活影响大的通道，放大后再量化；SmoothQuant 把激活的离群值按通道「挪」到权重上，让 W8A8 可行。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '8px' } },
    barRows([{ t: 'BF16', v: 4.3 }, { t: 'INT8', v: 2.2 }, { t: 'INT4（按组）', v: 1.25, hi: true }], { f: v => fmt(v, 2) + ' GB', lw: 100, bw: 220 }),
    ipNote('本模型权重约 4.3 GB（BF16），INT4 约 1.2 GB，单张消费级显卡甚至手机都能放下。解码时读权重是瓶颈，权重变小就直接变快。KV 缓存用 FP8 存，每 token 从 112 KB 降到 56 KB。训练端，DeepSeek-V3 用 FP8 做大部分矩阵乘法（细粒度的分块 scale），是第一个公开的超大规模 FP8 训练。'))));
  st.append(top, ins);
};
