/* ===== 第 26 章：思维链 CoT 与测试时计算 ===== */

/* 图 26.1　为什么写出来就能多算：一次前向的串行深度固定为 L，每写一个 token 就多一次完整前向。
   层数取本模型的 28 层；猜杯子的题目是手写的示例。 */
FIG.cotDepth = (st, fig) => {
  const L = 28, ROWS = 7;
  const SW = [['A', 'B'], ['B', 'C'], ['A', 'C'], ['A', 'B']];
  const states = []; let ball = 'A';
  for (const [x, y] of SW) { ball = ball === x ? y : ball === y ? x : ball; states.push(ball); }
  const col = (label, cls, o = {}) => h('div', { class: 'cd-col ' + (cls || '') },
    ...Array.from({ length: ROWS }, (_, r) => h('div', { class: 'cd-cell' + (o.hot ? ' hot' : '') + (o.hotRows && o.hotRows.includes(r) ? ' hot' : '') })),
    h('span', { class: 'tok' + (o.tokCls ? ' ' + o.tokCls : '') }, label));
  const layerAxis = () => h('div', { class: 'cd-col cd-axis' }, ...Array.from({ length: ROWS }, (_, r) => h('span', null, r === 0 ? `第 ${L} 层` : r === 3 ? '⋮' : r === ROWS - 1 ? '第 1 层' : '')), h('span', { class: 'lbl' }, '输入'));
  const prompt = ['球在A', ...SW.map(([x, y]) => `换${x}${y}`), '在哪？'];

  // A：直接回答
  const ansA = col(ball, 'ans', { hot: true, tokCls: 'ans' });
  const gA = h('div', { class: 'cd-grid' }, layerAxis(), ...prompt.map(t => col(t, 'p')), ansA);
  // B：写出中间状态
  const cots = states.map((s, i) => col('→' + s, 'cot', { hot: true, tokCls: 'gen' }));
  const ansB = col(ball, 'ans', { hot: true, tokCls: 'ans' });
  const gB = h('div', { class: 'cd-grid' }, layerAxis(), ...prompt.map(t => col(t, 'p')), ...cots, ansB);
  // 连线：每一列的顶层输出 → 下一列的输入
  const chain = [...cots, ansB];
  for (let i = 0; i + 1 < chain.length; i++) fig.wire(chain[i].firstChild, chain[i + 1].querySelector('.tok'), { s: '2-2', from: 'r', to: 'l', color: '#d6336c', wd: 1.8 });

  // 第 2 步：滑块，交换次数 vs 深度
  let k = 4;
  const sl = h('input', { type: 'range', min: 1, max: 64, value: k, style: { width: '240px' } });
  const kbox = h('div');
  const bar = (lab, v, mx, col, txt) => h('div', { class: 'calc', style: { gap: '8px', flexWrap: 'nowrap' } }, h('span', { style: { width: '150px', fontSize: '13px' } }, lab),
    h('div', { style: { width: Math.max(3, Math.min(1, v / mx) * 520) + 'px', height: '14px', background: col, borderRadius: '2px' } }), h('span', { class: 'num' }, txt));
  const drawK = () => {
    const mx = Math.max(L, k * 8);
    kbox.innerHTML = '';
    kbox.append(h('div', { class: 'vstack', style: { gap: '6px' } },
      bar('需要的串行更新', k, k, '#c0392b', `${k} 次：每次交换都要用上一步的结果`),
      bar('直接回答的深度', L, Math.max(L, k * 4), '#9aa3ab', `${L} 层，与 k 无关`),
      bar('写出中间状态后', L * (k + 1), L * (k + 1), '#2b8a3e', `${L} × (${k} + 1) = ${(L * (k + 1)).toLocaleString()} 层`)));
  };
  sl.addEventListener('input', () => { k = +sl.value; drawK(); });
  drawK();

  // 第 3 步：深度和计算的账（本模型：28 层，语言模型约 1.7B 参数）
  const N = 1.7e9, rows = [0, 20, 200, 2000, 20000];
  const tab = h('table', { class: 't compact', style: { margin: 0 } },
    h('tr', null, h('th', null, '思考 token 数 T'), h('th', null, '答案位置的最长串行路径'), h('th', null, '额外计算 ≈ 2 × 参数 × T'), h('th', null, '额外占用的 KV 缓存')),
    ...rows.map(T => h('tr', T === 200 ? { style: { background: '#fde8ef' } } : null, h('td', { class: 'num' }, T.toLocaleString()), h('td', { class: 'num' }, `${(L * (T + 1)).toLocaleString()} 层`),
      h('td', { class: 'num' }, T ? `${fmt(2 * N * T / 1e12, T < 200 ? 2 : 1)} TFLOP` : '0'), h('td', { class: 'num' }, T ? `${(112 * T / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} MB` : '0'))));

  // 第 4 步：理论阶梯
  const lad = [['不写中间步骤（常数深度）', 'TC⁰：能做高度并行的计算（计数、比较、查表），做不了「必须一步接一步」的问题，例如长串置换的复合', '#9aa3ab'],
    ['写 O(log n) 步', '比 TC⁰ 只多一点点', '#b9c0c7'],
    ['写 O(n) 步', '能模拟有限状态机：所有正则语言，包括上面的猜杯子', '#8fb0d6'],
    ['写多项式步', 'P：多项式时间能解的问题都能表达', '#2b8a3e']];
  const ladder = h('div', { class: 'vstack', style: { gap: '4px', maxWidth: '820px' } }, ...lad.map(([a, b, c], i) => h('div', { class: 'cd-lad', style: { marginLeft: i * 26 + 'px', borderLeftColor: c } }, h('b', null, a), h('span', null, b))));

  st.append(h('div', { class: 'gstack', style: { alignItems: 'start' } },
    h('div', { class: 'vstack', style: { gap: '0' } },
      at('0-1', null, h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '直接回答：问题读完，答案位置一次前向给出结果'), gA)),
      at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px', marginTop: '12px' } }, h('div', { class: 'calc' }, h('span', { class: 'lbl' }, '交换次数 k'), sl), kbox))),
    at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '写出中间状态：每个新 token 都从第 1 层重新算起，并且能读到前面写下的结果'), gB)),
    at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } }, tab,
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '按本模型计算：28 层，语言模型约 17 亿参数，每个 token 的 KV 缓存 112 KB（第 4 章）。计算量只计矩阵乘法、忽略注意力；粉色一行是一道普通数学题的量级，推理模型解竞赛题常写上万 token。'))),
    at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } }, ladder,
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '结论来自 Merrill & Sabharwal（2024）、Feng 等（2023）、Li 等（2024）对 Transformer 表达能力的分析，前提是数值精度为 O(log n) 位。「能表达」不等于「能学会」：它说明写出中间步骤给了模型做这些计算的空间，学不学得会要看数据和训练。')))));
  return {};
};

/* 图 26.2　同一道题，七种做法。推理文字和 PRM 分数为手写示意；程序一步的日期在浏览器里实时计算 */
FIG.cotMethods = (st, fig) => {
  const Qn = '小狗 3 月 2 日打第一针，之后每隔 21 天打一针，共三针。第三针是几月几日？';
  const box = h('div');
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '题目'), h('span', { style: { fontSize: '14px' } }, Qn)), box);
  const ok = t => h('span', { class: 'cm-ok' }, t + ' ✓'), bad = t => h('span', { class: 'cm-bad' }, t + ' ✗');
  const step = (txt, cls) => h('div', { class: 'cm-step ' + (cls || '') }, h('span', { html: txt }));
  const meta = (how, cost) => h('div', { class: 'cm-meta' }, h('span', null, h('b', null, '怎么做'), how), h('span', null, h('b', null, '代价'), cost));
  const d = new Date(2026, 2, 2 + 21 * 2), real = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  const P = [
    () => h('div', { class: 'vstack', style: { gap: '8px' } }, meta('读完题直接写答案', '1 次前向出答案'),
      h('div', { class: 'cm-chain' }, step('答：'), bad('4 月 12 日')),
      h('span', { class: 'note' }, '日期加法里有进位（3 月有 31 天），要在一次前向里同时算对「2 + 42」和「跨月」，容易差一天。')),
    () => h('div', { class: 'vstack', style: { gap: '8px' } }, meta('提示里给几个带推理过程的例子（few-shot），或者只加一句「请一步一步想」（zero-shot）', '回答变长'),
      h('div', { class: 'cm-chain' }, step('第一针 3 月 2 日。'), step('第二针：2 + 21 = 23，<b>3 月 23 日</b>。'), step('第三针：23 + 21 = 44，3 月有 31 天，44 − 31 = 13。'), step('答：'), ok('4 月 13 日'))),
    () => {
      const S = [['… 3 月有 31 天，44 − 31 = 13', '4 月 13 日', 1], ['… 2 + 42 = 44，减去 31', '4 月 13 日', 1], ['… 3 月有 30 天，44 − 30 = 14', '4 月 14 日', 0],
        ['… 先算第二针 23 日，再加 21 天', '4 月 13 日', 1], ['… 每隔 21 天，所以是 3 月 23 日', '3 月 23 日', 0]];
      const votes = {}; S.forEach(s => votes[s[1]] = (votes[s[1]] || 0) + 1);
      const win = Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0];
      return h('div', { class: 'vstack', style: { gap: '8px' } }, meta('温度大于 0，采样多条推理，答案多数投票（self-consistency）', `N 条就是 N 倍计算，这里 N = ${S.length}`),
        h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '20px', flexWrap: 'nowrap' } },
          h('div', { class: 'vstack', style: { gap: '3px' } }, ...S.map(([t, a, y], i) => h('div', { class: 'cm-samp' }, h('span', { class: 'n' }, `#${i + 1}`), h('span', null, t), y ? ok(a) : bad(a)))),
          h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '投票'), ...Object.entries(votes).map(([a, n]) => h('div', { class: 'calc', style: { gap: '6px' } },
            h('span', { style: { width: '72px', fontSize: '13px', fontWeight: a === win ? 700 : 400 } }, a), h('div', { style: { width: n * 40 + 'px', height: '12px', background: a === win ? 'var(--accent)' : '#c9b8b2', borderRadius: '2px' } }), h('span', { class: 'num' }, n)))))
      );
    },
    () => {
      const node = (t, tag, cls) => h('div', { class: 'cm-node ' + (cls || '') }, h('span', { html: t }), tag ? h('em', null, tag) : null);
      const tree = (n, kids = []) => h('li', null, n, kids.length ? h('ul', null, ...kids) : null);
      return h('div', { class: 'vstack', style: { gap: '8px' } }, meta('把「一个想法」当作树的节点：每层生成几个候选，让模型自己评估「可行 / 也许 / 不可能」，只展开好的，走不通就回溯（Tree of Thoughts）', '每个节点都要调用模型生成和评估，几十到上百次'),
        h('ul', { class: 'cm-tl' }, tree(node('题目', '', 'root'), [
          tree(node('先算总天数：21 × 2 = 42', '可行', 'good'), [
            tree(node('3 月 2 日 + 42 天，3 月有 30 天', '不可能', 'cut')),
            tree(node('3 月 2 日 + 42 天，3 月有 31 天', '可行', 'good'), [tree(node('2 + 42 − 31 = 13 → <b>4 月 13 日</b>', '答案', 'win'))])]),
          tree(node('逐针往后推', '可行', 'good'), [tree(node('3 月 23 日 → 再 + 21', '也许，暂不展开', ''))]),
          tree(node('第三针 = 第一针 + 21', '不可能', 'cut'))])));
    },
    () => {
      const chain = (name, steps, pick) => h('div', { class: 'cm-prm' + (pick ? ' win' : '') }, h('span', { class: 'lbl' }, name),
        ...steps.map(([t, s]) => h('div', { class: 'cm-ps' }, h('span', null, t), h('span', { class: 'cm-sbar' }, h('i', { style: { width: s * 100 + '%', background: s < .5 ? '#c0392b' : '#2b8a3e' } })), h('span', { class: 'num' }, fmt(s, 2)))),
        h('div', { class: 'cm-ps' }, h('b', null, '这条的分数 = 最弱一步'), h('span'), h('b', { class: 'num' }, fmt(Math.min(...steps.map(x => x[1])), 2))));
      return h('div', { class: 'vstack', style: { gap: '8px' } }, meta('训练一个过程奖励模型（PRM）给每一步打分，在 N 条候选里选最好的一条（best-of-N），或者在搜索时剪掉坏步骤', '要有逐步标注的数据训练验证器；推理时多一个模型'),
        h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '18px', flexWrap: 'nowrap' } },
          chain('候选 1', [['第一针 3 月 2 日', .98], ['第二针 3 月 23 日', .96], ['3 月有 30 天，44 − 30 = 14', .08], ['4 月 14 日', .31]], false),
          chain('候选 2', [['第一针 3 月 2 日', .98], ['第二针 3 月 23 日', .97], ['3 月有 31 天，44 − 31 = 13', .93], ['4 月 13 日', .95]], true)),
        h('span', { class: 'note', style: { maxWidth: '900px' } }, '只看最终答案的结果奖励模型（ORM）只能判断整条对不对；PRM 能指出错在第 3 步。两条候选前两步一样，PRM 让我们在出错的地方就把候选 1 淘汰。'));
    },
    () => h('div', { class: 'vstack', style: { gap: '8px' } }, meta('用可验证的奖励做强化学习（第 13 章 GRPO），模型自己学会写很长的推理：分解、验算、发现错误、换一条路（o1、DeepSeek-R1）', '训练要大规模 RL；推理时常写几千到几万 token'),
      h('div', { class: 'cm-chain long' }, h('span', { class: 'tok sp' }, '<think>'), step('第一针 3 月 2 日，第二针 3 月 23 日。第三针再加 21 天：23 + 21 = 44，3 月有 30 天，44 − 30 = 14，所以是 4 月 14 日。'),
        step('<b class="cm-wait">等等</b>，3 月是大月，有 31 天，不是 30 天。重新算：44 − 31 = 13。'), step('验算：3 月 2 日到 4 月 13 日，3 月里还剩 29 天，再加 4 月的 13 天，共 42 天 = 2 × 21。对。'),
        h('span', { class: 'tok sp' }, '</think>'), step('第三针是'), ok('4 月 13 日'))),
    () => h('div', { class: 'vstack', style: { gap: '8px' } }, meta('让模型把计算写成代码，交给解释器执行（PAL、Program of Thoughts）；推理负责「列式」，计算交给程序', '要有安全的执行环境'),
      h('div', { class: 'calc', style: { alignItems: 'center', gap: '0', flexWrap: 'nowrap' } },
        h('pre', { class: 'json', style: { maxWidth: '440px' } }, `from datetime import date, timedelta
first = date(2026, 3, 2)
third = first + timedelta(days=21 * 2)
print(third)`), link('解释器执行', '', { kind: 'code', nolink: true }),
        h('pre', { class: 'json', style: { maxWidth: '160px' } }, real), car(), ok('4 月 13 日')),
      h('span', { class: 'note' }, '右边的日期是浏览器用同样的公式实时算出来的：模型只负责列式，进位和月份长度交给程序。')),
  ];
  return { step: k => { box.innerHTML = ''; box.append(P[k]()); } };
};

/* 图 26.3　多数投票的准确率随采样数 N 怎样变化：按多项分布精确计算（浏览器里实时算） */
FIG.cotVote = (st, fig) => {
  let p = .45, d = .25;
  const sp = h('input', { type: 'range', min: 5, max: 90, value: p * 100, style: { width: '180px' } });
  const sd = h('input', { type: 'range', min: 0, max: 90, value: d * 100, style: { width: '180px' } });
  const lp = h('span', { class: 'num' }), ld = h('span', { class: 'num' });
  const box = h('div');
  const key = (c, dash, t) => h('span', { style: { fontSize: '12.5px', whiteSpace: 'nowrap', display: 'inline-flex', alignItems: 'center', gap: '6px' } },
    h('i', { style: { width: '22px', borderTop: `2px ${dash ? 'dashed' : 'solid'} ${c}` } }), t);
  const NMAX = 64, lf = [0]; for (let i = 1; i <= NMAX; i++) lf[i] = lf[i - 1] + Math.log(i);
  function vote(N) {
    const r = Math.max(0, 1 - p - d); let acc = 0;
    for (let c = 0; c <= N; c++) for (let w = 0; c + w <= N; w++) {
      const s = N - c - w;
      if ((r === 0 && s > 0) || (d === 0 && w > 0)) continue;
      const lp_ = lf[N] - lf[c] - lf[w] - lf[s] + (c ? c * Math.log(p) : 0) + (w ? w * Math.log(d) : 0) + (s ? s * Math.log(r) : 0);
      let win = 0;
      if (c > w) win = c >= 2 ? 1 : 1 / (1 + s);
      else if (c === w && c >= 2) win = .5;
      else if (c === w && c === 1) win = 1 / (2 + s);
      acc += win * Math.exp(lp_);
    }
    return acc;
  }
  function draw() {
    if (p + d > 1) d = Math.round((1 - p) * 100) / 100, sd.value = d * 100;
    lp.textContent = pct(p, 0); ld.textContent = pct(d, 0);
    const xs = Array.from({ length: NMAX }, (_, i) => i + 1), mv = xs.map(vote), pa = xs.map(N => 1 - Math.pow(1 - p, N));
    box.innerHTML = '';
    box.append(h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { gap: '6px' } },
        h('div', { class: 'calc', style: { gap: '18px' } }, key('#8a2b1f', false, '多数投票'), key('#9aa3ab', true, 'pass@N：N 条里至少一条对'), key('#d6336c', true, '单次采样')),
        cPlot({ w: 560, h: 230, xr: [0, NMAX - 1], yr: [0, 1], yt: [0, .25, .5, .75, 1], ytf: v => pct(v, 0), xt: [0, 7, 15, 31, 63], xtf: v => v + 1,
          hl: [[p, '单次 ' + pct(p, 0)]], series: [{ y: pa, c: '#9aa3ab', dash: '4 3' }, { y: mv, c: '#8a2b1f', w: 2.4 }] }),
        h('span', { class: 'lbl', style: { textAlign: 'center' } }, '横轴：采样条数 N')),
      h('div', { class: 'vstack', style: { gap: '6px', fontSize: '13.5px', maxWidth: '360px' } },
        h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, 'N'), h('th', null, '多数投票'), h('th', null, 'pass@N')),
          ...[1, 5, 16, 64].map(N => h('tr', null, h('td', { class: 'num' }, N), h('td', { class: 'num' }, pct(mv[N - 1], 1)), h('td', { class: 'num' }, pct(pa[N - 1], 1))))),
        h('span', { class: 'note' }, p > d ? '正确答案是众数：N 越大，多数投票越接近 100%。' : '最常见的错误答案比正确答案还常见：N 越大，多数投票越确定地选错。pass@N 仍在上升，中间的差距只有验证器（单元测试、PRM）才能拿回来。'))));
  }
  sp.addEventListener('input', () => { p = sp.value / 100; draw(); });
  sd.addEventListener('input', () => { d = sd.value / 100; draw(); });
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '单次答对的概率 p'), sp, lp, h('span', { class: 'lbl', style: { marginLeft: '14px' } }, '最常见错误答案的概率 q'), sd, ld,
    h('span', { class: 'note' }, '其余错误答案各不相同')), box);
  draw();
  return { step: k => { [p, d] = [[.45, .25], [.3, .4], [.3, .4]][k]; sp.value = p * 100; sd.value = d * 100; draw(); } };
};
