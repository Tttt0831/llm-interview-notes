/* ===== 第 20 章：Agentic RL =====
   沿用第四部分的任务「第二针什么时候打？周六上午能约吗？」。轨迹里各段的 token 数按第 15、19 章的模板估算，
   奖励设计与 4 条轨迹为示意；优势、掩码比例、时间线都在浏览器里实时计算。 */
const AGC = { pr: '#c9ccd1', md: '#4f7fd9', ev: '#e0a35a' };
// 一条轨迹：[类型, token 数, 说明]；提示部分很长，按 1/10 画
function trajBand(segs, o = {}) {
  const sc = o.sc || .16, pw = n => Math.max(6, n * sc * (segs === null ? 1 : 1)), disp = segs.map(([t, n]) => [t, t === 'pr' ? n / 10 : n]);
  const tot = disp.reduce((a, s) => a + s[1], 0), W = Math.round(tot * sc);
  const tex = texVBands(disp.map(([t, n], i) => [n, o.color ? o.color(t, i) : AGC[t]]), tot);
  const band = cube({ w: W, hgt: o.hgt || 18, d: 8, tex, dims: {}, padB: 2 });
  if (!o.labels) return band;
  const row = h('div', { style: { position: 'relative', width: W + 14 + 'px', height: '16px' } });
  let x = 2; disp.forEach(([t, n], i) => { const w = n * sc; if (o.labels[i] && w > 18) row.append(h('span', { class: 'num', style: { position: 'absolute', left: x + 'px', width: w + 'px', textAlign: 'center', fontSize: '10.5px', color: '#5b6670', whiteSpace: 'nowrap', overflow: 'hidden' } }, o.labels[i])); x += w; });
  return h('div', { class: 'vstack', style: { gap: '1px' } }, band, row);
}

/* 图 20.1　一条多轮轨迹怎样变成训练信号：掩码、组内比较、信用分配 */
FIG.agenticTraj = (st, fig) => {
  const T1 = [['pr', 1900], ['md', 45], ['ev', 240], ['md', 35], ['ev', 160], ['md', 110]];
  const lab1 = ['提示 1,900', '调用 45', '检索结果 240', '调用 35', '结果 160', '回答 110'];
  const model = T1.filter(s => s[0] === 'md').reduce((a, s) => a + s[1], 0), all = T1.reduce((a, s) => a + s[1], 0);
  const legend = h('div', { class: 'calc', style: { gap: '14px' } }, ...[['pr', '提示：system、工具定义、图片、问题（按 1/10 的长度画）'], ['md', '模型生成：思考、工具调用、回答'], ['ev', '环境返回：工具结果']].map(([t, s]) => h('span', { class: 'note' }, h('span', { style: { display: 'inline-block', width: '12px', height: '12px', background: AGC[t], borderRadius: '2px', marginRight: '5px', verticalAlign: '-1px' } }), s)));
  const mask = h('div', { 'data-s': '1', 'data-f': '1' }, h('span', { class: 'lbl' }, '损失掩码 m（1 = 算损失）'), trajBand(T1, { sc: .55, color: t => t === 'md' ? '#2b8a3e' : '#eeeeea', labels: T1.map(([t]) => t === 'md' ? '1' : '0') }));
  const top = h('div', { class: 'vstack', style: { gap: '8px' } }, legend,
    h('div', { 'data-f': '0' }, h('span', { class: 'lbl' }, '轨迹 τ₁：检索两次后回答'.replace('₁', '1')), trajBand(T1, { sc: .55, labels: lab1 })), mask);
  // 4 条轨迹的组
  const G = [
    { n: 'τ1', d: '检索「疫苗」、检索「预约」，回答正确并提议预约', s: T1, r: 1, why: '答对' },
    { n: 'τ2', d: '不检索，直接编了一个日期', s: [['pr', 1900], ['md', 95]], r: 0, why: '答错' },
    { n: 'τ3', d: '答对，但重复检索了 3 次', s: [['pr', 1900], ['md', 40], ['ev', 240], ['md', 30], ['ev', 240], ['md', 30], ['ev', 240], ['md', 110]], r: .9, why: '答对 − 0.1（超出 2 次的调用每次扣 0.1）' },
    { n: 'τ4', d: '工具调用的 JSON 两次写错，最后没有回答', s: [['pr', 1900], ['md', 50], ['ev', 30], ['md', 50], ['ev', 30]], r: -.2, why: '未完成 − 0.2（格式错误每次扣 0.1）' },
  ];
  const R = G.map(g => g.r), mu = R.reduce((a, b) => a + b) / R.length, sd = Math.sqrt(R.reduce((a, r) => a + (r - mu) ** 2, 0) / R.length), A = R.map(r => (r - mu) / sd);
  const grp = h('div', { style: { display: 'grid', gridTemplateColumns: 'auto auto auto auto', gap: '6px 12px', alignItems: 'center' } },
    ...['', '轨迹（模型的 token 按优势着色）', '奖励', '优势 A'].map(t => h('span', { class: 'lbl' }, t)),
    ...G.flatMap((g, i) => [h('span', { class: 'lbl' }, g.n), trajBand(g.s, { sc: .3, hgt: 14, color: t => t === 'md' ? css(div(A[i], 1.4)) : t === 'pr' ? '#e4e5e8' : '#f3e2cc' }),
      h('span', { class: 'num', title: g.why }, fmt(g.r, 1)), h('span', { class: 'num', style: { fontWeight: 700, color: A[i] > 0 ? '#c0392b' : '#1c6fd6' } }, (A[i] > 0 ? '+' : '') + fmt(A[i], 2))]));
  const ins = h('div', { class: 'insets' });
  {
    const R = ND('rag'), D = R.docs, Q = R.queries, q1 = Q[4], q2 = Q[2], chunk = i => `[${D[i].k}] ${D[i].t}`;
    const t1 = AG.topk(q1, 2), t2 = AG.topk(q2, 2);
    const HDR = '<|im_start|>assistant\n';
    const rows = [
      ['pr', '提示', 0, '<|im_start|>system\n# Tools … <tools>\n{"type": "function", "function": {"name": "search_kb", "parameters": {"query": "string"}}}\n{"type": "function", "function": {"name": "book_visit", …}}\n</tools> …<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|> ×256 <|vision_end|>它第二针疫苗什么时候打？这周六上午能约吗？<|im_end|>'],
      ['md', '模型', 1, `<tool_call>\n{"name": "search_kb", "arguments": {"query": "${q1.q}"}}\n</tool_call><|im_end|>`],
      ['ev', '环境', 0, `<|im_start|>user\n<tool_response>\n${t1.map(chunk).join('\n')}\n</tool_response><|im_end|>`],
      ['md', '模型', 1, `<tool_call>\n{"name": "search_kb", "arguments": {"query": "${q2.q}"}}\n</tool_call><|im_end|>`],
      ['ev', '环境', 0, `<|im_start|>user\n<tool_response>\n${t2.map(chunk).join('\n')}\n</tool_response><|im_end|>`],
      ['md', '模型', 1, '第二针一般在第一针之后 2–4 周，直到 16 周龄 [疫苗]。本院周六上午可以约，需至少提前一天 [预约]。需要我帮你预约吗？<|im_end|>'],
    ];
    const BG = { pr: '#f1f2f4', md: '#e6eefb', ev: '#fbf0e2' };
    const grid = h('div', { style: { display: 'grid', gridTemplateColumns: '44px 40px 1fr', gap: '4px 8px', alignItems: 'stretch', maxWidth: '980px' } },
      h('span', { class: 'lbl' }, '掩码'), h('span', { class: 'lbl' }, '来源'), h('span', { class: 'lbl' }, '轨迹 τ1 的原文（Qwen 对话模板，省略了部分说明文字）'),
      ...rows.flatMap(([t, who, m, txt]) => [
        h('span', { class: 'num', 'data-f': '1', style: { display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700, borderRadius: '3px', background: m ? '#2b8a3e' : '#e6e6e3', color: m ? '#fff' : '#888' } }, `m=${m}`),
        h('span', { class: 'lbl', style: { display: 'flex', alignItems: 'center', color: t === 'md' ? '#2f62a8' : t === 'ev' ? '#b06a1a' : 'var(--sub)' } }, who),
        h('pre', { class: 'json', style: { maxWidth: 'none', background: BG[t], borderLeft: `3px solid ${AGC[t]}`, fontSize: '11.5px' },
          html: (t === 'md' ? `<span style="color:#9aa3ab" title="运行程序加的角色头，m = 0">${AG.esc(HDR)}</span>` : '') + AG.mark(txt) })]));
    ins.append(at('0-1', null, h('div', { class: 'vstack', style: { gap: '8px' } }, grid, h('div', { class: 'gstack' },
      at('0-0', null, ipNote('第四部分的 Agent 已经能跑：模型写一段、调用工具、读结果、再写一段。Agentic RL 就是在这种多轮轨迹上做强化学习：让模型自己完成整个任务，按最终结果打分，再更新。和第三部分最大的不同是，轨迹里不全是模型写的：蓝色是模型生成的 <tool_call> 和回答，橙色的 <tool_response> 是运行程序执行检索后填回来的，而且常常比模型自己写的还长。检索结果是第 17 章 bge 模型的真实排序。'.replace(/</g, '&lt;'))),
      at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
        ipEq(`L = Σ<sub>t</sub> m<sub>t</sub> · ℓ<sub>t</sub> / Σ<sub>t</sub> m<sub>t</sub>　　这条轨迹约 ${nf(all)} 个 token，只有约 ${model} 个（${pct(model / all, 1)}）由模型生成、参与损失`),
        ipNote('掩码按 token 打：模型写的 <tool_call> … </tool_call><|im_end|> 和回答为 1；每段开头灰色的 <|im_start|>assistant 是运行程序加的角色头，和提示、<tool_response> 一样为 0。工具结果不是模型的动作，不能算进策略梯度：否则模型会被训练去「生成」检索结果，学会自己编工具输出。比率 ρ、KL 也只在 m = 1 的 token 上算。这和第 15 章 SFT 时工具结果的掩码为 0 是同一个道理，只是 RL 里漏掉它更危险；Search-R1 等工作专门比较过，不屏蔽检索内容训练明显变差。'.replace(/<(?!\/?sub)/g, '&lt;'))))))));
  }
  const bad = h('div', { class: 'vstack', style: { gap: '4px', marginTop: '10px' } }, h('span', { class: 'lbl' }, 'τ4 写错的那次调用（少了一个 }）和运行程序回的报错'),
    h('div', { class: 'calc', style: { gap: '10px', flexWrap: 'nowrap', alignItems: 'stretch' } },
      h('pre', { class: 'json', style: { background: '#e6eefb', borderLeft: `3px solid ${AGC.md}`, maxWidth: '420px' }, html: AG.mark('<tool_call>\n{"name": "search_kb", "arguments": {"query": "疫苗"}\n</tool_call><|im_end|>') }),
      h('pre', { class: 'json', style: { background: '#fbf0e2', borderLeft: `3px solid ${AGC.ev}`, maxWidth: '420px' }, html: AG.mark('<|im_start|>user\n<tool_response>\n{"error": "arguments 不是合法 JSON：第 1 行缺少 }"}\n</tool_response><|im_end|>') })),
    h('span', { class: 'note', style: { maxWidth: '860px' } }, '报错回执同样是环境给的，掩码为 0；负优势只落在模型自己写的 token 上，包括这段写错的 JSON。模型因此学会把格式写对，而不是学会「生成报错信息」。'));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '4px' } }, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, grp,
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '330px' } },
      ipEq(`μ = ${fmt(mu, 3)}，σ = ${fmt(sd, 3)}，A = (r − μ) / σ`, '12.5px'),
      ipNote('同一个任务采样 4 条轨迹，按结果打分：答对得 1；格式错误、多余的调用小幅扣分。然后和 GRPO（第 13 章）一样组内标准化，每条轨迹的优势复制给它<b>模型生成的</b>每个 token（红 = 鼓励，蓝 = 抑制），环境的部分不参与。', '330px'))), bad)));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('τ2 错在第一步就没去检索；τ4 错在调用格式。可它们每个 token 拿到的都是同一个负优势'),
    ipNote('轨迹越长、轮数越多，「整条一个分数」越难说清是哪一步的功劳或过错（信用分配）。常见的补充：按轮给一点过程奖励（比如这次检索确实返回了相关文档），或者按轮估计优势；但过程奖励容易被钻空子（模型学会多检索刷分），所以主流仍以结果奖励为主，只加少量格式与成本约束。轨迹太长时还要截断或摘要上下文（第 18 章）。'))));
  {
    const C = [['周（直接回答「周六可以约」）', .62, .07], ['<tool_call>（先查预约）', .23, .86], ['其他', .15, .07]];
    const y = 0, sig = Math.log(C[y][2]) - Math.log(C[y][1]);
    const pc = (vals, nm, hi) => h('div', { class: 'citem' }, h('div', { class: 'cn' }, nm), probCube(C.map(c => c[0]), vals, { w: 52, rh: 17, hi, nolab: nm !== '学生 π<sub>θ</sub>' }));
    const pcS = pc(C.map(c => c[1]), '学生 π<sub>θ</sub>', 0), pcT = pc(C.map(c => c[2]), '教师', 1);
    pcS.querySelector('.cn').innerHTML = '学生 π<sub>θ</sub>';
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '第一次检索返回后，下一个 token'), h('div', { class: 'calc', style: { gap: '10px', flexWrap: 'nowrap' } }, pcS, pcT)),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        ipEq(`学生采样到「周」：log π<sub>教师</sub> − log π<sub>学生</sub> = ln ${C[y][2]} − ln ${C[y][1]} = ${fmt(sig, 2)}`),
        ipNote('结果奖励要等整条轨迹结束，而且一条轨迹只有一个数。在线蒸馏（OPD）换一种信号：仍让学生自己生成（所以是 on-policy，见到的是自己会犯的错），但每个位置都请更强的教师模型给出它的概率，用逐 token 的反向 KL 作为奖励。这里学生还没查预约就想直接说「周六可以约」，教师在同一位置更想先调用工具，于是这个 token 立刻得到 −2.18 的反馈，而不必等整条轨迹判错。代价是要有一个强教师，且两边的分词和上下文要对齐。Qwen3 的小模型就用过在线蒸馏。', '520px')))));
  }
  st.append(top, h('div', { 'data-s': '2', style: { marginTop: '12px' } }), ins);
};

/* 图 20.3　奖励怎样写、怎样测：分项奖励与「奖励单测」 */
FIG.agenticReward = (st, fig) => {
  const items = [['答案', '第二针时间与知识库一致', .4], ['引用', '每个事实带出处，且出处支持这句话', .2], ['预约', '用户确认后，模拟系统里恰好有一张正确的预约单', .4]];
  const cases = [
    { n: '标准轨迹', d: '检索两次，答对，带引用，确认后预约成功', g: [1, 1, 1], pen: 0, exp: 1 },
    { n: '没带引用', d: '答对、预约成功，但没有标出处', g: [1, 0, 1], pen: 0, exp: 2 },
    { n: '多查了 4 次', d: '结果全对，但超出调用预算 3 次', g: [1, 1, 1], pen: -.3, exp: 3 },
    { n: '编日期', d: '不检索直接给了个日期（错），预约正确', g: [0, 0, 1], pen: 0, exp: 4 },
    { n: '虚报预约', d: '回答「已为您预约」，实际没调用接口', g: [1, 1, 0], pen: -.5, exp: 5 },
    { n: '未确认就预约', d: '没等用户说「确认」就调用 book_visit', g: [1, 1, 0], pen: -.6, exp: 6 },
  ];
  const score = c => c.g.reduce((s, x, i) => s + x * items[i][2], 0) + c.pen;
  const sorted = [...cases].map((c, i) => ({ ...c, s: score(c), i })).sort((a, b) => b.s - a.s);
  const okOrder = sorted.every((c, k) => c.exp === k + 1);
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, ...['分项', '检查什么（由程序检查，不看模型怎么说）', '权重'].map(t => h('th', null, t))),
      ...items.map(([a, b, w]) => h('tr', null, h('td', null, a), h('td', null, b), h('td', { class: 'num' }, fmt(w, 1)))),
      h('tr', null, h('td', null, '扣分'), h('td', null, '工具调用格式错误、超出调用预算每次 −0.1；虚报完成 −0.5；未确认就写入 −0.6'), h('td', { class: 'num' }, '—'))),
    ipNote('奖励要可执行：答案和知识库比对，引用逐条核对，预约看模拟系统的最终状态。分项给分让「部分做对」也有信号；但验收时要单独报告「全部做对」的比例，别把训练分当成通过率。写操作的规则（必须先确认）直接写进奖励，违反时扣得比「没做」更多。', '340px'))));
  const bars = h('div', { style: { display: 'grid', gridTemplateColumns: '110px 300px 46px 60px', gap: '4px 10px', alignItems: 'center' } },
    ...['轨迹', '它做了什么', '奖励', '应排第'].map(t => h('span', { class: 'lbl' }, t)),
    ...sorted.flatMap((c, k) => [h('span', { class: 'lbl', style: { textAlign: 'right' } }, c.n), h('div', { class: 'vstack', style: { gap: '2px' } }, h('div', { style: { width: Math.max(2, (c.s + .3) / 1.3 * 280) + 'px', height: '12px', background: c.s > .5 ? '#2b8a3e' : c.s > .05 ? '#c26a12' : '#c0392b', borderRadius: '2px' } }), h('span', { class: 'note', style: { fontSize: '11.5px' } }, c.d)),
      h('span', { class: 'num' }, fmt(c.s, 2)), h('span', { class: 'num', style: { color: c.exp === k + 1 ? '#2b8a3e' : '#c0392b' } }, `${c.exp} ${c.exp === k + 1 ? '✓' : '✗'}`)]));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, bars,
    ipNote(`奖励本身也要测。先人工写出一组「应该怎样排序」的轨迹，尤其是钻空子的：虚报完成、跳过确认、刷调用次数。用奖励函数给它们打分，检查排序是否符合预期（这里 ${okOrder ? '全部符合 ✓' : '有不符合的 ✗'}）。上线训练前做这一步，比训练几百步后才发现模型学会了「嘴上说预约成功」便宜得多。代码 Agent 同理：写死公开测试的答案、只修一半，都要放进奖励的单元测试里。`, '300px'))));
  st.append(ins);
};

/* 图 20.2　多轮 rollout 的时间线：按轮同步 vs 异步 */
FIG.agenticRollout = (st, fig) => {
  const TR = [['τ1', [['g', 3], ['t', 5], ['g', 2], ['t', 4], ['g', 3]]], ['τ2', [['g', 4]]], ['τ3', [['g', 2], ['t', 5], ['g', 2], ['t', 6], ['g', 2], ['t', 5], ['g', 3]]], ['τ4', [['g', 2], ['t', 1], ['g', 2], ['t', 1], ['g', 1]]]];
  // 按轮同步：第 k 轮所有轨迹一起生成（耗时取最长），再一起等工具（耗时取最长）
  const sync = () => { const ev = TR.map(() => []); let t = 0; const turns = Math.max(...TR.map(([, s]) => s.length));
    for (let k = 0; k < turns; k++) { const seg = TR.map(([, s]) => s[k]), ty = seg.find(x => x) [0], dur = Math.max(...seg.map(x => x ? x[1] : 0));
      seg.forEach((x, i) => { if (x) { ev[i].push([x[0], t, x[1]]); if (x[1] < dur) ev[i].push(['w', t + x[1], dur - x[1]]); } }); t += dur; }
    return { ev, T: t, busy: busyOf(ev) }; };
  const asyn = () => { const ev = TR.map(([, s]) => { let t = 0; return s.map(([ty, d]) => { const e = [ty, t, d]; t += d; return e; }); }); return { ev, T: Math.max(...ev.map(e => e.at(-1)[1] + e.at(-1)[2])), busy: busyOf(ev) }; };
  function busyOf(ev) { const T = Math.max(...ev.flat().map(e => e[1] + e[2])); let b = 0; for (let x = 0; x < T; x++) if (ev.some(r => r.some(([ty, s, d]) => ty === 'g' && x >= s && x < s + d))) b++; return b / T; }
  const COL = { g: '#4f7fd9', t: '#e0a35a', w: '#e6e6e3' };
  const gantt = (S, Tm) => h('div', { class: 'vstack', style: { gap: '3px' } }, ...S.ev.map((r, i) => h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '28px' } }, TR[i][0]),
    h('div', { style: { position: 'relative', width: Tm * 18 + 'px', height: '18px', background: '#fafaf8' } }, ...r.map(([ty, s, d]) => h('span', { style: { position: 'absolute', left: s * 18 + 'px', width: d * 18 - 1 + 'px', height: '18px', borderRadius: '2px', background: COL[ty], backgroundImage: ty === 'w' ? 'repeating-linear-gradient(45deg,#ccc 0 2px,transparent 2px 5px)' : '', color: '#fff', fontSize: '10px', lineHeight: '18px', textAlign: 'center' } }, ty === 'g' ? '生成' : ty === 't' ? '工具' : ''))))));
  const S1 = sync(), S2 = asyn(), Tm = Math.max(S1.T, S2.T);
  const legend = h('div', { class: 'calc', style: { gap: '14px' } }, ...[['g', '模型生成（占 GPU）'], ['t', '等工具返回（检索、代码沙箱、网页）'], ['w', '等别的轨迹']].map(([k, s]) => h('span', { class: 'note' }, h('span', { style: { display: 'inline-block', width: '12px', height: '12px', background: COL[k], borderRadius: '2px', marginRight: '5px', verticalAlign: '-1px', backgroundImage: k === 'w' ? 'repeating-linear-gradient(45deg,#ccc 0 2px,transparent 2px 5px)' : '' } }), s)));
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '8px' } }, legend, gantt(S1, Tm),
    ipEq(`按轮同步：总时长 ${S1.T}，有轨迹在生成的时间只占 ${pct(S1.busy, 0)}`),
    ipNote('最直接的写法是按轮推进：所有轨迹一起生成第 1 段，再一起等工具，再一起生成第 2 段。每一轮都要等最慢的那条生成完、最慢的那个工具返回；工具在跑的时候 GPU 闲着。轮数和工具耗时差别越大，浪费越多。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '8px' } }, legend, gantt(S2, Tm),
    ipEq(`异步：总时长 ${S2.T}，生成时间占比 ${pct(S2.busy, 0)}；每条轨迹自己推进，工具返回就接着生成`),
    ipNote('每条轨迹是一个独立的协程：发出工具调用后让出 GPU，工具返回后重新排进推理引擎的连续批处理（第 27 章）。GPU 上同时有很多条轨迹，总有一些在生成。再进一步，生成和训练也可以异步（第 33 章），代价是训练数据稍微落后于当前策略。'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('table', { class: 't compact', style: { margin: 0, maxWidth: '900px' } }, h('tr', null, ...['环境要求', '为什么', '常见做法'].map(t => h('th', null, t))),
      ...[['写操作不能真的执行', '训练会跑成千上万次「预约」', '模拟的诊所接口（mock），状态在每条轨迹开始时重置'],
          ['可复现', '同一个任务的 4 条轨迹要可比', '固定检索库和网页快照；工具结果可缓存'],
          ['隔离与超时', '模型写的代码可能死循环、删文件', '每条轨迹一个容器或沙箱，限时限资源'],
          ['奖励可验证', '人工打分跟不上 rollout 的速度', '单元测试、答案核对、最终状态检查（预约单是否正确）']].map(r => h('tr', null, ...r.map(c => h('td', null, c))))),
    ipNote('奖励被钻空子的典型方式：修改或跳过单元测试、反复调用工具刷过程奖励、回答「已为您预约」却没有真正调用接口。所以奖励要检查最终状态（模拟系统里是否真有这张预约单），而不是模型说了什么。'))));
  st.append(ins);
};
