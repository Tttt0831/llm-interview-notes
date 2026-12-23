/* ===== 第 24 章　循环 Transformer：同一组层反复用 =====
   第 3 步的多跳查表是一次真实的注意力计算（权重手工设定）；第 4 步每个 token 的循环次数、第 5 步的训练设置为示意。 */
FIG.loopXf = (st, fig) => {
  const COL = ['#5b84b1', '#6f9a6a', '#b07a4f', '#8a6fb0', '#4f9a9a', '#b0607a', '#8f8f4f', '#5f7f9f'];
  const blk = (nm, sub, c, o = {}) => net(nm, sub, { kind: 'lin', nolink: true, attrs: { style: `--bd:${c};--bg:${c}1f;background:${c}1f;min-width:52px` + (o.st || '') } });
  const arr = () => h('span', { class: 'lab-arr', style: { margin: '0 2px' } }, '→');
  const io = (t, sub) => net(t, sub, { kind: 'emb', nolink: true });
  // 第 0 步：8 层各不相同
  const std = h('div', { class: 'lab-row', style: { flexWrap: 'nowrap', gap: '2px' } }, io('嵌入', '编号 → 向量'), arr(),
    ...COL.flatMap((c, i) => [blk('层 ' + (i + 1), 'θ<sub>' + (i + 1) + '</sub>', c), i < 7 ? arr() : null]), arr(), io('输出头', '向量 → 词表'));
  // 第 1 步起：前奏 1 层 + 循环块（2 层）× 3 + 尾声 1 层，展开后深度仍是 8
  const PC = '#7f8b97', RA = '#c26a12', RB = '#d99a3a', CC = '#6f8f6f';
  const rb = (k, s) => h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px', position: 'relative' } },
    at('2', null, h('span', { class: 'tag2', style: { margin: 0 } }, '＋ e')),
    h('div', { class: 'lab-row', style: { gap: '2px', padding: '3px', border: '1.5px dashed #c26a1288', borderRadius: '6px' } }, blk('R<sub>a</sub>', 'θ<sub>a</sub>', RA), arr(), blk('R<sub>b</sub>', 'θ<sub>b</sub>', RB)),
    h('span', { class: 'note', style: { fontSize: '11.5px' } }, `第 ${k} 次`));
  const loop = h('div', { class: 'lab-row', style: { flexWrap: 'nowrap', gap: '2px', alignItems: 'flex-end' } }, io('嵌入', '编号 → 向量'), arr(), blk('前奏 P', 'θ<sub>P</sub>', PC), arr(),
    rb(1), arr(), rb(2), arr(), rb(3), arr(), blk('尾声 C', 'θ<sub>C</sub>', CC), arr(), io('输出头', '向量 → 词表'));
  const cnt = (p, d, c) => h('div', { class: 'calc', style: { gap: '18px', marginTop: '8px' } },
    ...[['不同的层（参数）', p, '#8a2b1f'], ['展开后的深度', d, '#4f7fd9'], ['每个 token 的计算', c, '#c26a12']].map(([t, v, col]) => h('div', { class: 'vstack', style: { gap: '2px' } },
      h('span', { class: 'lbl' }, t + '：' + v + ' 份'), h('div', { style: { display: 'flex', gap: '2px' } }, ...Array.from({ length: 8 }, (_, i) => h('i', { style: { width: '14px', height: '10px', borderRadius: '2px', background: i < v ? col : '#eee' } }))))));
  const top = h('div', { class: 'gstack' }, at('0-0', null, std, cnt(8, 8, 8)), at('1', null, loop, cnt(4, 8, 8)));

  /* 第 3 步：多跳查表。实体用独热向量，每条事实「孩子 → 父亲」是一行键 / 值；循环块里的注意力用当前状态当查询。 */
  const ENT = ['小明', '大明', '老明', '太明', '小红', '红父', '红祖'], NE = ENT.length, oh = i => ENT.map((_, j) => +(i === j));
  const FACT = [[0, 1], [1, 2], [2, 3], [3, 3], [4, 5], [5, 6]], BETA = 6;   // 太明 → 太明：到头了停在原地
  const K = FACT.map(f => oh(f[0])), V = FACT.map(f => oh(f[1]));
  const states = [oh(0)], W = [];
  for (let r = 0; r < 6; r++) { const q = states[r], sc = K.map(k => BETA * k.reduce((a, x, j) => a + x * q[j], 0)), p = RL.sm(sc); W.push({ sc, p }); states.push(ENT.map((_, j) => p.reduce((a, w, i) => a + w * V[i][j], 0))); }
  const facts = h('div', { class: 'vstack', style: { gap: '2px' } }, h('span', { class: 'lbl' }, '事实表（键 → 值）'),
    ...FACT.map(([a, b], i) => h('span', { class: 'num', style: { fontSize: '12.5px', color: i === 3 ? 'var(--dim)' : 'var(--ink)' } }, `${ENT[a]} 的父亲是 ${ENT[b]}` + (i === 3 ? '（到头，停在原地）' : ''))));
  const one = h('div', { class: 'vstack', style: { gap: '3px' } }, h('span', { class: 'lbl' }, '第 1 次循环：查询 = 「小明」'),
    h('div', { style: { display: 'grid', gridTemplateColumns: 'auto 46px 56px', gap: '2px 8px', fontSize: '12px', alignItems: 'center' } },
      h('span', { class: 'note' }, '键'), h('span', { class: 'note' }, '分数'), h('span', { class: 'note' }, '权重'),
      ...FACT.flatMap(([a], i) => [h('span', null, ENT[a]), h('span', { class: 'num' }, fmt(W[0].sc[i], 0)), h('span', { class: 'num', style: { fontWeight: W[0].p[i] > .5 ? 700 : 400, color: W[0].p[i] > .5 ? 'var(--accent)' : '' } }, pct(W[0].p[i], 1))])),
    ipNote(`分数 = ${BETA} × (查询 · 键)。命中的那行权重 e<sup>6</sup> / (e<sup>6</sup> + 5) = 98.8%，输出 ≈ 值「大明」。`, '260px'));
  const colOf = (s, i) => h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px' } }, h('span', { class: 'note', style: { fontSize: '11.5px' } }, i ? `循环 ${i} 次后` : '输入'),
    probCube(ENT, s, { w: 50, rh: 14, nolab: i > 0, hi: s.indexOf(Math.max(...s)) }));
  const QS = ['父亲', '祖父', '曾祖父', '曾祖父', '曾祖父'];
  const ans = h('div', { class: 'vstack', style: { gap: '4px', minWidth: '220px' } });
  const pickR = r => { const s = states[r], top = s.indexOf(Math.max(...s)), ok = top === 3;
    ans.innerHTML = ''; ans.append(h('span', { class: 'lbl' }, `循环 ${r} 次，读出：${ENT[top]}（${pct(s[top], 1)}）`),
      h('span', { class: 'note', html: ok ? (r === 3 ? '问「小明的曾祖父」要走 3 跳：正好 3 次循环答对。' : `多循环的 ${r - 3} 次停在「太明」不动（不动点），答案不变。`) : `只走了 ${r} 跳，读出的是小明的${QS[r - 1]}，<b style="color:#c0392b">答错</b>。` }));
    cols.querySelectorAll('.lc').forEach((e, i) => e.style.opacity = i <= r ? 1 : .25); };
  const cols = h('div', { class: 'lab-row', style: { alignItems: 'flex-end', gap: '6px' } }, ...states.slice(0, 6).map((s, i) => h('div', { class: 'lc' }, colOf(s, i))));
  const hop = h('div', { class: 'vstack', style: { gap: '8px' } },
    h('div', { class: 'calc', style: { gap: '22px', alignItems: 'flex-start', flexWrap: 'nowrap' } }, facts, one, h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '问：小明的曾祖父是谁？推理时循环几次：'), seg(['1', '2', '3', '4', '5'].map(x => x + ' 次'), i => pickR(i + 1), 2), ans)),
    h('div', { class: 'calc', style: { gap: '10px', alignItems: 'flex-end' } }, cols, ipNote('每次循环用同一组权重查一次表：状态从小明走到大明、老明、太明。层数固定的模型能走的跳数被层数锁死；循环模型在推理时多转几圈就能多走几跳，不增加参数。', '330px')));
  pickR(3);

  /* 第 4 步：每个 token 循环不同次数（示意） */
  const TK = ['一', '只', '小', '猫', '的', '叫', '声', '是'], DEP = [1, 1, 2, 3, 1, 2, 2, 3];
  const grid = h('div', { style: { display: 'grid', gridTemplateColumns: `64px repeat(${TK.length}, 34px)`, gap: '3px', alignItems: 'center' } },
    h('span'), ...TK.map(t => h('span', { class: 'tok', style: { minWidth: '30px', height: '24px', fontSize: '13px', padding: 0 } }, t)),
    ...[1, 2, 3].flatMap(d => [h('span', { class: 'lbl', style: { textAlign: 'right' } }, `第 ${d} 次`), ...DEP.map(n => h('span', { style: { height: '22px', borderRadius: '3px', background: n >= d ? '#c26a12' : '#f1efe9', opacity: n >= d ? .35 + .2 * d : 1 } }))]));
  const kvAll = TK.length * 3, kvMor = DEP.reduce((a, b) => a + b, 0);
  const adapt = h('div', { class: 'calc', style: { gap: '26px', alignItems: 'flex-start' } }, h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '路由器决定每个 token 循环几次（深色 = 这一次还在算）'), grid),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '420px' } },
      barRows([{ t: '固定循环 3 次', v: kvAll }, { t: '按 token 分配', v: kvMor, hi: true }], { lw: 96, bw: 180, f: v => v + ' 份 KV' }),
      ipNote(`每一次循环都有自己的 K、V。固定循环 3 次要存 ${TK.length} × 3 = ${kvAll} 份；MoR 只为还在算的 token 存，第 d 次循环里的注意力也只在这些 token 之间做，共 ${kvMor} 份，计算同样减少。「的」「一」这类容易的 token 早早退出，「猫」「是」多转几圈。`, '420px')));

  /* 第 5 步：训练时随机循环次数 + 截断反传（示意：本批抽到 r = 10，只对最后 4 次反传） */
  const RR = 10, KB = 4;
  const unroll = h('div', { class: 'lab-row', style: { gap: '3px', flexWrap: 'nowrap' } }, blk('P', '', PC), arr(),
    ...Array.from({ length: RR }, (_, i) => { const g = i >= RR - KB; return h('div', { class: 'vstack', style: { alignItems: 'center', gap: '1px' } },
      h('div', { style: { width: '30px', height: '30px', borderRadius: '5px', border: `1.5px ${g ? 'solid' : 'dashed'} ${g ? RA : '#bbb'}`, background: g ? '#c26a1233' : '#f4f4f2', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '11px', color: g ? 'var(--ink)' : '#999' } }, 'R'),
      h('span', { style: { fontSize: '10.5px', color: g ? '#c0392b' : '#aaa' } }, g ? '← 梯度' : '不存激活')); }), arr(), blk('C', '', CC));
  const train = h('div', { class: 'vstack', style: { gap: '8px' } }, unroll,
    h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } },
      ipNote(`每个批次随机抽循环次数 r（Huginn 从均值 32 的分布里抽），模型因此学会「转几圈都能给出合理输出」，推理时才能按需加圈。展开 r 次反传要存 r 份激活，所以只对最后 k 次反传（Huginn 取 k = 8），前面的循环在 no_grad 下跑（图中 r = 10、k = 4）：显存与 r 无关，梯度仍通过尾声 C 和最后几次循环流回共享的 θ<sub>a</sub>、θ<sub>b</sub>。`, '520px'),
      ipNote('初始状态 s<sub>0</sub> 取随机噪声、每次循环都注入 e：模型学到的是一个从任意起点都收敛到答案的迭代映射，这也是多转几圈不会跑偏的原因。', '330px')));

  st.append(top, h('div', { class: 'gstack', style: { marginTop: '14px' } }, at('3-3', null, hop), at('4-4', null, adapt), at('5-5', null, train),
    at('0-0', null, ipNote('标准 Transformer：8 层各有一套参数 θ<sub>1</sub> … θ<sub>8</sub>，一个 token 依次经过 8 层。', '700px')),
    at('1-1', null, ipNote('中间 6 层换成同一个 2 层块，循环 3 次：展开后仍是 8 层深、每个 token 的计算量不变，但不同的参数只剩 4 份。循环省的是参数（显存、存储），不省计算。', '760px')),
    at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } }, ipEq('s<sub>0</sub> ~ 噪声，　s<sub>i</sub> = R( A·[s<sub>i−1</sub> ; e] )，　i = 1 … r，　输出 = C(s<sub>r</sub>)'),
      ipNote('e 是前奏 P 的输出。每次循环把 e 和上一轮状态拼起来，经线性层 A 降回原宽度再进 R。不注入时，转几圈之后输入的信息就被冲淡；注入后 R 更像在「反复读题、修正答案」。', '760px')))));
};
