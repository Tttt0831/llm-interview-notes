/* 图 1.1　「一只小猫的叫声是“」→「喵」
   张量画成立方体，网络画成模块；左边的词和编号与每个立方体正面的行对齐（第 i 行就是第 i 个 token），
   正面贴的是这几行的真实取值。后面的步骤只往右、往下加，不会拿掉前面的内容。 */
FIG.llmFlow = (st, fig) => {
  let v = 'cat';
  const head = h('div', { class: 'fhead' });
  const body = h('div');
  st.append(head, body);
  head.append(seg(['一只小猫', '一只小狗'], i => { v = i ? 'dog' : 'cat'; render(); fig.go(fig.k); }),
    h('span', { class: 'note' }, '切换句子，每个立方体的贴图和每个数都会换成另一句的真实计算结果'));
  const RH = 22, PT = 12, PB = 16;                 // 行高、立方体上下留白（词列照此对齐）

  function render() {
    body.innerHTML = '';
    const n = ND('llm.' + v), L = n.n, last = L - 1, sj = n.subj, P = 'llm.' + v + '.';
    const subjTok = n.toks[sj], FH = L * RH;
    const band = r => [r / L, (r + 1) / L];
    const tex = (k, maxC) => { const t = T(P + k); return texURL(t.a, L, t.sh[1], { maxC, scale: t.ds }); };
    const it = (s, f, name, o, note) => cubeItem(name, Object.assign({ hgt: FH, d: 10, padT: PT, padB: PB }, o), note, { 'data-s': s, ...(f != null ? { 'data-f': f } : {}) });
    const lk = (s, name, sub, o = {}) => link(name, sub, Object.assign({ attrs: { 'data-s': s } }, o));

    body.append(h('div', { class: 'sent', style: { marginBottom: '10px' } }, '输入：「' + n.toks.join('') + '」　下一个字：',
      h('span', { class: 'ask' }, h('span', { 'data-s': 8 }, n.top[0].t), h('span', { 'data-s': '0-7', style: { color: 'var(--dim)' } }, '？'))));

    // ---------- 第一行：词 → 编号 → 词向量 → 20 层 → q、k、v ----------
    const tokcol = h('div', { class: 'tokcol', style: { '--rh': RH + 'px', paddingTop: PT + 'px', paddingBottom: PB + 'px' } });
    n.toks.forEach((t, i) => tokcol.append(h('div', { class: 'tr' }, h('span', { 'data-s': 0, 'data-f': i === sj ? '5,6,7' : i === last ? '4' : null }, tokEl(t)),
      h('span', { class: 'id', 'data-s': 1 }, n.ids[i]))));
    const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', alignItems: 'center', gap: '0' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '词 · 编号'), tokcol),
      lk(2, '嵌入表 E', '151936×2048', { kind: 'emb' }),
      it(2, '2', '词向量 x', { w: 66, tex: tex('x', 96), mark: band(sj), dims: { w: '2048' } }),
      lk(3, '第 0–19 层', 'Transformer', { kind: 'llm', stack: true }),
      it(3, '3', '第 20 层输入 h', { w: 66, tex: tex('hin', 96), mark: band(last), dims: { w: '2048' } }),
      lk(4, 'W<sub>Q</sub>  W<sub>K</sub>  W<sub>V</sub>', '第 13 头 · 2048→128', { kind: 'lin' }),
      h('div', { class: 'cflow', 'data-s': 4, 'data-f': '4', style: { flexWrap: 'nowrap', gap: '4px' } },
        cubeItem('<span class="lbl q">q</span>', { w: 30, hgt: FH, d: 10, padT: PT, padB: PB, tex: tex('q', 64), mark: band(last), fill: 'var(--q)', dims: { w: '128' } }),
        cubeItem('<span class="lbl k">k</span>', { w: 30, hgt: FH, d: 10, padT: PT, padB: PB, tex: tex('k', 64), mark: band(sj), fill: 'var(--k)', dims: { w: '128' } }),
        cubeItem('<span class="lbl v">v</span>', { w: 30, hgt: FH, d: 10, padT: PT, padB: PB, tex: tex('v', 64), mark: band(sj), fill: 'var(--v)', dims: { w: '128' } })));

    // ---------- 第二行：「“」这一行的查询：打分 → softmax → 加权求和 → 输出 ----------
    const vcol = (s, f, title, cellFn) => {
      const c = h('div', { class: 'vcol', style: { '--rh': RH + 'px' } });
      n.toks.forEach((t, i) => c.append(h('div', { class: 'vr' + (i === sj ? ' on' : '') }, h('span', { class: 't' }, tokText(t)), ...cellFn(i))));
      return h('div', { class: 'citem', 'data-s': s, 'data-f': f }, h('div', { class: 'cn', html: title }), c);
    };
    const zc = T(P + 'z');
    const rowB = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', alignItems: 'center', gap: '0', marginTop: '6px' } },
      h('div', { class: 'lbl', 'data-s': 5, style: { width: '64px', flex: 'none', lineHeight: 1.4, whiteSpace: 'normal' } }, '只看「“」这一行的查询'),
      lk(5, '打分', 'q·k<sub>j</sub> / √128', { kind: 'attn' }),
      vcol(5, '5', '分数 s<sub>j</sub>', i => [h('span', null, fmt(n.scores[i], 2))]),
      lk(6, 'softmax', '', { kind: 'op' }),
      vcol(6, '6', '权重 α<sub>j</sub>', i => [h('span', { class: 'wbar', style: { display: 'inline-block', height: '9px', width: Math.max(1, n.w[i] * 56) + 'px', background: i === sj ? 'var(--accent)' : '#c9b8b2' } }),
        h('span', null, n.w[i] < .001 ? '<0.1%' : pct(n.w[i]))]),
      lk(7, 'Σ α<sub>j</sub> v<sub>j</sub>', '', { kind: 'op' }),
      h('div', { class: 'citem', 'data-s': 7, 'data-f': '7' }, h('div', { class: 'cn' }, 'z「“」'), vslab(zc.a.subarray(last * 128, L * 128), { w: 60, scale: zc.ds, dimw: '128' })),
      lk(8, 'W<sub>O</sub> → 第 21–27 层 → 输出头', '', { kind: 'llm', stack: true }),
      h('div', { class: 'citem', 'data-s': 8, 'data-f': '8' }, h('div', { class: 'cn' }, '下一个字'),
        h('span', { style: { font: '700 28px var(--serif)', color: 'var(--accent)', lineHeight: 1.2 } }, n.top[0].t), h('span', { class: 'num' }, pct(n.top[0].p))));
    body.append(rowA, rowB);

    // ---------- 下方：当前这一步的完整计算 ----------
    const ins = h('div', { class: 'insets' });
    const box = (k, ...kids) => at(`${k}-${k}`, null, h('div', { class: 'cflow', style: { flexWrap: 'nowrap', alignItems: 'center', gap: '6px' } }, ...kids));
    const note = (t, w = 260) => h('div', { class: 'note', style: { maxWidth: w + 'px', marginLeft: '12px' }, html: t });
    const vec = (key, r, o = {}) => { const t = T(P + key); return vslab(t.a.subarray(r * t.sh[1], (r + 1) * t.sh[1]), Object.assign({ scale: t.ds }, o)); };
    const named = (name, el, sub) => h('div', { class: 'citem' }, h('div', { class: 'cn', html: name }), el, sub ? h('div', { class: 'cnote', html: sub }) : null);
    // 2 查表
    ins.append(box(2,
      named('嵌入表 E', cube({ w: 56, hgt: 110, d: 10, fill: '#dfe6f1', ticks: n.ids.map((id, i) => [id / 151936, i === sj ? 'var(--track)' : 'var(--text)']), dims: { h: '151936', w: '2048' } })),
      link(`取第 ${n.ids[sj]} 行`, '按行读取，不做计算', { kind: 'op' }),
      named(`x「${subjTok}」`, vec('x', sj, { w: 130 }), `[${n.xhead[sj].slice(0, 3).map(a => fmt(a, 3)).join(', ')}, …] 共 2048 个数`),
      note('7 个编号在 15 万行里各取一行（左图横线）。2048 个数一开始是随机的，训练让意思相近的词取到相近的行。')));
    // 3 逐层更新
    ins.append(box(3,
      named('x「“」', vec('x', last), `‖x‖ = ${fmt(vecNorm(row(P + 'x', last)), 2)}`),
      link('第 0 … 19 层', 'h ← h + 注意力(h) + MLP(h)', { kind: 'llm', stack: true }),
      named('h<sup>20</sup>「“」', vec('hin', last), `‖h‖ = ${fmt(vecNorm(row(P + 'hin', last)), 1)}`),
      note('每层都在原向量上「加」一点新信息（残差），7 行同时更新。到第 20 层，「“」这一行里已经混进了前文的信息，长度也从 1.6 涨到了 551。', 300)));
    // 4 q、k、v
    const qkv = (lab, cls, r, W, dst) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
      h('span', { class: 'lab', style: { width: '74px' } }, lab), vec('hin', r, { w: 80 }), link('RMSNorm', '', { kind: 'norm' }), net(W, '2048×128', { kind: 'lin' }), car(),
      named(`<span class="lbl ${cls}">${dst}</span>`, vec(cls, r, { w: 60 })));
    ins.append(at('4-4', null, h('div', { class: 'calc', style: { alignItems: 'center', gap: '16px' } },
      h('div', { class: 'vstack', style: { gap: '2px' } }, qkv('「“」查询', 'q', last, 'W<sub>Q</sub>', 'q「“」'), qkv(`「${subjTok}」键`, 'k', sj, 'W<sub>K</sub>', `k「${subjTok}」`), qkv(`「${subjTok}」值`, 'v', sj, 'W<sub>V</sub>', `v「${subjTok}」`)),
      note('每一行都乘同一组 W 得到自己的 q、k、v。图里的 q、k 还已经过 QK-Norm 和旋转位置编码 RoPE（第 2 章）。', 240))));
    // 5 打分
    ins.append(box(5,
      named('<span class="lbl q">q「“」</span>', vec('q', last, { w: 90 })), h('span', { class: 'op' }, '⊙'),
      named(`<span class="lbl k">k「${subjTok}」</span>`, vec('k', sj, { w: 90 })), h('span', { class: 'op' }, '='),
      named('逐位相乘', vec('prod', sj, { w: 90 })),
      link('Σ', '128 个乘积求和', { kind: 'op' }),
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'big-eq' }, `= ${fmt(n.sum, 2)}`), h('span', { class: 'big-eq' }, `÷ √128 = ${fmt(n.sum, 2)} ÷ 11.31 = ${fmt(n.scores[sj], 2)}`)),
      note(`两个向量同号的维度越多、数值越大，点积越大。对 ${L} 行各算一次，得到上面整列分数。`, 200)));
    // 6 softmax：完整 L×L 权重矩阵，上三角被因果掩码挡住
    const wm = h('div', { style: { display: 'grid', gridTemplateColumns: `40px repeat(${L}, 24px)`, gap: '2px', fontSize: '11px' } });
    wm.append(h('span'), ...n.toks.map(t => h('span', { style: { textAlign: 'center', color: 'var(--sub)' } }, tokText(t))));
    n.wfull.forEach((r, i) => {
      wm.append(h('span', { style: { textAlign: 'right', paddingRight: '4px', color: 'var(--sub)' } }, tokText(n.toks[i])));
      r.forEach((a, j) => wm.append(h('span', { title: j > i ? '被因果掩码挡住' : pct(a), style: { height: '16px', borderRadius: '2px', background: j > i ? 'repeating-linear-gradient(45deg,#eee 0 3px,#fff 3px 6px)' : css(seqc(a)), outline: i === last && j === sj ? '2px solid var(--track)' : '' } })));
    });
    ins.append(at('6-6', null, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px' } },
      h('div', { class: 'vstack' }, h('span', { class: 'big-eq' }, `α「${subjTok}」 = e^${fmt(n.scores[sj], 2)} ÷ Σⱼ e^sⱼ = ${pct(n.w[sj])}`),
        h('span', { class: 'note', style: { maxWidth: '380px' } }, `softmax 把分数变成加起来等于 1 的权重。分数差 ${fmt(n.scores[sj] - n.scores[0], 1)}，权重就差 e^${fmt(n.scores[sj] - n.scores[0], 1)} ≈ ${Math.round(Math.exp(n.scores[sj] - n.scores[0]))} 倍。`)),
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '第 13 头的完整权重矩阵（每行是一个查询位置）'), wm,
        h('span', { class: 'note' }, '斜线格是「未来」的位置：因果掩码把分数设成 −∞，权重恰好为 0。')))));
    // 7 加权求和
    const vt = T(P + 'v'), zs = h('div', { class: 'vstack', style: { gap: '0' } });
    for (let j = 0; j < L; j++) {
      const vj = vt.a.subarray(j * 128, (j + 1) * 128), a = n.w[j];
      zs.append(h('div', { class: 'calc', style: { gap: '6px' } }, h('span', { class: 'num', style: { width: '52px', textAlign: 'right', fontSize: '12px' } }, fmt(a, 3) + ' ×'),
        vslab(vj.map(x => x * a), { w: 70, hgt: 10, d: 6, scale: vt.ds, dimw: ' ', cube: { padB: 2 } }), h('span', { class: 'note', style: { fontSize: '12px' } }, `v「${tokText(n.toks[j])}」`)));
    }
    ins.append(box(7, zs, link('Σ', '7 行相加', { kind: 'op' }),
      named('z「“」', vslab(zc.a.subarray(last * 128, L * 128), { w: 90, scale: zc.ds, dimw: '128' })),
      note(`权重几乎全给了「${subjTok}」，所以 z 和 v「${subjTok}」几乎一样：这一头把「${subjTok}」的信息搬到了最后一个位置。`, 260)));
    // 8 输出
    const other = n.top.find(d => d.extra);
    ins.append(at('8-8', null, h('div', { class: 'vstack', style: { gap: '10px' } },
      h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
        named('16 个头的 z', cube({ w: 30, hgt: 18, d: 14, slices: 16, hi: 13, fill: '#b5654f', dims: { w: '128', d: '16' } })),
        link('拼接 · W<sub>O</sub>', '2048×2048', { kind: 'lin' }), link('+ 残差 · MLP', '', { kind: 'mlp' }),
        link('第 21–27 层', '', { kind: 'llm', stack: true }),
        named('h<sup>28</sup>「“」', cube({ w: 90, hgt: 16, d: 10, fill: '#93a5b8', dims: { w: '2048' } })),
        link('× E<sup>T</sup>', '2048×151936', { kind: 'emb' }),
        named('151,936 个分数', cube({ w: 120, hgt: 14, d: 8, fill: '#cfd6de', dims: { w: '151936' } })),
        link('softmax', '', { kind: 'op' })),
      h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px' } },
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '下一个字的概率（前 6 名）'), pbars(n.top, 6)),
        h('div', { class: 'note', style: { maxWidth: '420px' } }, `输出层直接复用输入时的嵌入表 E（tie_word_embeddings）：和哪个词的向量点积大，就倾向输出哪个词。「${other.t}」只有 ${pct(other.p, 2)}。`)))));
    body.append(ins);
  }
  render();
  return {
    fill(el) {
      const n = ND('llm.' + v), sj = n.subj;
      const val = { subj: n.toks[sj], score: fmt(n.scores[sj], 2), sum: fmt(n.sum, 2), w: pct(n.w[sj]), top: n.top[0].t, ptop: pct(n.top[0].p), w0: pct(n.w[0]), L: n.n };
      for (const e of el.querySelectorAll('[data-v]')) if (val[e.dataset.v] != null) e.textContent = val[e.dataset.v];
    }
  };
};
