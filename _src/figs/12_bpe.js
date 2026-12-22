/* 图 1.2　BPE：在一个小语料上逐步合并最常见的相邻对，再用学到的合并表切新句子。
   合并过程在浏览器里实时计算；真实分词结果与 ID 取自 Qwen3-VL-2B 的分词器。 */
FIG.bpe = (st, fig) => {
  const corpus = [['一只小狗', 6], ['小狗叫', 4], ['叫声', 5], ['一只', 3], ['小猫', 3], ['的叫声', 4], ['是', 3]];
  const NM = 5;
  // 逐步合并：每一步记录 (相邻对计数, 选中的对, 合并后的切分)
  const steps = []; let segs = corpus.map(([w, c]) => ({ s: [...w], c })); const merges = [];
  const countPairs = S => { const m = new Map(); S.forEach(({ s, c }) => { for (let i = 0; i + 1 < s.length; i++) { const k = s[i] + '\u0001' + s[i + 1]; m.set(k, (m.get(k) || 0) + c); } }); return [...m.entries()]; };
  steps.push({ segs: segs.map(x => ({ s: [...x.s], c: x.c })), pairs: countPairs(segs), pick: null });
  for (let t = 0; t < NM; t++) {
    const pairs = countPairs(segs); let best = pairs[0]; for (const p of pairs) if (p[1] > best[1]) best = p;
    const [a, b] = best[0].split('\u0001'); merges.push([a, b]);
    segs = segs.map(({ s, c }) => { const o = []; for (let i = 0; i < s.length; i++) { if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { o.push(a + b); i++; } else o.push(s[i]); } return { s: o, c }; });
    steps.push({ segs: segs.map(x => ({ s: [...x.s], c: x.c })), pairs: countPairs(segs), pick: best, prevPairs: pairs });
  }
  const apply = (w, m) => { let s = [...w]; for (const [a, b] of m) { const o = []; for (let i = 0; i < s.length; i++) { if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { o.push(a + b); i++; } else o.push(s[i]); } s = o; } return s; };
  const chip = (t, o = {}) => h('span', { class: 'tok', style: Object.assign({ fontSize: '13px', height: '24px', minWidth: '22px', padding: '0 6px', background: o.bg || 'var(--text-bg)', outline: o.hi ? '2px solid var(--track)' : '' }) }, t);
  const segView = (S, hi) => h('div', { style: { display: 'grid', gridTemplateColumns: 'auto auto', gap: '4px 10px', alignItems: 'center' } },
    ...S.flatMap(({ s, c }) => [h('div', { class: 'calc', style: { gap: '3px', flexWrap: 'nowrap' } }, ...s.map(t => chip(t, { hi: hi && t === hi, bg: t.length > 1 ? '#e4ecf7' : null }))), h('span', { class: 'num', style: { fontSize: '12px', color: 'var(--dim)' } }, `× ${c}`)]));
  const pairView = (P, pick) => { const top = [...P].sort((x, y) => y[1] - x[1]).slice(0, 7);
    return h('div', { style: { display: 'grid', gridTemplateColumns: 'auto auto', gap: '3px 10px', alignItems: 'center' } },
      ...top.flatMap(([k, c]) => { const [a, b] = k.split('\u0001'), on = pick && pick[0] === k; return [h('span', { class: 'num', style: { fontSize: '13px', fontWeight: on ? 700 : 400, color: on ? 'var(--track)' : '' } }, `${a} + ${b}`), h('span', { class: 'num', style: { fontSize: '12.5px', fontWeight: on ? 700 : 400, color: on ? 'var(--track)' : '' } }, c)]; })); };
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  const col = (lab, el) => h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, lab), el);
  const C = ND('llm.cat'), realT = C.toks, realId = C.ids;
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    col('训练语料（短语 × 出现次数），先拆成单字', segView(steps[0].segs)),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
      ipEq('起点词表 = 所有单字：一 只 小 狗 叫 声 猫 的 是'),
      ipNote('BPE（字节对编码）从最小的单位出发，反复把「最常一起出现的两个单位」合成一个新单位，直到词表达到预定大小。真实的 Qwen 分词器从 UTF-8 字节出发（「猫」= 3 个字节 E7 8C AB），所以任何文字都能切，不会出现词表外的字；这里为了好读，从单字出发。', '520px')))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    col('数相邻对（按次数加权）', pairView(steps[1].prevPairs, steps[1].pick)),
    h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '560px' } },
      ipEq(`「小 + 狗」：一只小狗 × 6 + 小狗叫 × 4 = ${steps[1].pick[1]}，最多`),
      ipNote('每个短语内部的相邻两个单位算一对，乘上这个短语出现的次数。只在短语内部数，不跨过空格或标点（预切分）。', '560px')))));
  {
    const box = h('div');
    const draw = m => {
      const S = steps[m];
      box.innerHTML = '';
      box.append(h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
        col(`合并 ${m} 次后的语料`, segView(S.segs, m ? merges[m - 1].join('') : null)),
        col('合并表（按学到的顺序）', h('div', { class: 'vstack', style: { gap: '3px' } }, ...merges.map(([a, b], i) => h('span', { class: 'num', style: { fontSize: '13px', opacity: i < m ? 1 : .3, fontWeight: i === m - 1 ? 700 : 400, color: i === m - 1 ? 'var(--track)' : '' } }, `${i + 1}. ${a} + ${b} → ${a}${b}`)))),
        col('下一轮的相邻对', pairView(S.pairs, steps[m + 1] ? steps[m + 1].pick : null))));
    };
    const sg = seg(['合并 1 次', '2 次', '3 次', '4 次', '5 次'], i => draw(i + 1), 0);
    draw(1);
    ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { gap: '12px' } }, sg, h('span', { class: 'note' }, '点按钮看每合并一次，语料和计数怎样变化')), box,
      ipNote('合并后重新数相邻对，再合并最多的一对，如此重复。新单位还能继续和别的单位合并，所以常见的长片段（「一只小狗」）最终也会变成一个 token。并列时取先出现的那一对。Qwen 的词表做了约 15 万次合并。'))));
  }
  {
    const test = '一只小猫的叫声是', res = [0, 1, 2, 3, 4, 5].map(m => apply(test, merges.slice(0, m)));
    ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '8px' } },
      ...[0, 1, 2, 3, 5].map(m => h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '120px' } }, `用前 ${m} 条合并`), ...res[m].map(t => chip(t, { bg: t.length > 1 ? '#e4ecf7' : null })))),
      ipNote('切新句子时，按学到的顺序依次套用合并规则，能合就合。「小猫」只出现过 3 次，排不进前 5 条合并，所以被切成「小」「猫」两块；「小狗」最常见，第一个就被合并。'))));
  }
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '8px' } },
    h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lbl', style: { width: '160px' } }, 'Qwen 的真实切分'), ...realT.map((t, i) => h('div', { class: 'vstack', style: { alignItems: 'center', gap: '1px' } }, chip(t, { bg: t.length > 1 ? '#e4ecf7' : null }), h('span', { class: 'num', style: { fontSize: '10.5px', color: 'var(--dim)' } }, realId[i])))),
    ipEq('词表 151,936 个 token：约 15 万个 BPE 合并结果 + 256 个字节 + 对话用的特殊 token'),
    ipNote('与上面的小例子一致：「小猫」没有成为一个 token，「一只」「叫声」是。这完全由训练分词器时语料里的频率决定，和语义无关；同一个词在不同上下文（开头、前面有空格）也可能切得不同。token 数直接决定计费和上下文能装多少内容。'))));
  st.append(ins);
};
