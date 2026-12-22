/* 图 3.1　预训练：同一句话错开一位就是标签，每个位置都给出一个损失 */
FIG.trainShift = (st, fig) => {
  const d = ND('train.pre'), rows = d.rows, n = rows.length;
  const cols = `90px repeat(${n}, minmax(64px, 1fr))`;
  const g = h('div', { class: 'grid', style: { gridTemplateColumns: cols, rowGap: '8px', columnGap: '6px' } });
  const lab = (s, t) => at(s, null, h('div', { class: 'lbl' }, t));
  g.append(lab(0, '输入（位置 t）'), ...rows.map((r, i) => cell(0, null, tokEl(r.inp))));
  g.append(lab(0, '标签 = t+1'), ...rows.map((r, i) => h('div', { class: 'cell', 'data-s': 0, style: { transitionDelay: (i * .06) + 's' } }, tokEl(r.y, { cls: 'lab-tok' }))));
  g.append(lab(1, '模型预测 top-3'), ...rows.map(r => at(1, null, h('div', { class: 'note', style: { lineHeight: 1.5, fontSize: '12px' } }, r.top.map(t => h('div', null, tokText(t.t) + ' ' + pct(t.p, t.p < .1 ? 1 : 0)))))));
  const maxL = Math.max(...rows.map(r => r.loss));
  g.append(lab(2, 'P(正确答案)'), ...rows.map((r, i) => cell(2, r.y === '喵' ? '2' : null, h('span', { class: 'num' }, r.py < .001 ? r.py.toExponential(1) : pct(r.py)))));
  g.append(lab(2, '损失 −log P'), ...rows.map((r, i) => at(2, r.y === '喵' ? '2' : null, h('div', { class: 'vstack', style: { alignItems: 'flex-start' } },
    h('div', { style: { height: '70px', display: 'flex', alignItems: 'flex-end' } }, h('div', { style: { width: '26px', height: Math.max(2, r.loss / maxL * 70) + 'px', background: '#8a2b1f', borderRadius: '2px' } })),
    h('span', { class: 'num' }, fmt(r.loss, 2))))));
  const mean = rows.reduce((a, r) => a + r.loss, 0) / n;
  st.append(g, at(3, null, h('div', { class: 'calc', style: { marginTop: '14px' } },
    h('span', { class: 'big-eq' }, `L = (${rows.map(r => fmt(r.loss, 2)).join(' + ')}) ÷ ${n} = ${fmt(mean, 3)}`),
    h('span', { class: 'note' }, '一次前向、一次反向，8 个位置的梯度一起回传，这就是 teacher forcing：每个位置都假设前文是正确答案'))));
};

/* 图 3.2　SFT：对话模板 + 只在回答上算损失 */
FIG.sftMask = (st, fig) => {
  const d = ND('train.sft'), raw = ND('train.raw');
  const toks = d.toks, rows = d.rows;
  const line = h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '4px 3px', alignItems: 'flex-start' } });
  toks.forEach((t, i) => {
    const r = rows[i - 1], m = r ? r.m : 0;
    const isAns = m === 1;
    line.append(h('div', { class: 'vstack', style: { alignItems: 'center', gap: '2px' } },
      tokEl(t, { cls: isAns ? 'ans' : '' }),
      at(1, null, h('span', { class: 'num', style: { fontSize: '11px', color: isAns ? 'var(--accent)' : '#bbb' } }, r ? (isAns ? '算' : '0') : '\u00a0')),
      at(2, isAns ? '2' : null, h('span', { class: 'num', style: { fontSize: '11px', color: isAns ? 'var(--accent)' : '#ccc', textDecoration: isAns ? '' : 'line-through' } }, r ? fmt(r.loss, 2) : '\u00a0'))));
  });
  const cmp = (s, top) => h('div', { class: 'vstack', style: { minWidth: '260px' } }, h('span', { class: 'lbl' }, s), pbars(top, 4));
  st.append(h('div', { class: 'lbl', style: { marginBottom: '6px' } }, 'Qwen 的对话模板（ChatML），↵ 表示换行'), line,
    at(1, null, h('div', { class: 'note', style: { margin: '10px 0' } }, '第二行：损失掩码。只有助手回答的部分（「喵」和结束符）参与训练，用户问题和模板符号的损失置零。')),
    at(3, null, h('div', { class: 'calc', style: { marginTop: '14px', gap: '40px', alignItems: 'flex-start' } },
      cmp('直接续写「小猫的叫声是」', raw['小猫的叫声是']), cmp('同样的问题套上对话模板', rows[rows.length - 2].top))));
};

/* 图 4.1　逐个 token 生成：KV 缓存一行行变长，每步只为新 token 算 q、k、v */
FIG.decode = (st, fig) => {
  const gs = ND('gen.steps'), base = ND('llm.cat').toks;
  const ctx = h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '4px', alignItems: 'center', marginBottom: '14px' } });
  base.forEach(t => ctx.append(tokEl(t)));
  gs.forEach((g, i) => ctx.append(at(i + 1, i + 1, tokEl(g.pick, { cls: 'gen' }))));
  // KV 缓存画成两个立方体：每行一个 token，宽 = 8 组 × 128 维，深 = 28 层；新写入的行标粉
  const cache = h('div', { style: { display: 'grid', alignItems: 'end' } });
  const RH = 11;
  for (let k = 0; k <= gs.length; k++) {
    const n = base.length + Math.max(0, k - 1), mark = k === 0 ? [0, 1] : k === 1 ? null : [(n - 1) / n, 1];
    const ticks = Array.from({ length: n - 1 }, (_, r) => [(r + 1) / n, '#ffffff99']);
    const one = (nm, col) => cubeItem(nm, { w: 54, hgt: n * RH, d: 16, fill: col, ticks, mark, dims: { h: String(n), w: '8×128', d: '28 层' } });
    const el = at(`${k}-${k}`, null, h('div', { class: 'calc', style: { gap: '10px', flexWrap: 'nowrap', alignItems: 'flex-end' } }, one('K', 'var(--k)'), one('V', 'var(--v)')));
    el.style.gridArea = '1/1'; el.style.alignSelf = 'end';
    cache.append(el);
  }
  const tops = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  tops.append(at('0-0', null, h('div', { class: 'note', style: { maxWidth: '420px' } }, '预填充（prefill）：7 个 token 一次性并行算完，28 层 × 8 组的 k、v 全部存进缓存。')));
  gs.forEach((g, i) => tops.append(at(`${i + 1}-${i + 1}`, null, h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `第 ${i + 1} 步：上下文 ${g.ctx} 个 token，预测第 ${g.ctx + 1} 个`), pbars(g.top, 5, { max: 1 })))));
  st.append(ctx, h('div', { class: 'calc', style: { alignItems: 'flex-end', gap: '30px' } },
    h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, 'KV 缓存（每行一个 token；宽 = 8 组 × 128 维，深 = 28 层）'), cache), tops));
};

/* 图 4.2　温度与 top-p：在真实的前 40 个 logits 上重新算分布 */
FIG.sampling = (st) => {
  const d = ND('gen.logits');
  const tS = h('input', { type: 'range', min: 0.1, max: 2, step: 0.05, value: 1, style: { width: '200px' } });
  const pS = h('input', { type: 'range', min: 0.5, max: 1, step: 0.01, value: 1, style: { width: '200px' } });
  const tv = h('span', { class: 'num' }), pv = h('span', { class: 'num' }), box = h('div'), res = h('span', { class: 'big-eq' });
  function calc() {
    const T0 = +tS.value, P0 = +pS.value;
    const e = d.lg.map(x => Math.exp((x - d.lg[0]) / T0)), Z = e.reduce((a, b) => a + b, 0);
    let p = e.map(x => x / Z), acc = 0;
    const keep = p.map(x => { const k = acc < P0; acc += x; return k; });
    const Z2 = p.reduce((a, x, i) => a + (keep[i] ? x : 0), 0);
    p = p.map((x, i) => keep[i] ? x / Z2 : 0);
    return { p, kept: keep.filter(Boolean).length };
  }
  function upd() {
    tv.textContent = 'T = ' + (+tS.value).toFixed(2); pv.textContent = 'top-p = ' + (+pS.value).toFixed(2);
    const { p, kept } = calc();
    box.innerHTML = '';
    box.append(pbars(d.t.slice(0, 10).map((t, i) => ({ t, p: p[i] })), 10, { max: 1 }), h('div', { class: 'note' }, `保留 ${kept} 个候选（演示只取了分数最高的 40 个词，在其中重新归一化，所以 T = 1 时「喵」是 88.3% 而不是图 1.1 的 86.1%）`));
  }
  const draw = h('button', { class: 'seg', style: { padding: '3px 12px', cursor: 'pointer' }, onclick: () => {
    const { p } = calc(); let r = Math.random(), i = 0; while (i < p.length - 1 && (r -= p[i]) > 0) i++;
    res.textContent = '抽到：' + tokText(d.t[i]);
  } }, '按此分布抽一次');
  tS.addEventListener('input', upd); pS.addEventListener('input', upd);
  st.append(h('div', { class: 'calc', style: { gap: '22px', marginBottom: '12px' } }, h('span', null, '温度 ', tS, ' ', tv), h('span', null, 'top-p ', pS, ' ', pv), draw, res), box);
  upd();
};
