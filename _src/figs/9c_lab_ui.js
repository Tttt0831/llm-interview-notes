/* ===== 试验台界面：拖组件搭模型 → 训练 → 看曲线、看训练前后的矩阵、看缺件时的异常 ===== */
FIG.lab = (st, fig) => {
  const PARTS = {
    emb: ['词嵌入', 'emb', '编号 → 8 维'], pos: ['位置编码', 'op', '每个位置一个向量'], norm: ['归一化', 'norm', 'RMSNorm'],
    attn: ['自注意力', 'attn', '2 个头'], mask: ['因果掩码', 'op', '挡住未来'], ffn: ['前馈层', 'mlp', '8 → 32 → 8'], resid: ['残差连接', 'op', 'h + F(h)'], head: ['输出头', 'emb', '8 维 → 词表'],
    patch: ['切块嵌入', 'lin', '8×8×3 → 12 维'], venc: ['视觉编码器', 'enc', '1 层双向注意力'], conn: ['连接器', 'mlp', '12 → 16 → 8'], splice: ['图文拼接', 'op', '视觉 token 放在文字前'],
  };
  const LMK = ['emb', 'pos', 'norm', 'attn', 'mask', 'ffn', 'resid', 'head'], VK = ['patch', 'venc', 'conn', 'splice'], LRS = [.01, .03, .15], EV = 25;
  const S = { mode: 'lm', lr: .03, parts: {}, run: null }, BASE = {};
  const keys = () => S.mode === 'vlm' ? [...VK, ...LMK] : LMK;
  const full = () => Object.fromEntries(keys().map(k => [k, 1]));
  const missing = () => keys().filter(k => !S.parts[k]);
  const model = () => LAB.build(Object.fromEntries(keys().map(k => [k, S.parts[k] ? 1 : 0])), S.mode, 7);
  const STEPS = () => S.mode === 'vlm' ? 300 : 600;
  const hiLr = () => S.lr >= .15;

  /* ---------- 布局 ---------- */
  const palette = h('div', { class: 'lab-pal' }), board = h('div', { class: 'lab-board' }), side = h('div', { class: 'lab-side' });
  const msg = h('div', { class: 'lab-msg' }), charts = h('div', { class: 'lab-charts' }), cmp = h('div', { class: 'lab-cmp' }), diag = h('div', { class: 'lab-diag' });
  const btnTrain = h('button', { class: 'lab-btn go', onclick: () => S.run ? stop() : train() }, '▶ 开始训练');
  const segMode = seg(['语言模型：续写唐诗', 'VLM：看照片说叫声'], i => { stop(); S.mode = i ? 'vlm' : 'lm'; S.parts = {}; render(); });
  const segLr = seg(LRS.map(x => '学习率 ' + x), i => { stop(); S.lr = LRS[i]; render(); }, 1);
  st.append(h('div', { class: 'calc', style: { gap: '10px', marginBottom: '12px' } }, segMode, segLr,
    h('button', { class: 'lab-btn', onclick: () => { stop(); S.parts = full(); render(); } }, '全部装上'),
    h('button', { class: 'lab-btn', onclick: () => { stop(); S.parts = {}; render(); } }, '清空'), btnTrain),
    h('div', { class: 'lab-top' }, palette, board, side), diag, cmp);
  side.append(msg, charts);

  /* ---------- 组件卡片与拖放 ---------- */
  const card = (k, placed) => { const [n, kind, sub] = PARTS[k];
    const el = net(n, sub, { kind, nolink: true, attrs: { draggable: 'true', 'data-k': k, title: placed ? '点击或拖回左侧即可拿掉' : '拖到中间的模型里，或直接点击' } });
    el.classList.add('lab-card'); if (placed) el.classList.add('on');
    el.addEventListener('dragstart', e => { e.dataTransfer.setData('text/plain', (placed ? '-' : '+') + k); e.dataTransfer.effectAllowed = 'move'; });
    el.addEventListener('click', e => { e.stopPropagation(); stop(); S.parts[k] = placed ? 0 : 1; render(); });
    return el; };
  const dropZone = (el, sign) => { el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
    el.addEventListener('dragleave', e => { if (!el.contains(e.relatedTarget)) el.classList.remove('over'); });
    el.addEventListener('drop', e => { e.preventDefault(); el.classList.remove('over'); const d = e.dataTransfer.getData('text/plain'); if (d[0] === sign) { stop(); S.parts[d.slice(1)] = sign === '+' ? 1 : 0; render(); } }); };
  dropZone(board, '+'); dropZone(palette, '-');
  const slot = k => S.parts[k] ? card(k, true) : h('div', { class: 'lab-slot', title: `把「${PARTS[k][0]}」拖到这里` }, PARTS[k][0]);
  const row = (...xs) => h('div', { class: 'lab-row' }, ...xs);
  const ar = t => h('span', { class: 'lab-arr' }, t || '→'), down = t => h('div', { class: 'lab-down' }, t || '↓');
  function renderBoard() {
    board.innerHTML = '';
    const lm = h('div', { class: 'lab-col' },
      h('div', { class: 'lab-io' }, S.mode === 'vlm' ? '文字：图里的动物叫声是 _' : '文字：床前明月光，疑是…'), down(),
      row(slot('emb'), ar('＋'), slot('pos')), down(),
      h('div', { class: 'lab-layer' }, h('div', { class: 'lab-ln' }, 'Transformer 层 × 2'),
        row(slot('norm'), ar(), slot('attn'), slot('mask')), row(slot('resid')), row(slot('norm'), ar(), slot('ffn')), row(slot('resid'))),
      down(), row(slot('norm'), ar(), slot('head')), down(), h('div', { class: 'lab-io' }, '下一个字的概率'));
    if (S.mode !== 'vlm') { board.append(lm); return; }
    const ph = k => h('img', { src: DATA.img[k], class: 'lab-photo' });
    const vc = h('div', { class: 'lab-col' }, h('div', { class: 'lab-io' }, '照片（随机裁剪）'), row(ph('cat512'), ph('dog512')), down(), slot('patch'), down(), slot('venc'), down(), slot('conn'), down(), slot('splice'), down('→ 接到文字前面'));
    board.append(h('div', { class: 'lab-two' }, vc, lm));
  }
  function renderPalette() {
    palette.innerHTML = '';
    palette.append(h('div', { class: 'lbl' }, '组件'), h('div', { class: 'note lab-tip' }, '拖到中间的模型里，或直接点击；拖回这里或点中间的组件即可拿掉。同名组件在各层一起装上。'));
    const left = keys().filter(k => !S.parts[k]);
    if (!left.length) palette.append(h('div', { class: 'note lab-tip' }, '已全部装上。'));
    left.forEach(k => palette.append(card(k, false)));
  }
  function render() {
    renderPalette(); renderBoard();
    const m = model(), err = LAB.check(m), miss = missing();
    msg.innerHTML = '';
    msg.append(!keys().some(k => S.parts[k]) ? h('div', { class: 'note lab-tip' }, '从左边把组件拖进结构图（或直接点击），至少要有「词嵌入」和「输出头」才能训练。也可以先点「全部装上」。')
      : err ? h('div', { class: 'lab-err' }, '⚠ 无法训练：' + err)
      : h('div', { class: 'note lab-tip' }, miss.length ? `还缺：${miss.map(k => PARTS[k][0]).join('、')}。可以照样训练，看看会出什么问题。` : '完整模型，点「开始训练」。训练完再拿掉一个组件重新训练，对比曲线和输出。'));
    btnTrain.disabled = !!err; btnTrain.textContent = '▶ 开始训练';
    charts.innerHTML = ''; diag.innerHTML = ''; cmp.innerHTML = '';
    if (!err) { drawCharts({ tr: [], ev: [], acc: [] }, miss.length ? BASE[S.mode + '|' + S.lr] : null); drawCompare(m, null); }
  }

  /* ---------- 训练前 / 后的对照 ---------- */
  const f2 = v => v.toFixed(2).replace(/^(-?)0\./, '$1.');
  const f1 = v => { if (Math.abs(v) >= 9999.5) return v.toExponential(0).replace('+', ''); if (Math.abs(v) >= 999.5) return (v / 1000).toFixed(0) + 'k'; if (Math.abs(v) >= 9.95) return v.toFixed(0); const s = v.toFixed(1).replace(/^(-?)0\./, '$1.'); return s === '-.0' ? '.0' : s; };
  const heat = (M, rows, cols, o = {}) => { const cw = o.cw || 25, g = h('div', { class: 'lab-heat', style: { gridTemplateColumns: `${o.lw ?? 18}px repeat(${cols.length}, ${cw}px)` } });
    g.append(h('span'), ...cols.map(c => h('span', { class: 'hd' }, c)));
    const mx = o.max || Math.max(1e-6, ...M.flat().filter(v => v != null).map(Math.abs));
    M.forEach((r, i) => { g.append(h('span', { class: 'rl' }, rows[i]));
      r.forEach(v => g.append(h('span', { class: 'cell', style: { background: v == null ? '#f1f1ef' : o.prob ? css(seqc(Math.sqrt(Math.max(0, v)) * .85)) : css(div(v, mx)), color: v == null ? '#bbb' : (o.prob ? v > .3 : Math.abs(v) / mx > .62) ? '#fff' : '#333' } }, v == null ? '' : o.prob ? f2(v) : f1(v)))); });
    return g; };
  const ba = (a, b) => h('div', { class: 'lab-ba' }, h('div', { class: 'vstack' }, h('span', { class: 'note' }, '训练前'), a), h('span', { class: 'lab-arr', style: { alignSelf: 'center' } }, '→'),
    h('div', { class: 'vstack' }, h('span', { class: 'note' }, '训练后'), b || h('div', { class: 'lab-wait' }, '训练完显示')));
  const pane = (title, a, b, note, wide) => h('div', { class: 'lab-pane' + (wide ? ' wide' : '') }, h('div', { class: 'lbl' }, title), ba(a, b), note ? h('div', { class: 'note lab-tip', html: note }) : null);
  const LMCH = ['月', '山', '春', '花', '人', '明', '光', '鸟'], PROBE = '床前明月光，疑是', PROMPTS = ['床前', '白日', '千山', '举头'], DIMS = [1, 2, 3, 4, 5, 6, 7, 8];
  function snapLM(m) {
    const E = LMCH.map(c => Array.from(m.P.E.d.subarray(LAB.CI[c] * 8, LAB.CI[c] * 8 + 8)));
    let A = null;
    if (m.parts.attn) { const f = LAB.forward(m, { ids: [...PROBE].map(c => LAB.CI[c]).concat([0, 0, 0]) });
      A = Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => j > i && m.parts.mask ? null : f.attnP[i * 11 + j])); }
    return { E, A, nd: LAB.nextDist(m, '床前明月'), gen: PROMPTS.map(p => LAB.generate(m, p)) };
  }
  let probe = null;
  const thumb = b => { const c = h('canvas', { width: 32, height: 32, class: 'lab-thumb' }), g = c.getContext('2d'), im = g.createImageData(32, 32), pt = probe.patches.d.subarray(b * 16 * 192, (b + 1) * 16 * 192);
    for (let p = 0; p < 16; p++) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const k = ((Math.floor(p / 4) * 8 + y) * 32 + (p % 4) * 8 + x) * 4; for (let ch = 0; ch < 3; ch++) im.data[k + ch] = (pt[p * 192 + (y * 8 + x) * 3 + ch] + .5) * 255; im.data[k + 3] = 255; }
    g.putImageData(im, 0, 0); return c; };
  function snapVLM(m) {
    if (!probe) probe = LAB.vlmBatch(4, LAB.rng(5));
    const f = LAB.forward(m, probe), V = m.V, Tt = f.T, out = { P: [], vis: null, att: null };
    for (let b = 0; b < 4; b++) { const i = b * Tt + Tt - 2, r = Array.from(f.logits.d.subarray(i * V, i * V + V)), mx = Math.max(...r), e = r.map(x => Math.exp(x - mx)), z = e.reduce((a, c) => a + c);
      out.P.push([e[LAB.VI['喵']] / z, e[LAB.VI['汪']] / z]); }
    if (f.vis) out.vis = Array.from({ length: 8 }, (_, i) => Array.from(f.vis.d.subarray(i * 8, i * 8 + 8)));
    if (f.attnP && m.parts.splice) { const i = Tt - 2; out.att = Array.from({ length: 16 }, (_, j) => f.attnP[i * Tt + j]); }
    return out;
  }
  let before = null;
  function drawCompare(m, after) {
    cmp.innerHTML = '';
    if (S.mode === 'lm') {
      if (!after) before = snapLM(m);
      const b0 = before, b1 = after;
      cmp.append(pane('词嵌入：8 个字的 8 维向量（嵌入表 E 的对应行）', heat(b0.E, LMCH, DIMS), b1 && heat(b1.E, LMCH, DIMS),
        '训练前是随机初始化；训练后每个字有了自己的坐标，在诗里出现位置、搭配相近的字会变得相似。'));
      if (b0.A) cmp.append(pane('注意力：第 1 层第 1 个头，输入「床前明月光，疑是」', heat(b0.A, [...PROBE], [...PROBE], { prob: true }), b1 && b1.A && heat(b1.A, [...PROBE], [...PROBE], { prob: true }),
        '每行是一个位置分给各字的权重（和为 1）。训练前接近平均；训练后集中到对预测下一个字有用的位置。' + (m.parts.mask ? '' : '<b style="color:#c0392b">没有因果掩码：右上三角也有权重，即看到了未来的字。</b>')));
      const nd = d => heat(d.map(x => [x[1]]), d.map(x => x[0]), ['概率'], { prob: true, cw: 42, lw: 22 });
      const gen = g => h('div', { class: 'vstack', style: { gap: '3px' } }, ...g.map((x, i) => h('span', { class: 'lab-gen ' + (LAB.POEMS.some(p => p[2].includes(x)) ? 'ok' : 'bad') }, h('b', null, PROMPTS[i]), x.slice(PROMPTS[i].length))));
      const out = d => h('div', { class: 'lab-row', style: { alignItems: 'flex-start', gap: '12px' } }, nd(d.nd), gen(d.gen));
      cmp.append(pane('输出：「床前明月」的下一个字（前 5 名），以及逐字续写', out(b0), b1 && out(b1),
        '正确的下一个字是「光」。续写时粗体是给定的开头，其余由模型逐字生成；绿色表示与原诗一致，红色表示原诗里没有这一串。', true));
    } else {
      if (!LAB.IMG) { LAB.loadImgs(() => drawCompare(m, after)); return; }
      if (!after) before = snapVLM(m);
      const b0 = before, b1 = after, PR = ['块1', '块2', '块3', '块4', '块5', '块6', '块7', '块8'];
      if (b0.vis) cmp.append(pane('视觉 token：第 1 张图前 8 个图块的 8 维向量（连接器输出）', heat(b0.vis, PR, DIMS, { lw: 24, cw: 24 }), b1 && b1.vis && heat(b1.vis, PR, DIMS, { lw: 24, cw: 24 }),
        '图块经切块嵌入、视觉编码器、连接器，变成和文字一样宽的 8 维向量，再拼到文字前面。训练让这些向量带上「猫还是狗」的信息。'));
      if (b0.att) { const g4 = a => heat([0, 1, 2, 3].map(r => a.slice(r * 4, r * 4 + 4)), ['', '', '', ''], ['', '', '', ''], { prob: true, lw: 4, cw: 30, max: 1 });
        cmp.append(pane('注意力：「是」分给 16 个图块的权重（第 1 层第 1 个头，按图中位置排成 4×4）', g4(b0.att), b1 && b1.att && g4(b1.att),
          '答案在「是」之后生成，「是」要从视觉 token 里读出信息。其余权重落在文字上，这里没画。')); }
      const ans = d => h('div', { class: 'lab-ans' }, h('span'), h('span', { class: 'hd' }, 'P(喵)'), h('span', { class: 'hd' }, 'P(汪)'), h('span'),
        ...d.P.flatMap((p, b) => { const ok = p[probe.labs[b]] > p[1 - probe.labs[b]]; return [thumb(b), h('span', { class: 'num' }, pct(p[0], 1)), h('span', { class: 'num' }, pct(p[1], 1)), h('b', { style: { color: ok ? '#2b8a3e' : '#c0392b' } }, ok ? '✓' : '✗')]; }));
      cmp.append(pane('看图回答：4 张验证图（随机裁剪、翻转、亮度变化）', ans(b0), b1 && ans(b1), '第 1、3 张是猫，第 2、4 张是狗。回答取「喵」「汪」中概率大的那个。'));
    }
  }

  /* ---------- 训练 ---------- */
  function stop() { if (S.run) { S.run.stop = true; S.run = null; btnTrain.textContent = '▶ 开始训练'; } }
  function train() {
    const go = () => {
      const m = model(); if (LAB.check(m)) return;
      const steps = STEPS(), isFull = !missing().length, key = S.mode + '|' + S.lr, cached = BASE[key];
      drawCompare(m, null); diag.innerHTML = '';
      const tu = LAB.makeTrainer(m, { lr: S.lr, steps });
      const tb = !isFull && !cached ? LAB.makeTrainer(LAB.build(full(), S.mode, 7), { lr: S.lr, steps }) : null;
      const Hs = { tr: [], ev: [], acc: [] }, Hb = { tr: [], ev: [], acc: [] }, run = { stop: false };
      S.run = run; btnTrain.textContent = '■ 停止';
      const K = S.mode === 'vlm' ? 4 : 6; let acc = 0, cnt = 0;
      const rec = (t, H, l) => { const e = t.evaluate(); H.tr.push(l); H.ev.push(S.mode === 'vlm' ? e.aloss : e.loss); if (S.mode === 'vlm') H.acc.push(e.acc); };
      const frame = () => {
        if (run.stop) return;
        for (let k = 0; k < K && tu.step < steps; k++) {
          const l = tu.trainStep(); acc += l; cnt++; if (tb) tb.trainStep();
          if (tu.step === 1 || tu.step % EV === 0) { rec(tu, Hs, acc / cnt); acc = cnt = 0; if (tb) rec(tb, Hb, 0); }
        }
        drawCharts(Hs, isFull ? null : cached || Hb);
        if (tu.step < steps) return requestAnimationFrame(frame);
        S.run = null; btnTrain.textContent = '▶ 再训练一次';
        if (isFull) BASE[key] = Hs; else if (tb) BASE[key] = Hb;
        const aft = S.mode === 'vlm' ? snapVLM(m) : snapLM(m); drawCompare(m, aft); drawDiag(Hs, isFull ? null : BASE[key], aft);
      };
      requestAnimationFrame(frame);
    };
    if (S.mode === 'vlm' && !LAB.IMG) LAB.loadImgs(go); else go();
  }
  const LY = v => Math.log10(Math.max(v, 1e-4));
  function drawCharts(H, B) {
    charts.innerHTML = '';
    const NE = STEPS() / EV + 1, xt = [0, (NE - 1) / 2, NE - 1], xtf = v => Math.round(v * EV), vlm = S.mode === 'vlm';
    const all = [...H.tr, ...H.ev, ...(B ? B.ev : [])].filter(v => isFinite(v) && v > 0);
    const lo = Math.max(1e-3, Math.min(.01, ...all.map(v => v * .8))), top = Math.min(100, Math.max(8, ...all.map(v => v * 1.3)));
    const dec = [1e-3, 3e-3, .01, .03, .1, .3, 1, 3, 10, 30, 100].filter(v => v >= lo * .999 && v <= top), yt = (LY(top) - LY(lo) > 3.2 ? dec.filter(v => /^1/.test(String(v).replace(/^0\.0*/, ''))) : dec).map(LY);
    const ser = [];
    if (B) ser.push({ y: B.ev.map(LY), c: '#b5b5b5', dash: '4 3', w: 1.5 });
    ser.push({ y: H.tr.map(LY), c: '#4f7fd9' }, { y: H.ev.map(LY), c: '#c26a12' });
    const key = (c, t, dash) => h('span', { class: 'lab-key' }, h('i', { style: { borderTop: `2px ${dash ? 'dashed' : 'solid'} ${c}` } }), t);
    charts.append(h('div', { class: 'lbl' }, 'loss（对数坐标）'),
      h('div', { class: 'lab-keys' }, key('#4f7fd9', '训练'), key('#c26a12', vlm ? '评测·答案' : '评测'), B ? key('#b5b5b5', '完整模型·评测', 1) : null),
      cPlot({ w: 300, h: 165, xr: [0, NE - 1], yr: [LY(lo), LY(top)], yt, ytf: v => +(10 ** v).toPrecision(1), xt, xtf, series: ser, hl: vlm ? [[LY(Math.LN2), 'ln 2']] : null }));
    if (vlm) { const s2 = []; if (B) s2.push({ y: B.acc, c: '#b5b5b5', dash: '4 3', w: 1.5 }); s2.push({ y: H.acc, c: '#2b8a3e' });
      charts.append(h('div', { class: 'lbl', style: { marginTop: '6px' } }, '看图回答的准确率（32 张验证图）'),
        h('div', { class: 'lab-keys' }, key('#2b8a3e', '本模型'), B ? key('#b5b5b5', '完整模型', 1) : null),
        cPlot({ w: 300, h: 115, xr: [0, NE - 1], yr: [0, 1], yt: [0, .5, 1], ytf: v => Math.round(v * 100) + '%', xt, xtf, series: s2, hl: [[.5, '瞎猜']] })); }
    charts.append(h('div', { class: 'note lab-tip' }, `横轴是训练步数。${vlm ? '训练 loss 算全部字，评测 loss 只算答案那一个字；' : ''}评测时一律挡住未来，与逐字生成时的条件一致。`));
  }

  /* ---------- 诊断 ---------- */
  const WHY = {
    lm: {
      attn: () => ['平台期', '每个位置只能看到它自己这个字，模型退化成「看一个字猜下一个字」。同一个字后面可以接不同的字（「人」后面有「，」「语」「踪」「不」「闲」「。」），所以 loss 停在约 0.6～0.7 降不下去，续写在几个常见搭配之间打转。'],
      mask: () => ['低得可疑', '训练时每个位置都能看到下一个字，照抄就能答对，所以训练 loss 很快接近 0；评测和续写时未来的字还没写出来，没有可抄的，评测 loss 反而越训练越高，续写变成乱码。训练 loss 越低、离评测越远，越要怀疑信息泄露（图 3.3）。'],
      resid: () => hiLr() ? ['卡住不动', '没有残差，梯度必须穿过每一层的变换才能传回去；学习率大时一开始就被打乱，loss 停在高处再也下不来，只会输出最常见的字（逗号）。残差给梯度一条直通的路（附录 A7）。'] : ['前期慢、最终偏高', '没有残差，梯度必须穿过每一层的变换才能传回去，前期下降明显更慢，最终 loss 也高于完整模型。把学习率调到 0.15 再训练一次，会完全卡住（附录 A7）。'],
      norm: () => hiLr() ? ['中途尖峰', '学习率 0.15 时，缺归一化的模型数值尺度失控，中途评测 loss 出现尖峰再慢慢回落；完整模型靠 RMSNorm 把每层输入拉回统一尺度，曲线平稳（附录 A4）。'] : ['几乎看不出', '默认学习率下差别很小。把学习率调到 0.15 再训练一次，缺归一化的曲线会在中途冒出尖峰（附录 A4）。'],
      pos: () => ['几乎看不出（如实说明）', '有因果掩码时，每个位置能看到的字数各不相同，模型可以借此推断自己的位置（不加位置编码的解码器也能工作，文献称 NoPE）；12 首诗靠字的组合也足以区分。真实模型里，位置编码对长上下文、精确语序和长度外推仍然重要（附录 A3）。'],
      ffn: () => ['几乎看不出（如实说明）', '12 首诗只需记住字与字的接续，嵌入加注意力就够了。真实模型里前馈层占每层参数的约三分之二，存放大部分知识，去掉后容量大幅下降（附录 A6）。'],
    },
    vlm: {
      splice: () => ['瞎猜：准确率 50%', '图像信息根本没进语言模型，模型对猫和狗只能给同一个答案。最优做法是「喵」「汪」各给一半概率，所以答案位置的 loss 停在 ln 2 ≈ 0.69。整体 loss 仍然很低，因为其余的字都是固定文本：只看整体 loss 会漏掉这个问题。'],
      attn: () => ['瞎猜：准确率 50%', '没有注意力，文字位置读不到视觉 token，效果和没拼接一样：图进了模型，却没有通路流到回答的位置。'],
      venc: () => ['几乎看不出（如实说明）', '这两张照片的颜色差别很大，切块嵌入加连接器（相当于对图块做线性分类）就够了。需要理解图块之间关系的任务（数数、方位、细节）才离不开视觉编码器。'],
      mask: () => ['评测高于训练', '训练时「是」能看到后面的答案字，抄过去即可；评测时挡住未来，没得抄，评测 loss 明显高于训练 loss。准确率仍可能很高，因为图像本身也足以给出答案，泄露只是让训练 loss 失真。'],
      pos: () => ['几乎看不出（如实说明）', '猫狗分类只看颜色和纹理，不需要知道图块的排列。需要「左边是什么、右边是什么」的任务才必须有位置信息。'],
      norm: () => hiLr() ? ['数值失控', '学习率 0.15 时，缺归一化的模型数值尺度失控：答案 loss 冲到 20 以上（正确答案的概率接近 0），准确率在 0～50% 之间乱跳；同样的学习率下完整模型照样到 100%。归一化把每层的输入拉回统一尺度，大学习率才不至于把激活推爆（附录 A4）。'] : ['几乎看不出', '默认学习率下差别很小。把学习率调到 0.15 再训练一次，缺归一化的模型会数值失控（附录 A4）。'],
      resid: () => ['学不会', '没有残差，每层的输出直接取代输入：经过一次注意力，每个位置都变成各位置的加权平均，「我是哪个字、在哪个位置」的信息被冲淡，模型连哪个位置该回答都难以分清。答案位置的 loss 停在约 1.4（正确答案只拿到约 25% 的概率，其余分散到别的字上），准确率在 50%～75% 徘徊。残差让每层只在原有表示上「加」一点修改（附录 A7）。'],
      ffn: () => ['影响不大', '任务简单，注意力和连接器就够了。'],
    },
  };
  function drawDiag(H, B, A) {
    diag.innerHTML = '';
    const miss = missing(), last = a => a[a.length - 1], vlm = S.mode === 'vlm';
    const fin = `训练 loss ${fmt(last(H.tr), 3)}，评测${vlm ? '（答案位置）' : ''} loss ${fmt(last(H.ev), 3)}${vlm ? '，准确率 ' + pct(last(H.acc), 0) : ''}` + (B ? `；完整模型：评测 loss ${fmt(last(B.ev), 3)}${vlm ? '，准确率 ' + pct(last(B.acc), 0) : ''}` : '') + '。';
    const blocks = [h('div', null, h('b', null, miss.length ? '这次训练' : '完整模型'), fin + (miss.length ? '' : ' 训练与评测 loss 一起下降、贴得很近，输出基本正确。现在拿掉一个组件再训练，对比灰色虚线。'))];
    miss.forEach(k => { const w = WHY[S.mode][k]; if (w) { const [t, s] = w(); blocks.push(h('div', null, h('b', null, `缺少${PARTS[k][0]}：${t}`), h('span', { html: s }))); } });
    // 从训练后的结果里自动读出的现象
    const obs = (t, s) => blocks.push(h('div', null, h('b', null, '再看下面的矩阵：' + t), h('span', { html: s })));
    if (A && A.A) { const n = A.A.slice(2).filter(r => Math.max(...r.filter(v => v != null)) > .95).length;
      if (n >= 5) obs('注意力塌缩', `训练后的注意力图里，${n + 2 > 7 ? '几乎' : ''}每一行都把全部权重压在一个字上，softmax 饱和成了 one-hot（注意力熵塌缩）。注意力分数的尺度失控时就会这样，大学习率、缺归一化是常见诱因；塌缩后梯度几乎为 0，这些头很难再学回来。`); }
    if (A && A.vis) { const mx = Math.max(...A.vis.flat().map(Math.abs)); if (mx > 50) obs('激活爆炸', `训练后视觉 token 的数值涨到 ±${mx >= 1e4 ? Math.round(mx / 1e4) + ' 万' : mx >= 1000 ? Math.round(mx / 1000) + ' 千' : Math.round(mx)}（正常训练后在 ±10 以内），激活已经爆了，后面的层只能输出饱和的结果。`); }
    if (A && A.P && A.P.every(p => p[0] + p[1] < .02)) obs('概率给了别的字', '4 张图上「喵」「汪」的概率都接近 0：模型把概率压在了别的字上，连「该回答一个叫声」都没学到。');
    diag.append(h('div', { class: 'diag' + (miss.length ? ' bad' : ''), style: { gridTemplateColumns: miss.length ? 'repeat(auto-fit, minmax(300px, 1fr))' : '1fr', maxWidth: 'none', marginTop: '14px' } }, ...blocks));
  }
  render();
};
