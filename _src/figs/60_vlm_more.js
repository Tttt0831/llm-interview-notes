/* 图 6.1　对比学习：CLIP 的 softmax 与 SigLIP 的 sigmoid（示意数值） */
FIG.contrast = (st, fig) => {
  const imgs = [['cat512', '猫'], ['dog512', '狗'], ['eye', '猫眼特写']];
  const caps = ['一只蓝眼睛的虎斑猫', '一只德国牧羊犬幼犬', '一只蓝色猫眼的特写'];
  const S0 = [[.31, .12, .22], [.10, .29, .07], [.24, .06, .33]];  // 余弦相似度（示意）
  const t = 30, b = -8;                                               // CLIP 温度倒数 / SigLIP 偏置（示意）
  const g = h('div', { class: 'grid', style: { gridTemplateColumns: '92px repeat(3, 150px)', rowGap: '6px', columnGap: '8px' } });
  g.append(h('span'), ...caps.map((c, j) => h('div', { class: 'th', style: { whiteSpace: 'normal' } }, `文本 ${j + 1}`, h('small', null, c))));
  const cellsC = [], cellsS = [];
  imgs.forEach(([src, lab], i) => {
    const pic = src === 'eye' ? patchZoom() : img(src, { style: { width: '64px', height: '64px', borderRadius: '3px' } });
    g.append(h('div', { class: 'vstack', style: { alignItems: 'center' } }, pic, h('span', { class: 'note' }, `图 ${i + 1}`)));
    S0[i].forEach((s, j) => {
      const c = h('div', { class: 'cell c', style: { height: '64px', flexDirection: 'column', borderRadius: '4px', border: i === j ? '2px solid var(--accent)' : '1px solid var(--line)' } });
      g.append(c); cellsC.push([c, i, j, s]);
    });
  });
  function patchZoom() { const cv = h('canvas', { width: 48, height: 48, style: { width: '64px', height: '64px', borderRadius: '3px' } }); const im = new Image(); im.onload = () => cv.getContext('2d').drawImage(im, 140, 200, 120, 120, 0, 0, 48, 48); im.src = DATA.img.cat512; return cv; }
  const info = h('div', { class: 'note', style: { maxWidth: '360px' } });
  function show(k) {
    const sm = (arr) => { const m = Math.max(...arr), e = arr.map(x => Math.exp(x - m)), z = e.reduce((a, c) => a + c, 0); return e.map(x => x / z); };
    for (const [c, i, j, s] of cellsC) {
      let txt, a;
      if (k === 0) { txt = `cos = ${fmt(s, 2)}`; a = (s - .05) / .3; }
      else if (k === 1) { const p = sm(S0[i].map(x => x * t))[j]; txt = `行 softmax ${pct(p, 0)}`; a = p; }
      else if (k === 2) { const p = sm(S0.map(r => r[j] * t))[i]; txt = `列 softmax ${pct(p, 0)}`; a = p; }
      else { const p = 1 / (1 + Math.exp(-(s * t + b))); txt = `σ = ${pct(p, 0)}`; a = p; }
      c.innerHTML = ''; c.append(h('span', { class: 'num' }, txt)); c.style.background = css(seqc(Math.max(0, Math.min(1, a)) * .85, i === j ? [138, 43, 31] : [90, 100, 110]));
      c.style.color = a > .55 ? '#fff' : 'var(--ink)';
    }
    info.innerHTML = ['每个格子是图像向量与文本向量的余弦相似度（两边都先归一化）。对角线是配对的图文，其余都是不配对的「负样本」。',
      'CLIP 按行做 softmax：图 1 要在 3 段文本里把概率集中到自己的描述上，交叉熵只看对角线那一格。分母包含同一批次的所有文本，批次越大，负样本越多。',
      '再按列做一次 softmax（文本找图），两个方向的损失取平均。注意「猫」和「猫眼特写」相似度本来就高，它们互相是困难负样本。',
      'SigLIP 改成每格独立的二分类：对角线标签 1，其他标签 0，用 sigmoid 加交叉熵。不需要整行整列归一化，大批次可以分块计算，不必把全部特征汇总到一张卡上。'][k];
  }
  st.append(h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '28px' } }, g, info));
  return { step: k => show(k) };
};

/* 图 7.1　分辨率与 token 数 */
FIG.tokenBudget = (st) => {
  const sl = h('input', { type: 'range', min: 7, max: 56, value: 16, style: { width: '300px' } });
  const out = h('div'), pic = h('div');
  function upd() {
    const g = +sl.value, side = g * 32, patches = (g * 2) ** 2, toks = g * g;
    pic.innerHTML = ''; pic.append(photoGrid('cat512', 200, { grid: g, mark: [] }));
    const base = 1024 ** 2;
    out.innerHTML = '';
    out.append(h('table', { class: 't', style: { margin: 0 } },
      h('tr', null, h('th', null, '输入边长'), h('td', { class: 'num' }, `${side} × ${side}`)),
      h('tr', null, h('th', null, 'ViT 图块数'), h('td', { class: 'num' }, `${2 * g} × ${2 * g} = ${patches.toLocaleString()}`)),
      h('tr', null, h('th', null, '进入语言模型的 token'), h('td', { class: 'num' }, `${g} × ${g} = ${toks.toLocaleString()}`)),
      h('tr', null, h('th', null, 'ViT 注意力计算量（相对 512²）'), h('td', { class: 'num' }, `× ${fmt(patches ** 2 / base, 2)}`)),
      h('tr', null, h('th', null, '语言模型 KV 缓存（第 4 章：112 KB/token）'), h('td', { class: 'num' }, `${fmt(toks * 112 / 1024, 1)} MB`))));
  }
  sl.addEventListener('input', upd); upd();
  st.append(h('div', { class: 'calc', style: { marginBottom: '10px' } }, h('span', { class: 'lbl' }, '拖动改变输入分辨率（每格 = 1 个视觉 token = 32×32 像素）'), sl),
    h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '28px' } }, pic, out));
};

/* 图 7.2　M-RoPE 的频率分配：Qwen2-VL 分段，Qwen3-VL 交错 */
FIG.mrope = (st) => {
  const col = { t: '#8a2b1f', h: '#2f62a8', w: '#c26a12' };
  const rowOf = (arr, title, note) => h('div', { class: 'vstack', style: { marginBottom: '10px' } }, h('span', { class: 'lbl' }, title),
    h('div', { style: { display: 'flex', gap: '1px' } }, ...arr.map((a, i) => h('span', { title: `第 ${i} 对频率 → ${a}`, style: { width: '13px', height: '22px', background: col[a], opacity: .35 + .65 * (1 - i / 64) } }))),
    h('span', { class: 'note' }, note));
  const q2 = [...Array(64)].map((_, i) => i < 16 ? 't' : i < 40 ? 'h' : 'w');
  const q3 = [...Array(64)].map((_, i) => i >= 60 ? 't' : ['t', 'h', 'w'][i % 3]);
  st.append(rowOf(q2, 'Qwen2-VL / 2.5-VL：分段 [16, 24, 24]', '时间轴只拿到最高频的 16 对，宽、高拿到低频。长视频里时间跨度大，却没有低频可用。'),
    rowOf(q3, 'Qwen3-VL：交错 [24, 20, 20]', 't、h、w 轮流分配，每个轴都同时覆盖高频和低频（最后 4 对给了 t）。'),
    h('div', { class: 'calc', style: { gap: '18px', fontSize: '12.5px' } }, ...Object.entries({ t: '时间 t', h: '高 h', w: '宽 w' }).map(([k, v]) => h('span', null, h('span', { class: 'sw', style: { background: col[k] } }), v)), h('span', { class: 'note' }, '颜色越深频率越高（转得越快），从左到右频率递减')));
};

/* 图 9.1　梯度 × 输入，以及遮挡实验 */
function maskThumb(photo, drop, size = 46) {
  // 照片上把被替换的视觉 token 盖成灰色
  const wrap = h('div', { style: { position: 'relative', width: size + 'px', height: size + 'px', flex: 'none' } }, img(photo, { style: { width: size + 'px', height: size + 'px', display: 'block', borderRadius: '2px' } }));
  const cv = h('canvas', { width: 16, height: 16, style: { position: 'absolute', inset: 0, width: size + 'px', height: size + 'px', imageRendering: 'pixelated' } });
  const g = cv.getContext('2d'); g.fillStyle = 'rgba(225,222,215,.92)';
  for (const i of drop) g.fillRect(i % 16, Math.floor(i / 16), 1, 1);
  wrap.append(cv);
  return wrap;
}
FIG.saliency = (st) => {
  const maps = h('div', { class: 'calc', style: { gap: '34px', alignItems: 'flex-start' } });
  const abl = h('div', { class: 'calc', style: { gap: '40px', alignItems: 'flex-start' } });
  for (const v of ['cat', 'dog']) {
    const n = ND('vlm.' + v), s = n.sal.map(x => Math.max(0, -x)), A = n.ablate, top = A.find(a => a.k === 'drop_top').idx;
    maps.append(h('div', { class: 'vstack', style: { alignItems: 'center' } },
      photoGrid(v + '512', 208, { grid: 16, lines: false, heat: { a: s, n: 16 }, mark: top.map(i => [Math.floor(i / 16), i % 16]) }),
      h('span', { class: 'note' }, `「${n.top[0].t}」${pct(n.top[0].p)}，损失 ${fmt(n.loss, 3)}`)));
    const all = [...Array(256).keys()], keep = idx => all.filter(i => !idx.includes(i));
    const icon = { base: [], drop_top: top, keep_top: keep(top), keep_center: keep(A.find(a => a.k === 'keep_center').idx), drop_center: A.find(a => a.k === 'drop_center').idx };
    const g = h('div', { style: { display: 'grid', gridTemplateColumns: '46px 170px 150px 52px', gap: '5px 8px', alignItems: 'center' } });
    for (const a of A) {
      const th = icon[a.k] ? maskThumb(v + '512', icon[a.k]) : h('div', { style: { width: '46px', height: '46px', display: 'grid', placeItems: 'center', fontSize: '11px', color: 'var(--dim)', border: '1px dashed var(--line2)', borderRadius: '2px' } }, '随机');
      g.append(th, h('span', { style: { fontSize: '13px' } }, a.name),
        h('div', null, h('div', { class: 'bar', style: { height: '12px', borderRadius: '2px', width: Math.max(1, a.p * 100) + '%', background: a.k === 'base' ? '#9aa3ab' : 'var(--accent)' } })),
        h('span', { class: 'num' }, pct(a.p)));
    }
    abl.append(h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `${v === 'cat' ? '猫' : '狗'}的照片：P(「${n.top[0].t}」)`), g));
  }
  const wrap = h('div', { class: 'gstack' }, at('0-0', null, maps), at('1-1', null, abl));
  for (const c of wrap.children) c.style.gridArea = '1/1';      // 两步叠在同一格，切换时版面不跳
  st.append(wrap);
};
