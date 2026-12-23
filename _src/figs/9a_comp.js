/* ===== 附录：组件图鉴 =====
   每个组件一张图：第 1 步是架构与形状，后面是它的基本性质，能算的都在浏览器里实际算。
   数据：Qwen3-VL-2B 的真实张量（词向量、第 20 层第 13 号头、输出 logits、RoPE 频率）；词向量类比用 bge-small-zh-v1.5 的真实向量。 */
const cpRow = (...kids) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, ...kids);
const cpPlus = t => h('span', { class: 'big-eq', style: { margin: '0 6px', fontSize: '14px' } }, t);
const cpSeed = s => { const r = RL.rng(s); return () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); };
// 英文版：词向量例子的中文词保留（它们是数据的键），显示时附英文释义
const cpEN = (window.__SITE__ || {}).lang === 'en';
const cpGL = { 国王: 'king', 女王: 'queen', 王子: 'prince', 公主: 'princess', 男人: 'man', 女人: 'woman', 男孩: 'boy', 女孩: 'girl', 父亲: 'father', 母亲: 'mother', 儿子: 'son', 女儿: 'daughter', 丈夫: 'husband', 妻子: 'wife', 哥哥: 'big bro', 姐姐: 'big sis', 弟弟: 'little bro', 妹妹: 'little sis', 爷爷: 'grandpa', 奶奶: 'grandma', 叔叔: 'uncle', 阿姨: 'aunt', 演员: 'actor', 女演员: 'actress', 先生: 'mister', 女士: 'madam', 北京: 'Beijing', 中国: 'China', 东京: 'Tokyo', 日本: 'Japan', 巴黎: 'Paris', 法国: 'France', 伦敦: 'London', 英国: 'UK', 柏林: 'Berlin', 德国: 'Germany', 首尔: 'Seoul', 韩国: 'Korea', 猫: 'cat', 狗: 'dog', 小猫: 'kitten', 小狗: 'puppy', 喵: 'meow', 汪: 'woof', 牛: 'cow', 小牛: 'calf', 羊: 'sheep', 小羊: 'lamb', 鸡: 'chicken', 小鸡: 'chick', 走: 'walk', 走了: 'walked', 跑: 'run', 跑了: 'ran', 吃: 'eat', 吃了: 'ate', 大: 'big', 更大: 'bigger', 小: 'small', 更小: 'smaller', 好: 'good', 更好: 'better', 冷: 'cold', 热: 'hot', 白天: 'day', 黑夜: 'night', 春天: 'spring', 夏天: 'summer', 医生: 'doctor', 护士: 'nurse', 老师: 'teacher', 学生: 'student' };
const cpW = w => cpEN && cpGL[w] ? `${w} ${cpGL[w]}` : w;
const cpMat = (M, f = 2, o = {}) => cube({ w: o.w || M[0].length * (o.cw || 34), hgt: M.length * 16, d: 8, rows: M.map(r => ({ t: r.map(x => typeof x === 'string' ? x : fmt(x, f)).join('  '), fill: o.fill || '#eef1f5' })), dims: o.dims || {} });

/* A1 分词器 */
FIG.cpToken = (st, fig) => {
  const C = ND('llm.cat');
  st.append(cpRow(
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '文本'), h('span', { class: 'tok', style: { fontSize: '13px' } }, '一只小猫的叫声是“')),
    link('分词器', 'BPE · 词表 151,936', { kind: 'emb' }),
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '7 个 token'), tokCube(C.toks, { w: 50, rh: 17 })),
    link('查词表', '字符串 → 编号', { kind: 'op' }),
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '编号 ids'), cube({ w: 64, hgt: C.toks.length * 17, d: 10, rows: C.ids.map(i => ({ t: String(i), fill: '#f1eef8' })) })),
    h('span', { class: 'note', style: { marginLeft: '16px', maxWidth: '340px' } }, '分词器不是神经网络，是训练前用 BPE 从语料里统计出的一张合并表（图 1.2）。模型从这里开始只认编号。')));
};

/* A2 词嵌入 */
FIG.cpEmbed = (st, fig) => {
  const C = ND('llm.cat'), X = T('llm.cat.x'), Wd = ND('words'), WV = T('words.vec'), idx = Object.fromEntries(Wd.list.map((w, i) => [w, i]));
  const wv = w => WV.a.subarray(idx[w] * 512, (idx[w] + 1) * 512);
  const row = cpRow(
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '编号 ids'), cube({ w: 60, hgt: 7 * 17, d: 10, rows: C.ids.map(i => ({ t: String(i), fill: '#f1eef8' })) })),
    link('查表 E', '[151,936, 2048] · 可训练', { kind: 'emb', attrs: { 'data-f': '0' } }),
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '词向量 x'), cube({ w: 110, hgt: 7 * 17, d: 10, tex: texURL(X.a, 7, 2048, { maxC: 96, scale: X.ds }), lrows: C.toks, dims: { w: '2048' } })),
    h('span', { class: 'note', style: { marginLeft: '16px', maxWidth: '300px' } }, '每个编号取出嵌入表的一行。贴图是本书模型对这句话真实取出的 7 行（每行等距取 96 维显示）。'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('x<sub>i</sub> = E[id<sub>i</sub>]　⇔　x = onehot(ids) · E　（[7, 151,936] × [151,936, 2048] = [7, 2048]）'),
    ipNote('查表就是 one-hot 向量乘矩阵，只是不必真的做乘法。E 和其他权重一起训练，本模型有 151,936 × 2048 ≈ 3.1 亿个参数，还和输出头共用同一个矩阵（A8）。训练前它是随机数；训练后，意思相近的词会落在相近的方向上，下面几步看这个性质。'))));
  {
    const box = h('div'), keys = Object.keys(Wd.neigh);
    const draw = i => { const w = keys[i]; box.innerHTML = ''; box.append(barRows(Wd.neigh[w].map(([t, s]) => ({ t: cpW(t), v: s, c: '#4f7fd9' })), { f: v => fmt(v, 3), lw: cpEN ? 110 : 60, bw: cpEN ? 210 : 260, max: 1 })); };
    draw(0);
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '和谁最像（余弦相似度）'), seg(keys.map(cpW), draw, 0)), box),
      ipNote('余弦 = 两个单位向量的点积，越接近 1 方向越一致。「猫」最近的是「喵」「小猫」，其次是「狗」：同一类事物聚在一起。这些是 bge-small-zh 对单个词编码后的真实向量（本书的 Qwen 模型没有保存完整词表），性质相同。', '360px'))));
  }
  {
    const box = h('div'), T_ = Wd.tests;
    const draw = i => {
      const t = T_[i], hit = t.res[0][0] === t.t;
      const v = (w, s) => h('div', { class: 'citem' }, h('div', { class: 'cn' }, `${s}${cpW(w)}`), vslab(wv(w), { w: 120, hgt: 14, maxC: 96, scale: .2 }));
      box.innerHTML = '';
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } },
        h('div', { class: 'calc', style: { gap: '4px', flexWrap: 'nowrap' } }, v(t.a, ''), cpPlus('−'), v(t.b, ''), cpPlus('+'), v(t.c, ''), cpPlus('≈'), h('span', { class: 'tok', style: { fontSize: '14px', background: hit ? '#e6f2e7' : '#fbe9e9' } }, `${cpW(t.res[0][0])}　${hit ? '✓' : '✗（期望「' + cpW(t.t) + '」）'}`)),
        barRows(t.res.map(([w, s]) => ({ t: cpW(w), v: s, c: w === t.t ? '#2b8a3e' : '#b9c2cb', hi: w === t.t })), { f: v => fmt(v, 3), lw: cpEN ? 120 : 70, bw: cpEN ? 210 : 260, max: 1 })));
    };
    const names = T_.map(t => cpEN ? `${t.a}−${t.b}+${t.c}  (${cpGL[t.a]} − ${cpGL[t.b]} + ${cpGL[t.c]})` : `${t.a}−${t.b}+${t.c}`);
    const sel = h('select', { style: { font: '13px var(--sans)', padding: '3px 6px' }, onchange: e => draw(+e.target.value) }, ...names.map((n, i) => h('option', { value: i }, n)));
    draw(0);
    const hit = T_.filter(t => t.res[0][0] === t.t).length;
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '选一组类比'), sel), box),
      ipNote(`把 a − b + c 归一化，在全部 ${Wd.list.length} 个词里找余弦最大的（排除 a、b、c 本身）。「国王 − 男人 + 女人」第一名正是「女王」。这说明「男 → 女」在向量空间里近似是一个固定的方向，可以加到别的词上。但它只是大致成立：这里 14 组只有 ${hit} 组命中第一名，「王子 − 男孩 + 女孩」得到的是「女王」而不是「公主」。经典的类比结果来自 word2vec（2013）这类静态词向量。`, '360px'))));
  }
  {
    const P = Wd.pca, all = P.flatMap(p => [p.pm, p.pf]), xs = all.map(a => a[0]), ys = all.map(a => a[1]);
    const W = cpEN ? 520 : 420, H = 260, pad = 30, x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X = x => (cpEN ? 110 : pad) + (x - x0) / (x1 - x0) * (W - 2 * pad - (cpEN ? 160 : 0)), Y = y => H - pad - (y - y0) / (y1 - y0) * (H - 2 * pad);
    const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    svg.innerHTML = '<defs><marker id="cpah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#c26a12"/></marker></defs>';
    add('rect', { x: 0, y: 0, width: W, height: H, fill: '#fbfaf7', stroke: '#e4e1d8' });
    P.forEach(p => { add('line', { x1: X(p.pm[0]), y1: Y(p.pm[1]), x2: X(p.pf[0]), y2: Y(p.pf[1]), stroke: '#c26a12', 'stroke-width': 1.6, 'marker-end': 'url(#cpah)', 'stroke-opacity': .75 });
      add('circle', { cx: X(p.pm[0]), cy: Y(p.pm[1]), r: 3.5, fill: '#2f62a8' }); add('circle', { cx: X(p.pf[0]), cy: Y(p.pf[1]), r: 3.5, fill: '#c0392b' });
      if (!cpEN) { add('text', { x: X(p.pm[0]) + 5, y: Y(p.pm[1]) - 5, 'font-size': 12, fill: '#2f62a8' }, p.m); add('text', { x: X(p.pf[0]) + 5, y: Y(p.pf[1]) - 5, 'font-size': 12, fill: '#c0392b' }, p.f); } });
    if (cpEN) {   // 英文标签更长：每个标签试四个位置，取第一个不和已放标签、点重叠的
      const boxes = P.flatMap(p => [p.pm, p.pf].map(a => [X(a[0]) - 4, Y(a[1]) - 4, X(a[0]) + 4, Y(a[1]) + 4]));
      const est = t => [...t].reduce((s, c) => s + (c.charCodeAt(0) > 255 ? 12 : 6.6), 0);
      const lab = (a, txt, fill, left) => {
        const x = X(a[0]), y = Y(a[1]), w = est(txt), R = [5, -5], L = [-5 - w, -5], RB = [5, 15], LB = [-5 - w, 15];
        const cands = left ? [L, R, LB, RB] : [R, L, RB, LB], box = ([dx, dy]) => [x + dx, y + dy - 11, x + dx + w, y + dy + 2];
        const ok = c => { const b = box(c); return b[0] > 2 && b[2] < W - 2 && !boxes.some(q => b[0] < q[2] && b[2] > q[0] && b[1] < q[3] && b[3] > q[1]); };
        const c = cands.find(ok) || cands[0]; boxes.push(box(c));
        add('text', { x: x + c[0], y: y + c[1], 'font-size': 12, fill }, txt);
      };
      P.forEach(p => { lab(p.pf, cpW(p.f), '#c0392b', true); lab(p.pm, cpW(p.m), '#2f62a8', false); });
    }
    ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, svg,
      ipNote('把 8 对「男—女」词的 512 维向量用主成分分析投到二维（真实计算）。箭头从男性词指向对应的女性词，大多朝同一个方向（向左）、长度相近：这就是上一步类比能成立的原因。「a − b + c」等于把 c 沿着「b → a」的那条箭头平移。', '340px'))));
  }
  ins.append(at('4-4', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`任意两个词的平均余弦 = ${fmt(Wd.mean_cos, 3)}（如果方向均匀分布应接近 0）；「医生」最近的是「${Wd.neigh['医生'][0][0]}」（${fmt(Wd.neigh['医生'][0][1], 3)}）`),
    ipNote('两个容易被忽略的性质。① 各向异性：训练后的词向量并不均匀铺满空间，而是挤在一个锥里，所以任意两个词的余弦都偏高，直接拿原始余弦做相似度要小心（常用的修正是减均值或标准化）。② 表面形式的偏差：「医生」和「先生」共享「生」字，就被判得很像。子词模型里，拼写、字形相同的 token 会互相靠近，而且出现次数少的 token 训练得不充分，向量质量差。'))));
  st.append(row, ins);
};

/* A3 位置编码 RoPE */
FIG.cpRope = (st, fig) => {
  const inv = ND('llm.meta').inv_freq, P = inv.length, d = 2 * P, g = cpSeed(7);
  const q = Array.from({ length: d }, g), k = Array.from({ length: d }, g);
  const rot = (v, pos) => { const o = v.slice(); for (let i = 0; i < P; i++) { const a = pos * inv[i], c = Math.cos(a), s = Math.sin(a); o[i] = v[i] * c - v[i + P] * s; o[i + P] = v[i] * s + v[i + P] * c; } return o; };
  const sc = (m, n) => rot(q, m).reduce((s, x, i) => s + x * rot(k, n)[i], 0) / Math.sqrt(d);
  const row = cpRow(
    h('div', { class: 'vstack', style: { gap: '4px' } }, cubeItem('q（位置 m）', { w: 64, hgt: 12, d: 6, fill: 'var(--q)', dims: { w: '128' } }), cubeItem('k（位置 n）', { w: 64, hgt: 12, d: 6, fill: 'var(--k)', dims: { w: '128' } })),
    link('RoPE', '第 i 对转 pos · θ<sub>i</sub> 弧度', { kind: 'op', attrs: { 'data-f': '0' } }),
    h('div', { class: 'vstack', style: { gap: '4px' } }, cubeItem('R<sub>m</sub> q', { w: 64, hgt: 12, d: 6, fill: '#a9d4b1', dims: { w: '128' } }), cubeItem('R<sub>n</sub> k', { w: 64, hgt: 12, d: 6, fill: '#9fc3ee', dims: { w: '128' } })),
    link('点积', '', { kind: 'op' }),
    h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, '(R<sub>m</sub>q)·(R<sub>n</sub>k) = q·R<sub>n−m</sub>k'));
  row.lastChild.innerHTML = '(R<sub>m</sub>q)·(R<sub>n</sub>k) = q · R<sub>n−m</sub> k';
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('每两维 (a, b) 组成一个平面：a′ = a cos φ − b sin φ，b′ = a sin φ + b cos φ，φ = pos · θ<sub>i</sub>，θ<sub>i</sub> = base<sup>−2i/128</sup>'),
    ipNote(`位置不是加到向量上，而是把 q、k 按位置旋转；v 不旋转。本模型 base ≈ 5 × 10<sup>6</sup>，64 个平面的频率从 1 到 ${inv[P - 1].toExponential(1)}（真实频率表）。旋转不改变向量长度，只改变方向。`))));
  {
    const pairs = [[5, 2], [105, 102], [3005, 3002], [5, 4], [500, 2]];
    const g4 = h('div', { class: 'gridt', style: { gridTemplateColumns: 'auto auto auto' } }, h('span', { class: 'h' }, '(m, n)'), h('span', { class: 'h' }, 'n − m'), h('span', { class: 'h' }, '分数 q·k / √128'));
    pairs.forEach(([m, n]) => g4.append(h('b', null, `(${m}, ${n})`), h('span', { class: 'num' }, n - m), h('span', { class: 'num' }, fmt(sc(m, n), 4))));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, g4,
      ipNote('同一对随机的 q、k（128 维），放在不同位置上。前三行相对距离都是 −3，分数完全相同（浮点误差内）；距离变了分数才变。这就是「RoPE 只编码相对位置」：两次旋转相乘后只剩 R<sub>n−m</sub>。所以训练时见过的「隔 3 个 token」在任何地方都通用。', '420px'))));
  }
  {
    const base1 = Array.from({ length: P }, (_, i) => Math.pow(10000, -2 * i / d));
    const S = (fr, D) => fr.reduce((s, t) => s + Math.cos(D * t), 0) / P;
    const xs = [...Array(201).keys()].map(i => i * 20);
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      ipPlot({ w: 360, h: 180, xr: [0, 4000], yr: [-.2, 1], xt: [0, 2000, 4000], yt: [0, .5, 1], xl: '相对距离（token）', yl: '同向 q、k 的点积（归一化）',
        series: [{ x: xs, y: xs.map(D => S(base1, D)), c: '#9aa3ab', label: 'base 10⁴', lx: 30, ldy: -6 }, { x: xs, y: xs.map(D => S(inv, D)), c: '#8a2b1f', label: '本模型 5×10⁶', lx: 150, ldy: -8 }] }),
      ipNote('远程衰减：取 q = k（方向完全一致），距离越远，各平面转过的角度越不一致，点积平均下来越小。于是同样的内容，离得近的 token 天然拿到更高的分数。base 越大，频率越低，衰减越慢，能照顾更长的上下文（第 25 章的外推就是在调这些频率）。', '330px'))));
  }
  st.append(row, ins);
};

/* A4 归一化 */
FIG.cpNorm = (st, fig) => {
  const X = T('llm.cat.x'), x = Array.from(X.a.subarray(2 * 2048, 3 * 2048));
  const rms = v => Math.sqrt(v.reduce((s, a) => s + a * a, 0) / v.length);
  const RN = v => { const r = rms(v); return v.map(a => a / r); }, LN = v => { const m = v.reduce((s, a) => s + a, 0) / v.length, sd = Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length); return v.map(a => (a - m) / sd); };
  const row = cpRow(
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, 'x「猫」（真实）'), vslab(Float32Array.from(x), { w: 150, maxC: 96 })),
    link('RMSNorm', 'x / rms(x) ⊙ γ', { kind: 'norm', attrs: { 'data-f': '0' } }),
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '输出（γ = 1）'), vslab(Float32Array.from(RN(x)), { w: 150, maxC: 96 })));
  const f5 = v => v.slice(0, 5).map(a => fmt(a, 3)).join(', ');
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('RMSNorm(x) = x / √(mean(x²) + ε) ⊙ γ　　LayerNorm(x) = (x − mean(x)) / √(var(x) + ε) ⊙ γ + β'),
    ipNote(`本模型每层用两次 RMSNorm（注意力前、MLP 前），QK-Norm 在每个头的 q、k 上再做一次。这个「猫」的词向量 rms = ${fmt(rms(x), 4)}，归一化后 rms = 1：只调整长度，不改变方向。γ 是每一维一个可学习的缩放。`))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`RMSNorm(x) 前 5 维：${f5(RN(x))}`, '12.5px'), ipEq(`RMSNorm(10x)：　　${f5(RN(x.map(a => 10 * a)))}　→ 不变`, '12.5px'),
    ipEq(`RMSNorm(x + 0.05)：${f5(RN(x.map(a => a + .05)))}　→ 变了`, '12.5px'), ipEq(`LayerNorm(x + 0.05) 与 LayerNorm(x)：${f5(LN(x.map(a => a + .05)))} ／ ${f5(LN(x))}　→ 不变`, '12.5px'),
    ipNote('尺度不变：输入整体放大缩小，RMSNorm 的输出不变，所以残差流的数值随层数变大时，每个子层看到的输入尺度仍然稳定。LayerNorm 还额外对整体平移不变（先减了均值）。RMSNorm 少减一次均值，计算更省，实践中效果相当，现在的大模型基本都用它。'))));
  st.append(row, ins);
};

/* A5 自注意力 */
FIG.cpAttn = (st, fig) => {
  const C = ND('llm.cat'), toks = C.toks, Wf = C.wfull, n = toks.length;
  // 一个查询头及其对应的 K、V 切片。只画少量节点，表示稠密的线性投影。
  const input = cubeItem('输入 x', { w: 43, hgt: n * 14, d: 10, fill: '#c9d9ef', dims: { h: n, w: 2048 } }, '', { 'data-f': '0' });
  const projections = h('div', { class: 'vstack', style: { gap: '12px' } });
  function project(letter, name) {
    const color = `var(--${letter})`, left = [5, 17, 29, 41], right = [9, 23, 37];
    const node = (x, y, fill) => `<circle cx="${x}" cy="${y}" r="3.4" fill="${fill}"/>`;
    const network = h('div', { 'aria-hidden': 'true', html:
      `<svg width="55" height="46" style="display:block" stroke="${color}">
        <g stroke-opacity=".42">${left.map(y => right.map(z => `<line x1="5" y1="${y}" x2="50" y2="${z}"/>`).join('')).join('')}</g>
        ${left.map(y => node(5, y, 'white')).join('')}${right.map(y => node(50, y, color)).join('')}
      </svg>` });
    const label = h('div', { style: { textAlign: 'center' } },
      h('b', { style: { color }, html: `W<sub>${letter.toUpperCase()}</sub> · ${name}` }),
      h('span', { style: { display: 'block', color: 'var(--sub)', marginTop: '4px' } }, '2048 → 128'));
    const layer = h('div', { class: 'net', style: { flexDirection: 'row', gap: '8px', padding: '6px', borderColor: color } }, network, label);
    const output = cubeItem(letter, { w: 28, hgt: 30, d: 6, fill: color, dims: { h: n, w: 128 } });
    projections.append(cpRow(layer, car(), output));
    fig.wire(input, layer, { color });
    return output;
  }
  const q = project('q', '查询'), k = project('k', '键'), v = project('v', '值');
  const score = net('q k<sup>T</sup> / √128 + 掩码', '', { kind: 'attn', attrs: { 'data-f': '1,2' } });
  const scores = cubeItem('分数', { w: 54, hgt: 54, d: 8, fill: '#e7d3cf', dims: { h: n, w: n } }, '', { 'data-f': '1,2' });
  const weights = cubeItem('权重 A', { w: 54, hgt: 54, d: 8, fill: '#f0d3aa', dims: { h: n, w: n } });
  const mix = net('A × v', '加权求和', { kind: 'op' });
  const result = cubeItem('输出 z', { w: 28, hgt: 42, d: 6, fill: '#c9d9ef', dims: { h: n, w: 128 } });
  const row = h('div', { style: { display: 'grid', width: 'max-content', alignItems: 'center',
    gridTemplateColumns: 'auto 38px auto 54px auto auto auto', gridTemplateRows: '2fr 1fr', rowGap: '6px' } });
  const place = (el, area) => { el.style.gridArea = area; row.append(el); };
  place(input, '1 / 1 / 3');
  place(projections, '1 / 3 / 3');
  place(cpRow(score, car(), scores, link('softmax', '每行和为 1', { kind: 'op' })), '1 / 5');
  place(weights, '1 / 6');
  place(mix, '2 / 6');
  place(cpRow(car(), result), '2 / 7');
  fig.wire(q, score, { to: 't', color: 'var(--q)' });
  fig.wire(k, score, { to: 'b', color: 'var(--k)' });
  fig.wire(weights, mix, { from: 'b', to: 't' });
  fig.wire(v, mix, { color: 'var(--v)' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('Attention(Q, K, V) = softmax(Q K<sup>T</sup> / √d + M) V　　M：因果掩码，未来位置为 −∞'),
    ipNote('q 表示「我在找什么」，k 表示「我能被怎样找到」，v 表示「被找到后交出什么」。每个位置对所有允许看的位置打分、归一化、加权求和。图 1.1 把一个头完整算过一遍，图 2.1 是一整层。'))));
  {
    const g = h('div', { style: { display: 'grid', gridTemplateColumns: `44px repeat(${n}, minmax(28px, 46px))`, maxWidth: '100%', gap: '2px', fontSize: '11.5px' } });
    g.append(h('span'), ...toks.map(t => h('span', { class: 'num', style: { textAlign: 'center', color: 'var(--sub)' } }, t)));
    Wf.forEach((r, i) => { g.append(h('span', { class: 'lbl', style: { textAlign: 'right', paddingRight: '4px' } }, toks[i]));
      r.forEach((v, j) => g.append(h('span', { class: 'num', style: { textAlign: 'center', borderRadius: '2px', padding: '2px 0', background: j > i ? '#f3f3f3' : css(seqc(Math.sqrt(v) * .85)), color: j > i ? '#bbb' : v > .3 ? '#fff' : '#333' } }, j > i ? '—' : fmt(v, 2)))); });
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', alignItems: 'flex-start' } }, g,
      ipNote('第 20 层第 13 号头的完整权重矩阵（真实）。行是查询，列是被看的位置。右上角是掩码挡住的「未来」：生成第 i 个 token 时还不知道后面是什么，训练时也不能偷看。每行和为 1；很多行把大量权重放在第一个 token 上，这是注意力汇（图 2.4）。最后一行「“」把 0.90 给了「猫」。', '360px'))));
  }
  {
    const g = cpSeed(3), D = 128, qv = Array.from({ length: D }, g), K = Array.from({ length: 7 }, () => Array.from({ length: D }, g));
    const raw = K.map(k => k.reduce((s, x, i) => s + x * qv[i], 0)), sm = v => RL.sm(v), sd = Math.sqrt(raw.reduce((s, x) => s + x * x, 0) / raw.length);
    const bars = (p, c) => barRows(p.map((v, i) => ({ t: 'k' + (i + 1), v, c })), { f: v => pct(v, 1), lw: 30, bw: 180, max: 1 });
    ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, `不除：分数的标准差 ${fmt(sd, 1)}`), bars(sm(raw), '#c0392b')),
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, `除以 √128：标准差 ${fmt(sd / Math.sqrt(D), 2)}`), bars(sm(raw.map(x => x / Math.sqrt(D))), '#2b8a3e')),
      ipNote('q、k 的每一维是均值 0、方差 1 的随机数时，点积是 128 个乘积的和，方差 = 128，标准差 ≈ 11.3。这么大的分数进 softmax，几乎全部权重都给了最大的那个（左），梯度接近 0，难以训练。除以 √d 把方差拉回 1（右），softmax 保持在有梯度的区域。', '300px'))));
  }
  {
    const A = [[1, 0], [0, 1], [1, 1]], perm = [2, 0, 1];
    const att = M => { const S = M.map(a => M.map(b => (a[0] * b[0] + a[1] * b[1]) / Math.SQRT2)); return S.map(r => { const w = RL.sm(r); return [0, 1].map(dd => w.reduce((s, x, j) => s + x * M[j][dd], 0)); }); };
    const O = att(A), Op = att(perm.map(i => A[i]));
    ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '18px', alignItems: 'center' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输入 a, b, c'), cpMat(A, 0)), cpPlus('→'), h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输出'), cpMat(O, 3)),
      h('span', { style: { width: '20px' } }),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '换成 c, a, b'), cpMat(perm.map(i => A[i]), 0)), cpPlus('→'), h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输出'), cpMat(Op, 3)),
      ipNote('不加位置编码、不加掩码时，把输入的顺序打乱，输出只是跟着按同样的方式打乱，每个 token 得到的结果完全一样（置换等变）。也就是说，注意力本身分不清「猫追狗」和「狗追猫」，所以必须加位置编码（A3）。这里 q = k = v = x，便于手算。', '300px'))));
  }
  st.append(row, ins);
};

/* A6 前馈层 SwiGLU */
FIG.cpMlp = (st, fig) => {
  const row = cpRow(
    cubeItem('x', { w: 70, hgt: 12, d: 6, fill: '#c9d9ef', dims: { w: '2048' } }, '', { 'data-f': '0' }),
    link('W<sub>gate</sub>、W<sub>up</sub>', '2048 → 6144（各一个）', { kind: 'lin' }),
    h('div', { class: 'vstack', style: { gap: '4px' } }, cubeItem('g', { w: 130, hgt: 12, d: 6, fill: '#f1dcc2', dims: { w: '6144' } }), cubeItem('u', { w: 130, hgt: 12, d: 6, fill: '#e7dcf1', dims: { w: '6144' } })),
    link('SiLU(g) ⊙ u', '逐元素', { kind: 'op', attrs: { 'data-f': '1' } }),
    link('W<sub>down</sub>', '6144 → 2048', { kind: 'lin' }),
    cubeItem('y', { w: 70, hgt: 12, d: 6, fill: '#d9e6c9', dims: { w: '2048' } }));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('FFN(x) = W<sub>down</sub> · ( SiLU(W<sub>gate</sub> x) ⊙ W<sub>up</sub> x )　　SiLU(z) = z · σ(z)'),
    ipNote('注意力在 token 之间搬运信息，前馈层在每个 token 内部加工，各个位置互不相干（可以并行、也可以对单个 token 单独算）。升到 3 倍宽再降回来；一路当「门」决定放多少，另一路是内容。'))));
  {
    const xs = [...Array(81).keys()].map(i => -4 + i * .1), sg = z => 1 / (1 + Math.exp(-z));
    const gelu = z => .5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + .044715 * z ** 3)));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      ipPlot({ w: 320, h: 180, xr: [-4, 4], yr: [-1, 4], xt: [-4, 0, 4], yt: [0, 2, 4], xl: 'z', series: [{ x: xs, y: xs.map(z => Math.max(0, z)), c: '#bbb', label: 'ReLU', lx: 70, ldy: -4 }, { x: xs, y: xs.map(gelu), c: '#4f7fd9', label: 'GELU', lx: 72, ldy: 14 }, { x: xs, y: xs.map(z => z * sg(z)), c: '#c26a12', label: 'SiLU', lx: 60, ldy: 16 }] }),
      ipNote('SiLU 处处光滑，负半轴有一个很浅的负区（最小约 −0.28），不会像 ReLU 那样一刀切成 0、让一部分神经元永远没有梯度。门控（GLU）让「放多少」由输入决定，同样的参数量下效果更好，LLaMA、Qwen 等都用 SwiGLU。', '330px'))));
  }
  ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
    barRows([{ t: '注意力', v: 12.58 }, { t: '前馈层', v: 37.75, hi: true }], { f: v => fmt(v, 1) + 'M', lw: 60, bw: 220 }),
    ipNote('本模型每层：注意力 4 个投影约 1260 万参数，前馈层 3 个矩阵约 3780 万，占一层的 3/4。研究发现前馈层像一张「键值表」：W<sub>gate</sub>、W<sub>up</sub> 的每一行检测某种输入模式（键），W<sub>down</sub> 的对应一列把相应的信息写回残差流（值），很多事实性知识存在这里。MoE（第 23 章）就是把这一块换成多个专家。', '420px'))));
  st.append(row, ins);
};

/* A7 残差连接 */
FIG.cpResid = (st, fig) => {
  const hIn = cubeItem('h', { w: 70, hgt: 12, d: 6, fill: '#c9d9ef', dims: { w: '2048' } }), sub = net('子层 F', 'RMSNorm → 注意力 / 前馈', { kind: 'attn' }), plus = h('span', { class: 'big-eq', style: { padding: '2px 10px', fontSize: '16px' } }, '+');
  const hOut = cubeItem('h′ = h + F(h)', { w: 70, hgt: 12, d: 6, fill: '#c9d9ef', dims: { w: '2048' } });
  const row = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '30px' } }, hIn, car(), sub, car(), plus, car(), hOut);
  fig.wire(hIn, plus, { from: 't', to: 't', label: '恒等路径：原样相加', color: '#2b8a3e' });
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('h′ = h + F(RMSNorm(h))　（Pre-Norm：先归一化再进子层，结果加回原来的 h）'),
    ipNote('每个子层只负责算一个「增量」，原来的信息一直沿着残差流往上传。一层有两次：注意力一次，前馈一次。28 层叠起来，最后一层看到的是所有子层增量的总和。'))));
  {
    const L = 28, xs = [...Array(L + 1).keys()];
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      ipPlot({ w: 320, h: 180, xr: [0, L], yr: [-5, 1], xt: [0, 14, 28], yt: [-4, -2, 0], ytf: v => '10^' + v, xl: '往回传了几层', yl: '梯度的相对大小',
        series: [{ x: xs, y: xs.map(l => l * Math.log10(.7)), c: '#c0392b', label: '没有残差', lx: 18, ldy: -6 }, { x: xs, y: xs.map(l => l * Math.log10(1.01)), c: '#2b8a3e', label: '有残差', lx: 24, ldy: -6 }] }),
      ipNote('∂h′/∂h = I + ∂F/∂h：梯度至少能沿着恒等项 I 原样传回去。没有残差时，梯度要连乘每一层的雅可比，若每层把它缩小到 0.7 倍，28 层后只剩约 10<sup>−4</sup>（示意数值）。所以残差是深层网络能训练的前提；Pre-Norm 让这条恒等路径不被归一化打断，训练更稳定。', '330px'))));
  }
  st.append(row, ins);
};

/* A8 输出头与 softmax */
FIG.cpHead = (st, fig) => {
  const G = ND('gen.logits'), toks = G.t.slice(0, 6), lg = G.lg, top = ND('llm.cat').top.slice(0, 6), p40 = RL.sm(lg)[0];
  const row = cpRow(
    cubeItem('最后一行 h', { w: 70, hgt: 12, d: 6, fill: '#c9d9ef', dims: { w: '2048' } }, '', { 'data-f': '0' }),
    link('RMSNorm', '', { kind: 'norm' }), link('× E<sup>T</sup>', '与嵌入共用 · 2048 → 151,936', { kind: 'emb', attrs: { 'data-f': '0,2' } }),
    cubeItem('logits', { w: 150, hgt: 12, d: 6, fill: '#f1dcc2', dims: { w: '151,936' } }, '', { 'data-f': '1,2' }),
    link('softmax(z / T)', '', { kind: 'op', attrs: { 'data-f': '1' } }),
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '前 6 名（真实）'), probCube(top.map(x => x.t), top.map(x => x.p), { w: 56, rh: 15 })));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq('logits = E · RMSNorm(h)　　p = softmax(logits) ，p<sub>i</sub> = e<sup>z<sub>i</sub></sup> / Σ<sub>j</sub> e<sup>z<sub>j</sub></sup>'),
    ipNote('输出头把最后一个位置的 2048 维向量变成词表上 151,936 个分数。本模型的输出头直接复用嵌入矩阵 E（权重共享），省下 3.1 亿个参数，也让「输入时像的词，输出时也像」。'))));
  {
    const box = h('div');
    const draw = Tm => { box.innerHTML = ''; const p = RL.sm(lg.map(z => z / Tm)).slice(0, 6); box.append(probCube(toks, p, { w: 64, rh: 17 })); };
    draw(1);
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '24px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, seg(['T = 0.5', 'T = 1', 'T = 2'], i => draw([.5, 1, 2][i]), 1), box),
      ipNote('温度 T：分数先除以 T 再 softmax。T < 1 拉大差距，更确定（T → 0 就是贪心取最大）；T > 1 拉平，更随机（T → ∞ 接近均匀）。这里用「一只小猫的叫声是“」之后真实的前 40 个 logits 归一化演示。', '360px'))));
  }
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    ipEq(`softmax(z + c) = softmax(z)：前 40 个分数归一化后「喵」= ${pct(p40, 2)}；每个分数都加 100 后「喵」= ${pct(RL.sm(lg.map(z => z + 100))[0], 2)}`),
    ipNote('平移不变带来两个实用结论：① 实现时先减去最大值再取指数，避免溢出，结果不变；② 只有分数之间的差有意义，单看某个 logit 的绝对值说明不了什么。训练用的交叉熵就是 −log p<sub>正确答案</sub>，通常和 softmax 合在一起用 log-sum-exp 稳定地计算。'))));
  st.append(row, ins);
};

/* B1 切块嵌入 */
FIG.cpPatch = (st, fig) => {
  const row = cpRow(
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '512 × 512'), photoGrid('cat512', 96, { grid: 32 })),
    link('切块', '16 × 16 · 复制成 2 帧', { kind: 'op' }),
    cubeItem('图块', { w: 46, hgt: 52, d: 10, fill: '#d9e3ee', dims: { h: '1024', w: '1536' } }, '每块 16·16·3·2 = 1536 个数'),
    link('W<sub>patch</sub>', '1536 → 1024', { kind: 'lin', attrs: { 'data-f': '0,1' } }),
    cubeItem('视觉 token', { w: 46, hgt: 52, d: 10, fill: '#c9d9ef', dims: { h: '1024', w: '1024' } }, '+ 位置'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, ipNote('ViT 把图像当成「一串图块」：512 / 16 = 32，32 × 32 = 1024 块；每块展平成 1536 个数（视频要按 2 帧一组，所以图片复制成 2 帧），乘同一个矩阵变成 1024 维。到这里，图像就和第 1 章的词向量一样，是「一行一个 token」的矩阵（图 5.1）。')));
  {
    const I = [[1, 2, 0, 1], [3, 1, 1, 0], [0, 2, 2, 1], [1, 0, 3, 2]], Wp = [.5, -1, 1, 0];
    const pv = (r, c) => [I[2 * r][2 * c], I[2 * r][2 * c + 1], I[2 * r + 1][2 * c], I[2 * r + 1][2 * c + 1]];
    const lin = [[0, 0], [0, 1]].map((_, r) => [0, 1].map(c => pv(r, c).reduce((s, x, i) => s + x * Wp[i], 0)));
    ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '16px', flexWrap: 'nowrap', alignItems: 'center' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '4 × 4 的图'), cpMat(I, 0)), cpPlus('→'),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '切成 4 块、展平'), cpMat([pv(0, 0), pv(0, 1), pv(1, 0), pv(1, 1)], 0)), cpPlus('×'),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, 'W（4 → 1）'), cpMat(Wp.map(x => [x]), 1)), cpPlus('='),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '2 × 2 输出'), cpMat(lin, 1)),
      ipNote('同一个 W 摆成 2 × 2 的卷积核、步长 2 做卷积，得到的正是这 4 个数：「切块 + 共享线性层」= 核大小和步长都等于块大小的卷积。所以实现里通常直接写成 Conv2d / Conv3d。', '280px'))));
  }
  st.append(row, ins);
};

/* B2 ViT、B4 拼接、B5 对比学习、B6 交叉注意力：架构图 */
FIG.cpVit = (st, fig) => {
  st.append(cpRow(
    cubeItem('视觉 token', { w: 46, hgt: 52, d: 10, fill: '#c9d9ef', dims: { h: '1024', w: '1024' } }, '+ 二维 RoPE'),
    link('双向自注意力', '没有因果掩码', { kind: 'attn' }), link('前馈层', '', { kind: 'mlp' }),
    h('span', { class: 'lbl', style: { margin: '0 8px' } }, '× 24 层'), car(),
    cubeItem('图块特征', { w: 46, hgt: 52, d: 10, fill: '#8fb0d6', dims: { h: '1024', w: '1024' } }, '交给连接器'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '300px' } }, '结构和语言模型的层几乎一样（A4–A7），区别是每个图块都能看到所有图块；位置用二维坐标 (行, 列)。图 5.1 的主成分着色可以看到，中间层的特征已经按眼睛、鼻子、背景分组。')));
};
FIG.cpSplice = (st, fig) => {
  st.append(cpRow(
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '文字 + 占位符'), tokCube(['<|vision_start|>', '<|image_pad|> ×256', '<|vision_end|>', '图里动物的…'], { w: 140, rh: 17 })),
    link('查表', '占位符查到 256 行相同的向量', { kind: 'emb' }),
    link('按位置替换', 'masked_scatter', { kind: 'op' }),
    cubeItem('输入序列', { w: 60, hgt: 70, d: 10, tex: texBands([[0, 3, '#e6eefa'], [3, 259, '#f1c9a7'], [259, 278, '#e6eefa']], 278), dims: { h: '278', w: '2048' } }, '视觉 token 带 (t, h, w) 坐标'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '280px' } }, '视觉 token 不需要词表编号：先用占位符占好位置，再把这 256 行整行换成连接器的输出（图 5.1 第 6、7 步）。位置由 M-RoPE 给出三个坐标（第 7 章）。')));
};
FIG.cpClip = (st, fig) => {
  st.append(cpRow(
    h('div', { class: 'vstack', style: { gap: '6px' } }, cpRow(h('span', { class: 'lbl', style: { width: '40px' } }, '图像'), link('图像编码器', 'ViT', { kind: 'enc' }), cubeItem('', { w: 70, hgt: 12, d: 6, fill: '#c9d9ef', dims: { w: '归一化' } })),
      cpRow(h('span', { class: 'lbl', style: { width: '40px' } }, '文字'), link('文本编码器', 'Transformer', { kind: 'llm' }), cubeItem('', { w: 70, hgt: 12, d: 6, fill: '#f1dcc2', dims: { w: '归一化' } }))),
    link('两两点积', '', { kind: 'op' }),
    cubeItem('N × N 相似度', { w: 64, hgt: 64, d: 8, tex: texURL(Float32Array.from({ length: 36 }, (_, i) => Math.floor(i / 6) === i % 6 ? 1 : -.4), 6, 6, { scale: 1 }) }, '对角线 = 配对的图文'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '280px' } }, '图和文被训练到同一个向量空间里，配对的靠近、不配对的远离（第 6 章）。所以零样本分类只要算图像向量和「一张猫的照片」「一张狗的照片」这些文字向量谁更像。')));
};
FIG.cpCross = (st, fig) => {
  st.append(cpRow(
    h('div', { class: 'vstack', style: { gap: '6px' } }, cubeItem('A 方：查询', { w: 40, hgt: 40, d: 8, fill: 'var(--q)', dims: { h: 'Nq', w: 'd' } }), cubeItem('B 方：键、值', { w: 40, hgt: 70, d: 8, fill: 'var(--k)', dims: { h: 'Nkv', w: 'd' } })),
    link('交叉注意力', 'softmax(Q<sub>A</sub>K<sub>B</sub><sup>T</sup>/√d) V<sub>B</sub>', { kind: 'attn' }),
    cubeItem('输出', { w: 40, hgt: 40, d: 8, fill: '#c9d9ef', dims: { h: 'Nq', w: 'd' } }, '行数 = 查询数'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '360px' } }, '查询来自一方，键和值来自另一方，输出的行数只由查询决定，所以不会让序列变长。Qwen-VL 的连接器（图 8.2）、Flamingo 和 Llama 3.2 Vision 的读图层、视频生成里 DiT 读文本，都是这一个公式。')));
};

/* B3 连接器 */
FIG.cpMerger = (st, fig) => {
  const row = cpRow(
    h('div', { class: 'citem' }, h('div', { class: 'cn' }, '相邻 2 × 2 个图块'), h('div', { class: 'vstack', style: { gap: '2px' } }, ...[0, 1, 2, 3].map(() => cube({ w: 44, hgt: 9, d: 6, fill: '#8fb0d6', dims: {}, padB: 1 })))),
    link('拼接', '4 × 1024 = 4096', { kind: 'op' }),
    link('MLP', '4096 → 4096 → 2048 · GELU', { kind: 'mlp', attrs: { 'data-f': '0' } }),
    cubeItem('1 个视觉 token', { w: 60, hgt: 12, d: 6, fill: 'var(--vis)', dims: { w: '2048' } }, '宽度 = 语言模型的宽度'),
    h('span', { class: 'note', style: { marginLeft: '14px', maxWidth: '300px' } }, '1024 个图块变成 256 个视觉 token：数量减到 1/4，宽度对齐语言模型（图 5.1 第 5 步把这个 MLP 单独画了出来）。'));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, ipNote('连接器（projector / merger）的任务只有两个：把视觉特征的宽度变成语言模型的宽度，决定最后给语言模型多少个视觉 token。')));
  ins.append(at('1-1', null, h('table', { class: 't compact', style: { margin: 0, maxWidth: '900px' } },
    h('tr', null, ...['做法', '代表', '一张 512 × 512 的图给多少 token', '特点'].map(t => h('th', null, t))),
    ...[['线性 / MLP 投影', 'LLaVA', '每个图块一个（576 个，336 px 图）', '最简单，保留所有空间细节，token 多'],
      ['2 × 2 合并 + MLP', 'Qwen2-VL 至 Qwen3-VL', '256（本书模型）', '固定 4 合 1，空间结构保留，主流做法'],
      ['可学习查询 + 交叉注意力', 'Qwen-VL（256 条）', '固定 256，与分辨率无关', '压缩强，但丢细节（图 8.2）'],
      ['Q-Former', 'BLIP-2（32 条）', '固定 32', '12 层、查询之间还做自注意力，参数多']].map(r => h('tr', null, ...r.map(c => h('td', null, c)))))));
  st.append(row, ins);
};
