/* 图 8.1　Qwen 视觉系列演进：同一条骨架（图像 → 视觉编码器 → 连接器 → 语言模型），点选某一代原地切换；
   与上一代相比改动的模块加粉框。下方是这一代的关键机制。都用同一张 512×512 的猫图对比 token 数。 */
FIG.qwenEvo = (st, fig) => {
  const G = [
    { img: 448, note: '缩放到 448×448（固定）', vit: ['ViT-bigG', '1.9B · 14 像素切块'], feat: ['1024', '1664'], conn: ['交叉注意力', '256 条可学习查询', 'attn'], tok: '256', llm: ['Qwen-7B', '一维 RoPE'], ch: ['conn'] },
    { img: 504, note: '对齐到 28 的倍数：504×504', vit: ['ViT · 675M', '二维 RoPE · 任意分辨率'], feat: ['1296', '1280'], conn: ['merger', '2×2 合并 · MLP', 'mlp'], tok: '324', llm: ['Qwen2', 'M-RoPE (t, h, w)'], ch: ['img', 'vit', 'conn', 'llm'] },
    { img: 504, note: '504×504（同上一代）', vit: ['ViT · 窗口注意力', '28 层窗口 + 4 层全局'], feat: ['1296', '1280'], conn: ['merger', '2×2 合并 · MLP', 'mlp'], tok: '324', llm: ['Qwen2.5', 'M-RoPE · 对齐绝对时间'], ch: ['vit', 'llm'] },
    { img: 512, note: '对齐到 32 的倍数：512×512', vit: ['ViT · SigLIP2 初始化', '16 像素切块 · 2D RoPE'], feat: ['1024', '1024'], conn: ['merger + DeepStack', '另取 ViT 第 5/11/17 层', 'mlp'], tok: '256', llm: ['Qwen3', '交错 M-RoPE · 前 3 层注入'], ch: ['vit', 'conn', 'llm'] },
    { img: 512, note: '512×512（同上一代）', vit: ['ViT', '结构同 Qwen3-VL'], feat: ['1024', '1024'], conn: ['merger', '去掉 DeepStack', 'mlp'], tok: '256', llm: ['Qwen3.5', 'Gated DeltaNet ×3 + 全注意力 ×1'], ch: ['conn', 'llm'] },
  ];
  const wrap = h('div', { class: 'gstack' });
  st.append(wrap);
  G.forEach((g, k) => {
    const f = key => g.ch.includes(key) ? String(k) : null;
    const sk = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'center' } },
      h('div', { class: 'citem', 'data-f': f('img') }, h('div', { class: 'cn' }, '图像'),
        cube({ w: 46, hgt: 46, d: 9, stack: [{ tex: 'cat512' }, { fill: '#58a55c' }, { fill: '#4f7fd9' }], dims: { h: String(g.img), w: String(g.img), d: '3' } }), h('div', { class: 'cnote' }, g.note)),
      car(), net(g.vit[0], g.vit[1], { kind: 'enc', stack: true, attrs: { 'data-f': f('vit') } }), car(),
      cubeItem('视觉特征', { w: 40, hgt: 48, fill: '#8fb0d6', dims: { h: g.feat[0], w: g.feat[1] } }, g.feat[0] + ' 个图块'),
      car(), net(g.conn[0], g.conn[1], { kind: g.conn[2], attrs: { 'data-f': f('conn') } }), car(),
      cubeItem('视觉 token', { w: 46, hgt: 26, fill: 'var(--vis)', dims: { h: g.tok, w: 'd' } }, g.tok + ' 个'),
      car(), net(g.llm[0], g.llm[1], { kind: 'llm', stack: true, attrs: { 'data-f': f('llm') } }), car(),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输出'), h('span', { style: { font: '700 24px var(--serif)', color: 'var(--accent)' } }, '喵')));
    const el = at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '12px' } }, sk, h('div', { class: 'insets', style: { marginTop: '4px' } }, h('div', null, PANEL[k]()))));
    el.style.gridArea = '1/1';
    wrap.append(el);
  });
};

const PANEL = [
  // Qwen-VL：一条查询怎样读完整张图（真实 ViT 第 11 层特征）
  () => {
    const q = ND('query');
    let k = 0;
    const box = h('div');
    const draw = () => {
      const it = q.items[k];
      box.innerHTML = '';
      box.append(h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
        h('div', { class: 'citem' }, h('div', { class: 'cn', style: { color: 'var(--q)' } }, '1 条查询 q'), vslab(Float32Array.from(it.q), { w: 90, dimw: '1024' })),
        link('与每个 k 打分', '余弦相似度 ÷ 0.1', { kind: 'attn' }),
        h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'lbl k' }, '1024 个图块的 k'), photoGrid('cat_pca_b11', 96, { lines: false })),
        link('softmax', '', { kind: 'op' }),
        h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'lbl' }, '1024 个权重'), photoGrid('cat512', 128, { lines: false, heat: { a: it.w, n: 32 }, mark: it.region.map(i => [Math.floor(i / 32), i % 32, 1, 1, '#2b8a3e']) })),
        link('Σ w·v', '', { kind: 'op' }),
        h('div', { class: 'citem' }, h('div', { class: 'cn', style: { color: 'var(--v)' } }, '1 个输出'), vslab(Float32Array.from(it.out), { w: 90, dimw: '1024' })),
        h('span', { class: 'big-eq', style: { fontSize: '16px', marginLeft: '10px' } }, '× 256 条')));
      box.append(h('div', { class: 'note', style: { marginTop: '6px', maxWidth: '940px' } }, `${it.desc.replace(/。$/, '（绿框）。')}权重有 ${pct(it.inreg, 0)} 落在这个区域，最大的 5% 图块拿走 ${pct(it.top5, 0)}。示意用的是真实的 ViT 第 11 层特征；省去了 W 投影，用区域平均特征代替学到的查询。真实模型里查询是 256 条训练出来的固定参数，完整结构见图 8.2。`));
    };
    draw();
    return h('div', null, h('div', { style: { marginBottom: '6px' } }, seg(q.items.map(x => x.name), i => { k = i; draw(); })), box);
  },
  // Qwen2-VL：动态分辨率 + 2×2 合并
  () => {
    const sizes = [[448, 448], [504, 504], [1008, 504], [1344, 1344]];
    const tab = h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, '输入（宽×高）'), h('th', null, '图块（14 像素）'), h('th', null, '视觉 token')),
      ...sizes.map(([w, hh]) => { const p = (w / 14) * (hh / 14); return h('tr', { style: w === 504 && hh === 504 ? { background: '#fde8ef' } : null }, h('td', { class: 'num' }, `${w}×${hh}`), h('td', { class: 'num' }, `${w / 14}×${hh / 14} = ${p}`), h('td', { class: 'num' }, p / 4)); }));
    const four = h('div', { class: 'vstack', style: { gap: '2px' } }, ...[0, 1, 2, 3].map(() => cube({ w: 44, hgt: 9, d: 6, fill: '#8fb0d6', dims: {}, padB: 1 })));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '28px' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '原生动态分辨率：图多大，token 就多少'), tab, h('span', { class: 'note', style: { maxWidth: '360px' } }, '边长先对齐到 28 的倍数（14 像素切块 × 2×2 合并）。512×512 的猫图会变成 504×504。')),
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '2×2 合并：相邻 4 块 → 1 个 token'),
        h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
          photoGrid('cat512', 112, { grid: 12, mark: [[5, 4, 2, 2]] }), car(),
          h('div', { class: 'citem' }, h('div', { class: 'cn' }, '4 块 × 1280'), four), link('拼接', '', { kind: 'op' }),
          cubeItem('5120', { w: 70, hgt: 14, d: 8, fill: '#8fb0d6', dims: {} }), link('MLP', '5120 → d', { kind: 'mlp' }),
          cubeItem('1 个 token', { w: 50, hgt: 14, d: 8, fill: 'var(--vis)', dims: { w: 'd' } })),
        h('span', { class: 'note', style: { maxWidth: '520px' } }, '每个视觉 token 只对应固定的 2×2 个图块，空间结构原样保留；它在语言模型里还带着 (t, h, w) 三个坐标（M-RoPE）。')));
  },
  // Qwen2.5-VL：窗口注意力
  () => {
    const N = 36, W = 8, S = 216, c = S / N;
    let glob = false;
    const tr = [17, 12], wr = Math.floor(tr[0] / W), wc = Math.floor(tr[1] / W);
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('width', S); svg.setAttribute('height', S); svg.style.position = 'absolute'; svg.style.inset = '0';
    const pic = h('div', { style: { position: 'relative', width: S + 'px', height: S + 'px' } }, img('cat512', { style: { width: S + 'px', height: S + 'px', display: 'block' } }), svg);
    const txt = h('div', { class: 'note', style: { maxWidth: '560px' } });
    const draw = () => {
      svg.innerHTML = '';
      const add = (t, a) => { const e = document.createElementNS(svg.namespaceURI, t); for (const k in a) e.setAttribute(k, a[k]); svg.append(e); };
      for (let i = W; i < N; i += W) { add('line', { x1: i * c, y1: 0, x2: i * c, y2: S, stroke: '#fff', 'stroke-width': 1.5 }); add('line', { x1: 0, y1: i * c, x2: S, y2: i * c, stroke: '#fff', 'stroke-width': 1.5 }); }
      if (glob) add('rect', { x: 1, y: 1, width: S - 2, height: S - 2, fill: 'none', stroke: '#d6336c', 'stroke-width': 3 });
      else add('rect', { x: wc * W * c, y: wr * W * c, width: W * c, height: W * c, fill: '#d6336c33', stroke: '#d6336c', 'stroke-width': 2.5 });
      add('rect', { x: tr[1] * c, y: tr[0] * c, width: c, height: c, fill: '#fff', stroke: '#d6336c', 'stroke-width': 1.5 });
      txt.innerHTML = glob ? '全局层：这一块看全部 1296 块。整张图 1296² ≈ 168 万对。' : '窗口层：这一块只看同一个 8×8 窗口里的 64 块。36 不是 8 的倍数，边上的窗口不满，整张图合计 16×64² + 8×32² + 16² = 73,984 对，约为全局的 1/23。';
    };
    draw();
    const layers = h('div', { style: { display: 'flex', gap: '2px', alignItems: 'flex-end' } }, ...Array.from({ length: 32 }, (_, i) => {
      const full = [7, 15, 23, 31].includes(i);
      return h('div', { title: `第 ${i} 层：${full ? '全局' : '窗口'}`, style: { width: '13px', height: full ? '30px' : '20px', borderRadius: '2px', background: full ? '#5b84b1' : '#cdd9e8', border: '1px solid #5b84b1', fontSize: '9px', color: '#fff', textAlign: 'center', lineHeight: full ? '30px' : '20px' } }, full ? i : '');
    }));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px' } },
      h('div', { class: 'vstack' }, h('div', null, seg(['窗口层', '全局层'], i => { glob = !!i; draw(); })), pic),
      h('div', { class: 'vstack', style: { gap: '10px' } }, txt,
        h('span', { class: 'lbl' }, 'ViT 的 32 层（深色 = 全局注意力，从 0 数第 7、15、23、31 层）'), layers,
        h('span', { class: 'note', style: { maxWidth: '520px' } }, '窗口层的计算量与图块数成正比，全局层成平方关系；保留 4 层全局，信息仍能在窗口之间传播。同时把 ViT 的 LayerNorm、GELU MLP 换成与语言模型一致的 RMSNorm、SwiGLU。')));
  },
  // Qwen3-VL：DeepStack（本书跟踪的那个视觉 token 的真实数值）
  () => {
    const n = ND('vlm.cat'), D = T('vlm.cat.ds');
    const r = (src, nm, kind, vec, scale, tgt, norm) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
      h('span', { class: 'lab', style: { width: '92px' } }, src), car(), net(nm, '', { kind }), car(), vslab(vec, { w: 100, scale }), car(),
      h('span', { class: 'note' }, `${tgt}（模长 ${fmt(norm, 1)}）`));
    const tg = n.track.tok;
    return h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { alignItems: 'center', gap: '20px', flexWrap: 'nowrap' } },
      photoGrid('cat512', 104, { grid: 16, lines: false, mark: [[Math.floor(tg / 16), tg % 16]] }),
      h('div', { class: 'vstack', style: { gap: '2px' } },
        r('ViT 第 23 层', '主 merger', 'mlp', T('vlm.cat.g.out').a, null, '替换占位符，作为语言模型第 0 层的输入', n.tokvnorm),
        ...[5, 11, 17].map((l, i) => r(`ViT 第 ${l} 层`, `merger ${i + 1}`, 'mlp', D.a.subarray(i * 2048, (i + 1) * 2048), D.ds, `加到语言模型第 ${i} 层输出的同一位置`, n.dsnorm[i])))),
      h('div', { class: 'note', style: { maxWidth: '900px' } }, '粉框这个视觉 token（猫左眼所在的 2×2 块）在 Qwen3-VL-2B 里的四份特征。三份额外特征不占序列长度，只加在视觉位置的残差流上；浅层特征保留更多纹理和边缘。'));
  },
  // Qwen3.5：3:1 混合注意力
  () => {
    const blocks = h('div', { style: { display: 'flex', gap: '2px' } }, ...Array.from({ length: 24 }, (_, i) => {
      const full = i % 4 === 3;
      return h('div', { title: `第 ${i} 层：${full ? '全注意力' : 'Gated DeltaNet'}`, style: { width: '22px', height: '34px', borderRadius: '3px', background: full ? '#5f8f62' : '#dbe8dc', border: '1px solid #5f8f62', fontSize: '10px', color: full ? '#fff' : '#5f8f62', display: 'grid', placeItems: 'center' } }, full ? 'F' : 'Δ');
    }));
    const bar = (lab, kb, col) => h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { style: { width: '180px', fontSize: '13px' } }, lab),
      h('div', { style: { width: kb / 112 * 170 + 'px', height: '14px', background: col, borderRadius: '2px' } }), h('span', { class: 'num' }, `${kb} KB / token · 256K 上下文 ${fmt(kb / 4, 0)} GB`));
    return h('div', { class: 'vstack', style: { gap: '10px' } },
      h('span', { class: 'lbl' }, 'Qwen3.5-2B 语言模型的 24 层：Δ = Gated DeltaNet（线性注意力），F = 全注意力'), blocks,
      h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '26px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '每个 token 的 KV 缓存（bf16）'),
          bar('Qwen3-VL-2B：28 层全注意力', 112, '#9aa3ab'), bar('Qwen3.5-2B：6 层全注意力', 12, '#5f8f62'),
          h('span', { class: 'note', style: { maxWidth: '600px' } }, '112 KB = 28 层 × (k, v) × 8 组 × 128 维 × 2 字节；12 KB = 6 层 × (k, v) × 2 组 × 256 维 × 2 字节。另外 18 层 DeltaNet 各有一个固定大小的状态矩阵，不随长度增长。')),
        h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
          cubeItem('状态 S', { w: 40, hgt: 40, d: 8, fill: '#9cc39f', dims: { h: 'dₖ', w: 'dᵥ' } }),
          h('div', { class: 'note', style: { width: '250px', marginLeft: '8px' } }, '每读一个 token：先按门控衰减旧状态，再用当前 k 读出旧值、把误差写回（delta 规则）。读的时候 out = S q。状态大小固定，所以长视频不会撑爆显存。'))));
  },
];
