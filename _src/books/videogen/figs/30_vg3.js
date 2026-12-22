/* 小注意力矩阵：rows/cols 为标签，cell(i, j) 返回颜色或 null */
function attnGrid(rows, cols, cell, o = {}) {
  const cs = o.cs || 22;
  const g = h('div', { style: { display: 'grid', gridTemplateColumns: `auto repeat(${cols.length}, ${cs}px)`, gap: '2px', alignItems: 'center', fontSize: '11.5px' } });
  g.append(h('span'), ...cols.map(c => h('span', { class: 'num', style: { textAlign: 'center', color: 'var(--sub)', fontSize: '11px' } }, c)));
  rows.forEach((r, i) => { g.append(h('span', { class: 'num', style: { textAlign: 'right', paddingRight: '4px', color: 'var(--sub)', fontSize: '11px' } }, r)); cols.forEach((_, j) => { const c = cell(i, j); g.append(h('span', { style: { width: cs + 'px', height: cs + 'px', borderRadius: '2px', background: c || '#f0f0f0' } })); }); });
  return o.title ? h('div', { class: 'vstack', style: { gap: '4px', alignItems: 'center' } }, h('span', { class: 'lbl' }, o.title), g) : g;
}
const VC = { vv: '#2f62a8', vt: '#7aa0d8', tv: '#d9a066', tt: '#c26a12' };

/* 图 6.1　架构演进：同一条骨架，点选看每一代改了哪里 */
FIG.vgEvo = (st, fig) => {
  const G = [
    { txt: ['T5-XXL', '226 个 token'], dit: ['专家 Transformer', '文本 + 视频拼成一条序列'], vae: ['3D 因果 VAE', '4×8×8 · 16 通道'], out: '49 帧 · 720×480 · 8 fps', ch: ['dit'] },
    { txt: ['多模态 LLM + CLIP', '解码器特征 + 双向精炼'], dit: ['双流 → 单流', '20 + 40 块 · 13B'], vae: ['3D 因果 VAE', '4×8×8 · 16 通道'], out: '129 帧 · 720p · 24 fps', ch: ['txt', 'dit'] },
    { txt: ['umT5', '多语言 · 512 个 token'], dit: ['交叉注意力 DiT', '1.3B / 14B'], vae: ['Wan-VAE', '4×8×8 · 16 通道 · 特征缓存'], out: '81 帧 · 480p / 720p · 16 fps', ch: ['txt', 'dit', 'vae'] },
    { txt: ['umT5', '同 2.1'], dit: ['高噪 / 低噪两个专家', '各 14B · 每步只用一个'], vae: ['Wan-VAE', '同 2.1'], out: '81 帧 · 480p / 720p · 16 fps', ch: ['dit'] },
    { txt: ['umT5', '同 2.1'], dit: ['稠密 DiT · 5B', '文生、图生共用'], vae: ['Wan2.2-VAE', '4×16×16 · 48 通道'], out: '121 帧 · 1280×704 · 24 fps', ch: ['vae', 'dit'] },
    { txt: ['文本编码器', ''], dit: ['DiT · 8.3B', 'SSTA 稀疏注意力'], vae: ['3D 因果 VAE', '时间 4× · 空间 16×'], sr: ['视频超分', '→ 1080p'], out: '480p / 720p → 1080p', ch: ['dit', 'vae', 'sr'] },
  ];
  const V = ['视', '视', '视', '视'], T2 = ['文', '文'];
  const panels = [
    () => h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap' } },
      attnGrid([...V, ...T2], [...V, ...T2], (i, j) => i < 4 ? (j < 4 ? VC.vv : VC.vt) : (j < 4 ? VC.tv : VC.tt), { title: '联合注意力 6 × 6' }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '640px' } },
        vgEq('49 帧 720×480：T′ = 1 + 48/4 = 13，潜网格 60 × 90，2×2 切块 → 13 × 30 × 45 = 17,550 个视频 token + 226 个文本 token'),
        vgNote('文本和视频 token 拼成一条序列做完整的 3D 注意力：视频读文本，文本也读视频并在每层被更新（右下和左下的块）。两种 token 的分布差别很大，所以各用一套自适应 LayerNorm 的调制参数（「专家」AdaLN），其余权重共享。', '640px'))),
    () => h('div', { class: 'calc', style: { gap: '20px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { gap: '4px', alignItems: 'center' } }, h('span', { class: 'lbl' }, '双流块 × 20'),
        h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, net('视频权重', 'QKV · 前馈', { kind: 'lin' }), net('文本权重', 'QKV · 前馈', { kind: 'lin' })),
        h('span', { class: 'note' }, '↓ Q、K、V 拼起来做一次联合注意力，再拆回两路')),
      h('span', { class: 'big-eq' }, '→'),
      h('div', { class: 'vstack', style: { gap: '4px', alignItems: 'center' } }, h('span', { class: 'lbl' }, '单流块 × 40'), net('共享权重', '视频 + 文本一条序列', { kind: 'llm' })),
      vgNote('前 20 块两种模态各用各的投影和前馈（先各自消化），注意力里互相读；后 40 块拼成一条序列、完全共享权重（深度融合）。文本编码器换成多模态 LLM：解码器的因果特征再经一个双向的 token 精炼模块，另用 CLIP 的全局特征做调制。', '420px')),
    () => h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap' } },
      attnGrid(V, [...V, ...T2], (i, j) => j < 4 ? VC.vv : VC.vt, { title: '自注意力 4 × 4 + 交叉注意力 4 × 2' }),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '620px' } },
        vgEq('1.3B：宽 1536、30 层，推理约 8 GB 显存　　14B：宽 5120、40 层、40 头'),
        vgNote('文本只作为交叉注意力的 K、V 被读取，本身不更新，所以文本 K、V 每一步都可以缓存。Wan-VAE 用因果卷积加特征缓存，按「首帧 + 每 4 帧」分块编码解码，任意长的 1080p 视频也不会爆显存。这是之后整个开源社区（LoRA、加速、可控生成）的主要基座。', '620px'))),
    () => {
      const box = h('div');
      const draw = s => {
        const sg = VG.sig(40, s).slice(0, 40), hi = sg.filter(v => v >= .875).length;
        box.innerHTML = '';
        box.append(h('div', { class: 'vstack', style: { gap: '6px' } },
          h('div', { class: 'calc', style: { gap: '1px', flexWrap: 'nowrap' } }, ...sg.map(v => h('span', { title: `t = ${Math.round(v * 1000)}`, style: { width: '16px', height: '18px', borderRadius: '2px', background: v >= .875 ? '#8a2b1f' : '#2b8a3e' } }))),
          vgEq(`40 步、shift = ${s}：t = σ′ × 1000 ≥ 875 的有 <b>${hi}</b> 步走高噪专家（红），其余 ${40 - hi} 步走低噪专家（绿）`)));
      };
      const sgb = seg(['shift = 5', 'shift = 12'], i => draw([5, 12][i]), 1);
      draw(12);
      return h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { gap: '12px' } }, sgb),
        box, vgNote('总参数 27B，每步只激活一个 14B 专家，计算量和 2.1 的 14B 相同。路由变量是去噪时间而不是 token：整段视频这一步交给同一个专家。高噪专家定布局和大运动，低噪专家补纹理。边界 0.875 是时间刻度，不是步数比例：shift 越大，越多步数落在高噪段。两套权重都要驻留或来回换入，显存比单个 14B 大。'));
    },
    () => {
      const a = 31 * 44 * 80, b = 31 * 22 * 40;
      return h('div', { class: 'vstack', style: { gap: '6px' } },
        vgEq(`1280×704、121 帧：用 2.1 的 VAE → 31 × 44 × 80 = ${nfmt(a)} 个 token；用 2.2 的 VAE → 31 × 22 × 40 = ${nfmt(b)} 个`),
        h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl', style: { width: '64px' } }, '2.1 VAE'), h('div', { style: { width: '400px', height: '10px', background: '#9aa7b4' } }), h('span', { class: 'lbl', style: { width: '64px', marginLeft: '12px' } }, '2.2 VAE'), h('div', { style: { width: 400 * b / a + 'px', height: '10px', background: 'var(--accent)' } })),
        vgNote('VAE 空间压缩到 16×16、通道加到 48，再加 1×2×2 切块，总压缩 4 × 32 × 32。token 减到四分之一，注意力约降到十六分之一，5B 的稠密模型就能在单张消费级显卡上出 720p、24 fps 的视频。代价转移到 VAE：每个潜格要重建 16×16 个像素，重建质量是这条路线的关键。'));
    },
    () => {
      const n = 12, keep = (i, j) => Math.abs(i - j) <= 1 || (j * 7 + i * 3) % 11 === 0;
      return h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap' } },
        attnGrid([...Array(n).keys()].map(i => i % 3 === 0 ? String(i) : ''), [...Array(n).keys()].map(() => ''), (i, j) => keep(i, j) ? '#8a2b1f' : null, { cs: 13, title: '块级稀疏：只算保留的 K/V 块（示意）' }),
        vgNote('把时空 token 按小块（tile）划分，每个查询块只算邻近的滑动窗口和少数被选中的 K/V 块，其余跳过。技术报告给出：生成 10 秒 720p 视频，端到端比 FlashAttention-3 快 1.87 倍。两阶段：DiT 先出 480p / 720p，再用单独的视频超分网络提到 1080p，高分辨率的细节不用在 DiT 的长序列里生成。', '560px'));
    },
  ];
  const wrap = h('div', { class: 'gstack' });
  G.forEach((g, k) => {
    const f = key => g.ch.includes(key) ? String(k) : null;
    const sk = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'center' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '提示词'), h('span', { class: 'tok', style: { fontSize: '12.5px' } }, '橙球向右落地')),
      car(), net(g.txt[0], g.txt[1], { kind: 'enc', attrs: { 'data-f': f('txt') } }), car(),
      net(g.dit[0], g.dit[1], { kind: 'llm', stack: true, attrs: { 'data-f': f('dit') } }), car(),
      net(g.vae[0] + ' 解码', g.vae[1], { kind: 'enc', attrs: { 'data-f': f('vae') } }), car(),
      ...(g.sr ? [net(g.sr[0], g.sr[1], { kind: 'mlp', attrs: { 'data-f': f('sr') } }), car()] : []),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '视频'), vidCube({ w: 54, hgt: 36, d: 22, dims: {} }), h('div', { class: 'cnote' }, g.out)));
    const el = at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '8px' } }, sk, h('div', { class: 'insets', style: { marginTop: '6px' } }, h('div', null, panels[k]()))));
    el.style.gridArea = '1/1'; wrap.append(el);
  });
  st.append(wrap);
};

/* 图 7.1　推理成本：步数 × 每步前向次数 × 每次前向的计算量，各种加速分别砍哪一项 */
FIG.speed = (st, fig) => {
  const S = { steps: 50, cfg: 2, cache: 0, res: 1 };
  const RES = [['480p · 81 帧', 32760], ['720p · 81 帧', 75600]], D = 5120, F = 13824, NL = 40;
  const fwd = (N, sparse) => (2 * N * (6 * D * D + 2 * D * F) + 4 * N * N * D * (sparse ? .3 : 1)) * NL;
  const out = h('div');
  let sparse = false;
  const draw = () => {
    const N = RES[S.res][1], base = 50 * 2 * fwd(N, false), nfe = S.steps * S.cfg * (1 - S.cache), now = nfe * fwd(N, sparse);
    out.innerHTML = '';
    out.append(h('div', { class: 'vstack', style: { gap: '6px' } },
      vgEq(`DiT 前向次数 = ${S.steps} 步 × ${S.cfg} 路 × (1 − ${pct(S.cache, 0)} 缓存跳过) = <b>${fmt(nfe, 0)}</b>　　每次 ≈ ${fmt(fwd(N, sparse) / 1e15, 2)} PFLOPs${sparse ? '（注意力只算 30%）' : ''}`),
      h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl', style: { width: '40px' } }, '基线'), h('div', { style: { width: '440px', height: '12px', background: '#9aa7b4' } }), h('span', { class: 'num' }, fmt(base / 1e15, 0) + ' PFLOPs')),
      h('div', { class: 'calc', style: { gap: '8px' } }, h('span', { class: 'lbl', style: { width: '40px' } }, '当前'), h('div', { style: { width: Math.max(2, 440 * now / base) + 'px', height: '12px', background: 'var(--accent)' } }), h('span', { class: 'num' }, `${fmt(now / 1e15, 1)} PFLOPs　快 ${fmt(base / now, 1)} 倍（只计 DiT）`))));
  };
  const row = (lab, el) => h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl', style: { width: '76px' } }, lab), el);
  const ck = h('input', { type: 'checkbox', onchange: e => { sparse = e.target.checked; draw(); } });
  st.append(h('div', { class: 'vstack', style: { gap: '8px' } },
    row('分辨率', seg(RES.map(r => r[0]), i => { S.res = i; draw(); }, 1)),
    row('步数', seg(['50 步', '8 步（蒸馏）', '4 步（蒸馏）'], i => { S.steps = [50, 8, 4][i]; draw(); })),
    row('引导', seg(['两路 CFG', 'CFG 蒸馏成一路'], i => { S.cfg = [2, 1][i]; draw(); })),
    row('特征缓存', seg(['不用', '跳过 30% 前向', '跳过 50% 前向'], i => { S.cache = [0, .3, .5][i]; draw(); })),
    row('稀疏注意力', h('label', { class: 'note' }, ck, ' 注意力只算 30% 的块')),
    out,
    vgNote('四类手段砍不同的项：<b>步数蒸馏</b>（一致性模型、DMD 分布匹配蒸馏）把 50 步压到 4–8 步；<b>CFG 蒸馏</b>把两路并成一路；<b>特征缓存</b>（如 TeaCache）在相邻两步的输入变化很小时直接复用上一步的输出；<b>稀疏注意力</b>减少每次前向的注意力。并行（序列并行把一条长序列分到多卡）不减总计算，只缩短时间。VAE 解码、文本编码另算：步数很少时它们会变成瓶颈。', '980px')));
  draw();
};

/* 图 7.2　整段生成 vs 自回归分块生成，以及 Self Forcing 的训练方式 */
FIG.causal = (st, fig) => {
  const n = 5, lab = ['0', '1', '2', '3', '4'];
  const mk = (cell, title) => attnGrid(lab, lab, cell, { cs: 24, title });
  const drift = (f, k) => { const [x, y] = VG.pos(f); return [x + k * (f - 8) * (f > 8 ? 1.6 : 0), y + k * (f > 8 ? (f - 8) * 1.2 : 0)]; };
  const strip = (mode) => filmstrip({ frames: [0, 2, 4, 6, 8, 10, 12, 14, 16], w: 52, draw: (g, f, s) => vgDraw(g, f, s, mode === 'self' && f > 8 ? { p: drift(f, 1) } : {}), lab: f => mode === 'tf' ? (f <= 8 ? `${f} 真` : `${f}`) : (f <= 8 ? `${f}` : `${f} 自`), col: f => (mode === 'tf' && f <= 8) ? '#2b8a3e' : (mode === 'self' && f > 8) ? '#8a2b1f' : 'var(--dim)' });
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap' } }, mk(() => '#2f62a8', '整段双向（5 个潜时间格）'),
    vgNote('前面各章的模型一次去噪整段：每一格都能看到所有格，包括「未来」。质量好，但必须等整段生成完才能播放，长度受显存限制，也不能根据用户的实时操作改变后面的内容。', '520px'))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '28px', flexWrap: 'nowrap' } }, mk((i, j) => j <= i ? '#2f62a8' : null, '块因果：只看自己和过去'),
    vgNote('改成块因果掩码：第 i 格只读 0…i 格。每生成完一格（或一块），把它的 K、V 存进缓存，下一格只算自己的 token，像语言模型逐 token 生成一样，可以边生成边播放、无限延长。CausVid 用这种结构，再用分布匹配蒸馏把每块压到几步。', '520px'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } }, strip('tf'),
    vgNote('Teacher Forcing：训练时下一块总以<b>真实</b>的前文为条件（绿色）。但推理时前文是模型自己生成的，带着小误差；训练从没见过这种前文，误差逐块累积，几秒后球就开始漂移、变形（曝光偏差）。'))));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } }, strip('self'),
    vgNote('Self Forcing：训练时就按推理的方式滚动生成，用 KV 缓存把模型<b>自己</b>生成的前文（红色）接着往下生成，再对整段结果算一个视频级的分布匹配损失。训练和推理看到的前文一致，误差不再单向累积。代价是训练要做完整的滚动，比 Teacher Forcing 贵。'))));
  st.append(ins);
};

/* 图 7.3　验收：从生成视频里提取球心，检查「只弹一次」和「不跳帧」 */
FIG.evalBall = (st, fig) => {
  const T = VG.T, real = [...Array(T).keys()].map(f => VG.pos(f)), fl = VG.floor - VG.R;
  // 「生成」的轨迹：第 8–10 帧贴在地上抖动，第 11 帧起直接跳到参考的下一帧（少了一帧的运动）
  const gen = real.map(([x, y], f) => f === 8 ? [x, fl - .5] : f === 9 ? [x, fl - 2.5] : f === 10 ? [x, fl - 1] : f > 10 ? VG.pos(f + 1) : [x, y]);
  const gap = p => VG.floor - (p[1] + VG.R);
  const contacts = (P, on, off) => { let s = false; const ev = []; P.forEach((p, f) => { const d = gap(p); if (!s && d <= on) { s = true; ev.push(f); } else if (s && d > off) s = false; }); return ev; };
  const dpos = P => P.map((p, f) => f ? Math.hypot(p[0] - P[f - 1][0], p[1] - P[f - 1][1]) : 0);
  const plot = (series, pts, yr, yl) => vgPlot({ w: 300, h: 150, xr: [0, 16], yr, xt: [0, 8, 16], yt: [0, Math.round(yr[1] / 2), yr[1]], xl: '帧', yl, series, pts });
  const H = P => P.map(gap), xs = [...Array(T).keys()];
  const e1 = contacts(real, 2, 6), eA = contacts(gen, 2, 2), eB = contacts(gen, 2, 6);
  const dr = dpos(real), dg = dpos(gen), mr = Math.max(...dr), jg = dg.indexOf(Math.max(...dg));
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
    h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '离地高度：参考（蓝）与「生成」（红）'), plot([{ x: xs, y: H(real), c: '#2f62a8' }, { x: xs, y: H(gen), c: '#8a2b1f', dash: '5 3' }], [], [0, 70], '像素')),
    filmstrip({ frames: [7, 8, 9, 10, 11, 12], w: 56, draw: (g, f, s) => vgDraw(g, f, s, { p: gen[f] }), hi: [11], lab: f => f === 11 ? '11 跳' : String(f) }),
    vgNote('先把「看起来不对」变成可计算的量：逐帧检测球心（颜色阈值或检测器），得到离地高度曲线。「生成」的视频每一帧都很清晰，但球在 8–10 帧贴地抖动，第 11 帧突然跳起。', '300px'))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap' } },
    h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `接触检测：单阈值 ${eA.length} 次，加滞回 ${eB.length} 次`), plot([{ x: xs, y: H(gen), c: '#8a2b1f' }], eA.map(f => [f, gap(gen[f]), eB.includes(f) ? '接触' : '误报', eB.includes(f) ? '#d6336c' : '#c26a12']), [0, 70], '像素')),
    h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '相邻帧球心位移：参考（蓝）与「生成」（红）'), plot([{ x: xs, y: dr, c: '#2f62a8' }, { x: xs, y: dg, c: '#8a2b1f' }], [[jg, dg[jg], `${fmt(dg[jg], 1)} px`, '#8a2b1f']], [0, 40], '像素')),
    vgNote(`接触 = 离地距离进入阈值的上升沿。单阈值（≤ 2）下，第 9 帧抖到 2.5 像素又落回，被数成第二次触地；加滞回（进入 ≤ 2、离开要 > 6）后是 ${eB.length} 次，和参考的 ${e1.length} 次一致。真正的毛病在右图：第 ${jg} 帧位移 ${fmt(dg[jg], 1)} 像素，参考的最大值只有 ${fmt(mr, 1)}，这就是跳帧。`, '300px'))));
  ins.append(at('2-2', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    vgEq('定位顺序：原视频采样 → VAE 往返重建 → 生成 → 导出 / 插帧，每一环都跑同一个检测'),
    vgNote('若 VAE 往返重建就已经跳帧，问题在编码解码（分块接缝、时间裁剪），不用动 DiT；若只在生成里出现，再查训练数据：采样帧率是否一致、完整的触地-反弹片段是否够多。公开基准 VBench 把质量拆成 16 个维度（主体一致性、背景一致性、运动平滑度、动态程度、成像质量、物体类别、空间关系等），每个维度用专门的检测器自动打分；但「弹几次」「有没有跳帧」这类具体的物理事件，仍要像上面这样自己写检查。'))));
  st.append(ins);
};
