/* ===== 第 10 章：其他主流路线 ===== */

/* 图 10.1　六条路线画在同一条骨架上：图像 → 视觉编码 → 连接 → 语言模型。点选切换，下方是这条路线的关键机制。
   token 数都按同一张 512×512 的图计算；InternVL 的切图在浏览器里按官方 dynamic_preprocess 的规则实时计算。 */
FIG.vlmRoutes = (st, fig) => {
  const imgItem = (note, w = 44) => h('div', { class: 'citem' }, h('div', { class: 'cn' }, '图像'),
    cube({ w, hgt: 44, d: 9, stack: [{ tex: 'cat512' }, { fill: '#58a55c' }, { fill: '#4f7fd9' }] }), h('div', { class: 'cnote' }, note));
  const tokItem = (name, n, note, fill = 'var(--vis)') => cubeItem(name, { w: 44, hgt: 24, fill, dims: { h: n, w: 'd' } }, note);
  const featItem = (n, d, note) => cubeItem('图块特征', { w: 36, hgt: 44, fill: '#8fb0d6', dims: { h: n, w: d } }, note);
  const out = () => h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输出'), h('span', { style: { font: '700 22px var(--serif)', color: 'var(--accent)' } }, '喵'));
  const row = (...k) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', justifyContent: 'center' } }, ...k);
  const N = (a, b, kind, o = {}) => net(a, b, Object.assign({ kind }, o));
  const R = [
    row(imgItem('缩放到 336×336'), car(), N('CLIP ViT-L/14', '冻结 · 取倒数第二层', 'enc', { stack: true }), car(), featItem('576', '1024', '24×24 块'),
      car(), N('MLP projector', '2 层 · GELU', 'mlp'), car(), tokItem('视觉 token', '576', '一块一个'), car(), N('拼进输入序列', '和文字一起自注意力', 'op', { nolink: true }), car(),
      N('Vicuna', 'LLM', 'llm', { stack: true }), car(), out()),
    row(imgItem('224×224'), car(), N('EVA ViT-g/14', '冻结', 'enc', { stack: true }), car(), featItem('257', '1408', '256 块 + CLS'),
      car(), N('Q-Former', '32 条查询 · 1.88 亿参数', 'attn', { nolink: true }), car(), cubeItem('查询输出', { w: 36, hgt: 20, fill: '#d9a99c', dims: { h: '32', w: '768' } }),
      car(), N('线性层', '768 → d', 'lin'), car(), tokItem('软提示', '32', '固定 32 个'), car(), N('OPT / FlanT5', '冻结', 'llm', { stack: true }), car(), out()),
    row(imgItem('任意张数'), car(), N('NFNet-F6', '冻结', 'enc', { stack: true }), car(), featItem('多', '…', '随分辨率变'),
      car(), N('Perceiver Resampler', '64 条潜变量 · 6 层', 'attn', { nolink: true }), car(), tokItem('视觉 token', '64', '每张图 64 个'),
      car(), N('门控交叉注意力', '插在冻结的 LM 层之间', 'attn'), car(), N('Chinchilla', '冻结 · 文字走自注意力', 'llm', { stack: true }), car(), out()),
    row(imgItem('按宽高比切图'), car(), N('动态切图', '448 子图 + 缩略图', 'op', { nolink: true }), car(), N('InternViT', '300M / 6B', 'enc', { stack: true }), car(),
      featItem('1024', '每张', '32×32 块'), car(), N('pixel shuffle', '2×2 → 通道', 'op', { nolink: true }), car(), N('MLP', '', 'mlp'), car(),
      tokItem('视觉 token', '256', '每张子图'), car(), N('LLM', 'InternLM / Qwen', 'llm', { stack: true }), car(), out()),
    row(imgItem('补齐到 30 的倍数'), car(), N('切成 30×30 图块', '每行末尾加 |NEWLINE|', 'op', { nolink: true }), car(), cubeItem('原始像素', { w: 40, hgt: 40, fill: '#c9d3dd', dims: { h: '342', w: '2700' } }, '324 块 + 18 换行'),
      car(), N('线性层', '2700 → d', 'lin'), car(), tokItem('图块 token', '342', '没有 ViT'), car(), N('Fuyu-8B 解码器', '图像和文字共用', 'llm', { stack: true }), car(), out()),
    row(imgItem('512×512'), car(), N('VQ 图像分词器', '码本 8192', 'enc', { nolink: true }), car(), cubeItem('离散 ID', { w: 40, hgt: 40, fill: '#e3d2ec', dims: { h: '1024', w: '1' } }, '32×32 个整数'),
      car(), N('共享词表', '文字 + 图像码字', 'emb'), car(), N('一个 Transformer', '从头图文混合训练', 'llm', { stack: true }), car(),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '输出'), h('span', { style: { font: '13px var(--sans)', color: 'var(--accent)', textAlign: 'center', lineHeight: 1.4 } }, '文字 token', h('br'), '或图像 token'))),
  ];
  const wrap = h('div', { class: 'gstack' });
  st.append(wrap);
  R.forEach((sk, k) => {
    const el = at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '12px' } }, sk, h('div', { class: 'insets', style: { marginTop: '4px' } }, h('div', null, ROUTE_PANEL[k]()))));
    el.style.gridArea = '1/1';
    wrap.append(el);
  });
};

const ROUTE_PANEL = [
  // LLaVA：两阶段训练 + AnyRes
  () => {
    const t = h('table', { class: 't compact', style: { margin: 0 } },
      h('tr', null, h('th', null, '阶段（LLaVA，2023）'), h('th', null, '数据'), h('th', null, '训练哪些参数')),
      h('tr', null, h('td', null, '1 特征对齐'), h('td', null, '从 CC3M 筛出 59.5 万图文对，任务是「简短描述这张图」'), h('td', null, '只训投影层')),
      h('tr', null, h('td', null, '2 视觉指令微调'), h('td', null, '纯文本 GPT-4 看图片的描述和框，写出 15.8 万条：对话 5.8 万、详细描述 2.3 万、复杂推理 7.7 万'), h('td', null, '投影层 + LLM，ViT 冻结')));
    const any = h('table', { class: 't compact', style: { margin: 0 } },
      h('tr', null, h('th', null, '版本'), h('th', null, '视觉编码器 · 分辨率'), h('th', null, '视觉 token')),
      h('tr', null, h('td', null, 'LLaVA'), h('td', null, 'CLIP · 224，线性投影'), h('td', { class: 'num' }, '16×16 = 256')),
      h('tr', null, h('td', null, 'LLaVA-1.5'), h('td', null, 'CLIP · 336，2 层 MLP'), h('td', { class: 'num' }, '24×24 = 576')),
      h('tr', { style: { background: '#fde8ef' } }, h('td', null, 'LLaVA-NeXT'), h('td', null, 'AnyRes：4 张 336 子图 + 1 张缩略图'), h('td', { class: 'num' }, '5 × 576 = 2,880')),
      h('tr', null, h('td', null, 'LLaVA-OneVision'), h('td', null, 'SigLIP · AnyRes 最多 9 块，超出就插值缩小'), h('td', { class: 'num' }, '每块 729')));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '22px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { maxWidth: '520px' } }, t, h('span', { class: 'note' }, '第 1 阶段只让投影层把 CLIP 特征「翻译」成 LLM 熟悉的分布；第 2 阶段才学会听指令。这就是第 9 章 S0 和后训练的雏形。')),
      h('div', { class: 'vstack' }, any, h('span', { class: 'note', style: { maxWidth: '430px' } }, '连接器几乎没变，提升主要来自数据、分辨率和更强的 LLM。512×512 的猫图在 LLaVA-NeXT 里选中 672×672 的网格，按 2,880 个 token 计。')));
  },
  // BLIP-2：两阶段，冻结两头
  () => {
    const t = h('table', { class: 't compact', style: { margin: 0 } },
      h('tr', null, h('th', null, '阶段'), h('th', null, '接什么'), h('th', null, '目标'), h('th', null, '训练')),
      h('tr', null, h('td', null, '1 表示学习'), h('td', null, '冻结的图像编码器'), h('td', null, 'ITC、ITM、ITG 三个目标共享一套 Q-Former，只换注意力掩码（图 10.2）'), h('td', null, 'Q-Former')),
      h('tr', null, h('td', null, '2 生成学习'), h('td', null, '再接冻结的 LLM'), h('td', null, '32 个输出经线性层变成软提示，放在文字前面，按语言模型损失训练'), h('td', null, 'Q-Former + 线性层')));
    const bar = (lab, v, mx, col) => h('div', { class: 'calc', style: { gap: '8px', flexWrap: 'nowrap' } }, h('span', { style: { width: '170px', fontSize: '13px' } }, lab),
      h('div', { style: { width: Math.max(3, v / mx * 220) + 'px', height: '12px', background: col, borderRadius: '2px' } }), h('span', { class: 'num' }, v >= 1e9 ? fmt(v / 1e9, 1) + 'B' : fmt(v / 1e6, 0) + 'M'));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '22px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { maxWidth: '560px' } }, t, h('span', { class: 'note' }, '查询只有 32 条，LLM 的输入只多 32 个位置。查询的输出必须在第 1 阶段就学会「把和文字有关的信息挑出来」，否则冻结的 LLM 读不懂。')),
      h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '可训练参数（BLIP-2 论文的对比）'),
        bar('Flamingo-80B', 10.2e9, 10.2e9, '#9aa3ab'), bar('BLIP-2（ViT-g + FlanT5-XXL）', 188e6, 10.2e9, '#bf7a69'),
        h('span', { class: 'note', style: { maxWidth: '420px' } }, '可训练参数少 54 倍，零样本 VQAv2 反而更高（65.0 对 56.3）。代价是信息全部挤过 32 个向量：OCR、计数、小物体这类要细节的任务吃亏。InstructBLIP 把指令也送进 Q-Former，让查询按问题去挑信息。')));
  },
  // Flamingo：交错图文的掩码 + tanh 门
  () => {
    const seq = [['img', '图 1'], ['t', '这'], ['t', '是'], ['t', '猫'], ['img', '图 2'], ['t', '那'], ['t', '是'], ['t', '狗']];
    const texts = seq.map((s, i) => [s, i]).filter(([s]) => s[0] === 't'), imgs = seq.map((s, i) => [s, i]).filter(([s]) => s[0] === 'img');
    const g = h('div', { style: { display: 'grid', gridTemplateColumns: `40px repeat(${imgs.length}, 84px)`, gap: '3px', alignItems: 'center', fontSize: '12.5px' } });
    g.append(h('span'), ...imgs.map(([s]) => h('span', { class: 'lbl', style: { textAlign: 'center' } }, s[1] + ' 的 64 个')));
    for (const [s, i] of texts) {
      const last = imgs.filter(([, j]) => j < i).pop();
      g.append(h('span', { class: 'tok' }, s[1]), ...imgs.map(([, j]) => h('div', { style: { height: '20px', borderRadius: '3px', background: last && last[1] === j ? '#bf7a69' : '#f1ece8', border: '1px solid #e0d6d0' } })));
    }
    const gate = [0, .25, .5, 1, 2].map(a => h('tr', null, h('td', { class: 'num' }, fmt(a, 2)), h('td', { class: 'num' }, fmt(Math.tanh(a), 3))));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '26px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '交叉注意力的掩码：每个文字 token 只看它前面最近的那张图'), g,
        h('span', { class: 'note', style: { maxWidth: '330px' } }, '深色 = 可以看。「那是狗」看不到图 1，但通过语言模型自己的自注意力仍能间接用到前文。这让训练时最多 5 张图的模型，推理时可以读更多图做少样本学习。')),
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, 'y = x + tanh(α) · 交叉注意力(x)'),
        h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, 'α'), h('th', null, 'tanh(α)')), ...gate),
        h('span', { class: 'note', style: { maxWidth: '300px' } }, 'α 初始化为 0：刚插进去的层输出为 0，模型和原来的语言模型完全一样，训练从「不看图」平滑地过渡到「看图」。前馈层也有同样的门。')),
      h('div', { class: 'vstack', style: { gap: '4px', maxWidth: '330px', fontSize: '13px', lineHeight: 1.6 } }, h('span', { class: 'lbl' }, '后来者'),
        h('div', { html: '<b>Llama 3.2 Vision</b>：每 4 层插一层交叉注意力，训练时语言模型参数完全不动，纯文本能力原样保留。' }),
        h('div', { html: '<b>IDEFICS2</b>：实验发现两边都冻结时交叉注意力更好，放开训练后拼接更好，于是改用拼接。' }),
        h('div', { html: '<b>NVLM</b>：同一套数据对比，交叉注意力处理高分辨率更省，拼接在 OCR 上更强；混合版把缩略图放进序列、子图走交叉注意力。' })));
  },
  // InternVL：动态切图（按官方规则实时计算）
  () => {
    const SIZES = [[512, 512], [1024, 768], [800, 1300], [1344, 1344], [2000, 500]];
    let k = 2;
    const box = h('div');
    function grid(W, H, maxN = 12, S = 448) {
      const rs = [];
      for (let n = 1; n <= maxN; n++) for (let i = 1; i <= n; i++) for (let j = 1; j <= n; j++) if (i * j <= maxN && !rs.some(r => r[0] === i && r[1] === j)) rs.push([i, j]);
      rs.sort((a, b) => a[0] * a[1] - b[0] * b[1]);
      const ar = W / H; let best = [1, 1], bd = Infinity;
      for (const r of rs) {
        const d = Math.abs(ar - r[0] / r[1]);
        if (d < bd) { bd = d; best = r; } else if (d === bd && W * H > .5 * S * S * r[0] * r[1]) best = r;
      }
      return best;
    }
    const qwen = (W, H) => Math.max(1, Math.round(W / 32)) * Math.max(1, Math.round(H / 32));
    function draw() {
      const [W, H] = SIZES[k], [c, r] = grid(W, H), n = c * r, thumb = n > 1, tok = (n + (thumb ? 1 : 0)) * 256;
      const sc = 150 / Math.max(c, r), cell = Math.min(42, sc);
      const tiles = h('div', { style: { display: 'grid', gridTemplateColumns: `repeat(${c}, ${cell}px)`, gridTemplateRows: `repeat(${r}, ${cell}px)`, gap: '2px' } },
        ...Array.from({ length: n }, (_, i) => h('div', { style: { background: '#cfe0f3', border: '1px solid #5b84b1', borderRadius: '2px', font: '10px var(--mono)', color: '#2f62a8', display: 'grid', placeItems: 'center' } }, i + 1)));
      const ow = 150 * Math.min(1, W / H), oh = 150 * Math.min(1, H / W);
      box.innerHTML = '';
      box.append(h('div', { class: 'calc', style: { alignItems: 'center', gap: '16px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'lbl' }, `原图 ${W}×${H}`), h('div', { style: { width: ow + 'px', height: oh + 'px', background: '#e8e4db', border: '1px solid var(--line2)' } })),
        car(),
        h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'lbl' }, `${c}×${r} 网格 · 缩放到 ${c * 448}×${r * 448}`), tiles),
        thumb ? h('div', { class: 'vstack', style: { alignItems: 'center' } }, h('span', { class: 'lbl' }, '+ 缩略图'), h('div', { style: { width: '42px', height: '42px', background: '#f3e3c7', border: '1px solid #c49a5a', borderRadius: '2px' } })) : null,
        h('div', { class: 'vstack', style: { gap: '4px', marginLeft: '10px' } },
          h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `(${n}${thumb ? ' + 1' : ''}) × 256 = ${tok.toLocaleString()} 个视觉 token`),
          h('span', { class: 'note' }, `对照 Qwen3-VL 的原生分辨率：约 ${qwen(W, H).toLocaleString()} 个（每 32×32 像素一个，未超过 max_pixels 时）`))));
    }
    draw();
    return h('div', { class: 'vstack', style: { gap: '8px' } },
      h('div', null, h('span', { class: 'lbl', style: { marginRight: '8px' } }, '原图尺寸'), seg(SIZES.map(([w, hh]) => `${w}×${hh}`), i => { k = i; draw(); }, k)), box,
      h('span', { class: 'note', style: { maxWidth: '960px' } }, '规则：在 1–12 块的所有网格里找宽高比最接近原图的；比例一样时，原图面积超过网格面积的一半才选更大的网格。只有 1 块时不加缩略图。注意 1024×768 会被放大切成 12 块：token 数由宽高比决定，不完全由分辨率决定。每块 448×448 → 1024 个图块 → pixel shuffle 合并 2×2 → 256 个 token。'));
  },
  // Fuyu：没有视觉编码器
  () => {
    const n = 6, g = h('div', { style: { display: 'grid', gridTemplateColumns: `repeat(${n}, 20px) 26px`, gap: '2px' } });
    for (let r = 0; r < 4; r++) { for (let c = 0; c < n; c++) g.append(h('div', { style: { height: '20px', background: '#c9d3dd', borderRadius: '2px' } })); g.append(h('span', { class: 'tok sp', style: { fontSize: '11px', padding: '0 2px' } }, '↵')); }
    const sizes = [[512, 512], [1024, 768], [1920, 1080]];
    const tab = h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, '输入'), h('th', null, '图块'), h('th', null, '换行'), h('th', null, 'token')),
      ...sizes.map(([w, hh]) => { const c = Math.ceil(w / 30), r = Math.ceil(hh / 30); return h('tr', null, h('td', { class: 'num' }, `${w}×${hh}`), h('td', { class: 'num' }, `${c}×${r}`), h('td', { class: 'num' }, r), h('td', { class: 'num' }, (c * r + r).toLocaleString())); }));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '按行展开：每行末尾一个换行 token'), g), tab,
      h('div', { class: 'note', style: { maxWidth: '420px' } }, '每个 30×30×3 = 2700 维的像素块直接线性投影成一个 token，和第 5 章的切块嵌入一样，只是后面没有 ViT，所有「看懂」的工作都交给语言模型。好处：结构最简单，任意分辨率，推理时没有单独的视觉塔。代价：语言模型要从像素学起，需要大量训练；同等规模下效果通常不如接一个预训练 ViT。EVE、Pixtral 的 [IMG_BREAK] 换行标记也是同一个思路。'));
  },
  // Chameleon：离散图像 token
  () => {
    const t = h('table', { class: 't compact', style: { margin: 0 } },
      h('tr', null, h('th', null, ''), h('th', null, '连续视觉 token（前五条路线）'), h('th', null, '离散图像 token（Chameleon、Emu3）')),
      h('tr', null, h('td', null, '图像怎样进来'), h('td', null, '编码器输出的向量直接放进序列'), h('td', null, 'VQ 分词器把图变成码本里的整数 ID，和文字 ID 一样查表')),
      h('tr', null, h('td', null, '能否生成图像'), h('td', null, '不能，只能读图'), h('td', null, '能：模型输出图像 ID，再用 VQ 解码器还原成像素')),
      h('tr', null, h('td', null, '理解细节'), h('td', null, '好：没有量化损失'), h('td', null, '较弱：8192 个码字丢掉了细节，小字尤其吃亏')),
      h('tr', null, h('td', null, '训练'), h('td', null, '先有语言模型，再接视觉'), h('td', null, '从头图文混合训练，规模大时不稳定，Chameleon 加了 QK-Norm、z-loss')));
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '22px', flexWrap: 'nowrap' } }, t,
      h('div', { class: 'note', style: { maxWidth: '360px' } }, '「早融合」的好处是图文在同一个序列里可以任意交错输入和输出。理解要细节、生成要能还原像素，两件事需要的表示不一样，所以 Janus 把它们拆开：理解用 SigLIP 编码器，生成用 VQ 分词器，中间共用一个 Transformer。Qwen3.5、Gemini 的「原生多模态」指的是从预训练开始就图文混合，视觉仍然是连续向量。'));
  },
];

/* 图 10.2、10.3 共用：按论文原理图的画法，可学习向量画成一根根彩色竖条。
   一根 = 一个向量，一格 = 向量的一段，深浅示意数值；同一种颜色始终指同一条查询（潜变量），深浅换了表示内容变了 */
const QV_HUE = [4, 26, 46, 88, 150, 178, 268, 318];
const qvL = (i, j, seed) => 46 + ((i * 7 + j * 11 + (i ^ j) * 3 + seed * 5) % 8) * 5;
function qvBar(hue, i, o = {}) {
  return h('span', { class: 'qv' + (o.thin ? ' thin' : '') },
    ...Array.from({ length: o.n || 6 }, (_, j) => h('i', { style: { background: `hsl(${hue}, ${o.sat ?? 60}%, ${qvL(i, j, o.seed || 0)}%)` } })));
}
function qvRow(hues, o = {}) {
  return h('span', { class: 'qv-row' }, ...hues.map((hu, i) => qvBar(hu, i, o)), o.more ? h('span', { class: 'qv-more' }, o.more) : null);
}
const qvGrad = QV_HUE.map((hu, i) => `hsl(${hu}, 60%, 62%) ${i * 12.5}% ${(i + 1) * 12.5}%`).join(', ');
// 简笔猫：两篇论文的原理图都拿一张猫的照片当输入（BLIP-2 那只戴着墨镜）
function vlCat(o = {}) {
  const w = o.w || 52, eyes = o.glasses
    ? '<path d="M15 16.6h6.4v3.4H15zM24.6 16.6H31v3.4h-6.4z" fill="#2b2b2b"/><path d="M21.4 17.6h3.2" stroke="#2b2b2b" stroke-width="1.2"/>'
    : '<circle cx="19" cy="18" r="1.6" fill="#333"/><circle cx="27" cy="18" r="1.6" fill="#333"/>';
  return h('span', { class: 'vl-cat', html: `<svg viewBox="0 0 46 38" width="${w}" height="${Math.round(w * 38 / 46)}"><rect width="46" height="38" fill="#e8e1d2"/><g transform="translate(${o.dx || 0} 0)"><path d="M13.5 14 15.5 4 21 10ZM32.5 14 30.5 4 25 10Z" fill="#c9823a"/><ellipse cx="23" cy="36" rx="13" ry="8" fill="#dc9a4c"/><ellipse cx="23" cy="18.5" rx="11" ry="9.5" fill="#e3a456"/>${eyes}<path d="M21.6 22.4h2.8L23 24z" fill="#9a5636"/></g></svg>` });
}
const vlUp = () => h('span', { class: 'vl-up' }, '↑');
const vlBlk = (t, sub, c) => h('div', { class: 'qf-blk ' + c }, h('b', null, t), sub ? h('small', null, sub) : null);

/* 图 10.2　Q-Former 的一套参数、三种掩码。结构一步按 BLIP-2 论文图 2 的画法；掩码图里行 = 发出注意力的 token，列 = 被看的 token，深色 = 可以看 */
FIG.qformer = (st, fig) => {
  const Q = ['Q1', 'Q2', 'Q3', 'Q4'], T = ['T1', 'T2', 'T3', 'T4'];
  const MODES = [null, null, 'itc', 'itm', 'itg'];
  const ok = (m, i, j) => {           // i 看 j；前 4 个是查询，后 5 个是文本（第 1 个是 [CLS] 或 [DEC]）
    const qi = i < 4, qj = j < 4;
    if (m === 'itc') return qi === qj;
    if (m === 'itm') return true;
    if (qi) return qj;                // ITG：查询看不到文字
    return qj || j <= i;              // 文字看全部查询 + 前面的文字
  };
  const box = h('div');
  st.append(box);
  function mask(m) {
    const first = m === 'itg' ? '[DEC]' : '[CLS]', lab = [...Q, first, ...T];
    const g = h('div', { style: { display: 'grid', gridTemplateColumns: `52px repeat(9, 26px)`, gap: '2px', alignItems: 'center' } });
    const qc = i => i < 4 ? `hsl(${QV_HUE[i]}, 65%, 38%)` : 'var(--text)';     // 查询的标签用它在结构图里的颜色
    g.append(h('span'), ...lab.map((l, j) => h('span', { style: { font: '600 10.5px var(--mono)', textAlign: 'center', color: qc(j) } }, l)));
    lab.forEach((l, i) => {
      g.append(h('span', { style: { font: '600 11px var(--mono)', textAlign: 'right', paddingRight: '4px', color: qc(i) } }, l));
      lab.forEach((_, j) => g.append(h('div', { title: `${l} ${ok(m, i, j) ? '可以' : '不能'}看 ${lab[j]}`, style: { height: '24px', borderRadius: '2px', background: ok(m, i, j) ? (i < 4 ? '#2b8a3e' : '#5b84b1') : '#f1efea', border: '1px solid #e3e0d8' } })));
    });
    return g;
  }
  const INFO = {
    itc: ['ITC 图文对比', '单模态掩码：查询和文字互相看不见', '32 个查询输出分别和文本 [CLS] 算相似度，取最大的作为这对图文的分数，再做第 6 章那样的批内对比。互相看不见，才不会「偷看」答案。'],
    itm: ['ITM 图文匹配', '双向掩码：所有 token 互相可见', '判断这对图文是否匹配的二分类，每个查询输出接一个分类头，32 个结果取平均。负样本挑 ITC 里最像的那些（难负例），逼查询抓住细粒度的差别。'],
    itg: ['ITG 看图写文字', '多模态因果掩码：文字看查询和前文，查询看不到文字', '按图生成描述。文字只能从查询那里拿到图像信息，所以查询必须把描述需要的东西都提取出来。第一个文本 token 换成 [DEC]，表示这是生成任务。'],
  };
  // 结构：从下往上读，和论文图 2 一样。整张图是一个 4 列网格：图像编码器 | 查询一侧 | 掩码 | 文字一侧，米色底板只盖后三列
  function structure() {
    const ga = (el, area) => { el.style.gridArea = area; return el; };
    const obj = (t, sub) => h('div', { class: 'qf-obj' }, h('b', null, t), h('small', null, sub));
    const oITM = obj('ITM', '图文匹配'), oITC = obj('ITC', '图文对比'), oITG = obj('ITG', '看图写文字');
    const xa = vlBlk('交叉注意力', '读图像特征 · 每隔一层', 'xa');
    const stQ = h('div', { class: 'qf-stack' }, h('span', { class: 'qf-n' }, '× 12 层'), vlBlk('前馈层', '查询专用', 'ff'), xa, vlBlk('自注意力', null, 'sa'));
    const stT = h('div', { class: 'qf-stack' }, vlBlk('前馈层', '文本专用', 'ff2'), h('div', { class: 'qf-gap' }), vlBlk('自注意力', null, 'sa'));
    const zRow = qvRow(QV_HUE, { seed: 3, more: '…' }), qRow = qvRow(QV_HUE, { more: '…' });
    const zW = h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap' }, '查询输出 Z [32, 768]'), zRow);
    const qW = h('div', { class: 'qf-io' }, qRow, h('span', { class: 'qf-cap q' }, '可学习查询 [32, 768]'));
    const tRow = h('span', { class: 'qf-txt' }, ...'一只|戴|墨镜|的|猫'.split('|').map(t => h('span', { class: 'tok' }, t)));
    const tW = h('div', { class: 'qf-io' }, tRow, h('span', { class: 'qf-cap' }, '输入文字'));
    const mid = h('div', { class: 'qf-mid' }, h('span', { class: 'qf-cap' }, '两侧共享自注意力'), h('span', { class: 'qf-cap' }, '掩码按目标切换'),
      ...[['⟷', '双向', 'ITM'], ['→', '多模态因果', 'ITG'], ['✕', '单模态', 'ITC']].map(([g, t, o]) => h('span', { class: 'qf-mk' }, h('b', null, g), h('span', null, t), h('small', null, o))));
    const enc = h('div', { class: 'vl-enc' }, '图像编码器 ❄', h('small', null, 'ViT-g，冻结'));
    const cat = vlCat({ glasses: true });
    const grid = h('div', { class: 'qf-grid' },
      ga(h('div', { class: 'qf-bg' }), '1 / 2 / 5 / 5'),
      ga(oITM, '1 / 2'), ga(oITC, '1 / 3'), ga(oITG, '1 / 4'), ga(zW, '2 / 2'),
      ga(h('div', { class: 'qf-c1' }, h('span', { class: 'qf-cap' }, '[257, 1408]'), enc), '3 / 1'), ga(stQ, '3 / 2'), ga(mid, '3 / 3'), ga(stT, '3 / 4'),
      ga(h('div', { class: 'qf-c1' }, cat, h('span', { class: 'qf-cap' }, '输入图像')), '4 / 1'), ga(qW, '4 / 2'),
      ga(h('div', { class: 'qf-h' }, 'Q-Former', h('small', null, 'BERT-base 初始化')), '4 / 3'), ga(tW, '4 / 4'));
    const W = (a, b, from, to) => fig.wire(a, b, { from, to, color: '#8f8470' });
    W(cat, enc, 't', 'b'); W(enc, xa, 'r', 'l'); W(qRow, stQ, 't', 'b'); W(tRow, stT, 't', 'b'); W(stQ, zRow, 't', 'b');
    W(zW, oITM, 't', 'b'); W(zRow, oITC, 'r', 'b'); W(stT, oITC, 't', 'b'); W(stT, oITG, 't', 'b');
    return h('div', { class: 'qf-wrap' }, grid,
      h('div', { class: 'qf-side' },
        h('p', null, h('b', null, '彩色竖条就是可学习查询。'), '一根是一个 768 维向量，一格是它的一段，深浅示意数值；这里画了 32 条里的 8 条。它们是模型参数，和输入无关，每张图都从同一组出发。'),
        h('p', null, '从下往上过 12 层：自注意力里查询和文字拼成一个序列，谁能看谁由中间的掩码决定；交叉注意力每隔一层读一次冻结的图像特征，只有查询会去读；出来再各走各的前馈层。'),
        h('p', null, '顶上的查询输出 Z 还是 32 条，颜色一一对应，深浅变了：同一条查询读过这张图，内容就不同了。第 1 阶段三个目标一起训练，每个目标用一种掩码。')));
  }
  function draw(k) {
    box.innerHTML = '';
    fig.wires = fig.wires.filter(w => w.a.isConnected);
    if (k === 0) { box.append(structure()); return; }
    if (k === 1) {
      // 按 BERT-base 配置逐项数参数：宽 768、前馈 3072、12 层、词表 30522 + [DEC]、位置 512；ViT-g 宽 1408
      const H = 768, F = 3072, V = 30523, P = 512, NL = 12, VW = 1408, NQ = 32;
      const ln = 2 * H, emb = V * H + P * H + ln, sa = 4 * (H * H + H) + ln, ffn = H * F + F + F * H + H + ln, xa = 2 * (H * H + H) + 2 * (VW * H + H) + ln;
      const heads = 2 * (H * 256 + 256) + (H * 2 + 2) + (H * H + H + ln + V);
      const rows = [{ t: '词嵌入 + 位置', v: emb, n: `(${V.toLocaleString()} + ${P}) × ${H}` }, { t: '自注意力 × 12', v: sa * NL, n: `4 个 ${H}×${H} 投影` },
        { t: '文本前馈 × 12', v: ffn * NL, n: `${H}→${F}→${H}` }, { t: '查询前馈 × 12', v: ffn * NL, n: '同上，单独一套', hi: true },
        { t: '交叉注意力 × 6', v: xa * 6, n: `Q、O ${H}×${H}；K、V ${VW}×${H}`, hi: true }, { t: '32 条查询', v: NQ * H, n: `${NQ} × ${H}`, hi: true }, { t: '三个目标的输出头', v: heads, n: 'ITC 投影、ITM 分类、生成头' }];
      const tot = rows.reduce((a, r) => a + r.v, 0), bert = emb + (sa + ffn) * NL;
      box.append(h('div', { class: 'calc', style: { gap: '26px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
        h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '逐项数参数（按 BERT-base 配置；粉色是 BERT 原来没有的部分）'),
          barRows(rows.map(r => ({ t: r.t, v: r.v, hi: r.hi })), { f: v => fmt(v / 1e6, v < 1e6 ? 2 : 1) + 'M', lw: 120, bw: 220 }),
          h('div', { style: { display: 'grid', gridTemplateColumns: '120px auto', gap: '2px 8px', fontSize: '12px', color: 'var(--sub)' } }, ...rows.flatMap(r => [h('span', { style: { textAlign: 'right' } }, r.t), h('span', { class: 'num' }, r.n)]))),
        h('div', { class: 'vstack', style: { gap: '8px', maxWidth: '400px' } },
          h('span', { class: 'big-eq', style: { fontSize: '14px' } }, `合计 ≈ ${fmt(tot / 1e6, 1)}M`),
          h('span', { class: 'note', style: { fontSize: '13.5px' } }, `论文报告 188M，逐项估算差不到 1%。其中 BERT-base 原有的部分 ${fmt(bert / 1e6, 1)}M，新加的查询前馈、交叉注意力和查询共 ${fmt((ffn * NL + xa * 6 + NQ * H) / 1e6, 1)}M。`),
          h('span', { class: 'note', style: { fontSize: '13.5px' } }, '32 条查询本身只有 2.5 万个参数，它们的作用是当「容器」：每条查询读图后携带的内容由前面那些层决定。交叉注意力的 K、V 投影最大，因为它们的输入是 1408 维的 ViT-g 特征。'))));
      return;
    }
    if (k === 5) {
      // 软提示的格子比 Z 多：d 比 768 宽；颜色和 Z 一一对应，表示还是那 32 条
      const sp = () => h('span', { class: 'qf-sp', title: '32 个软提示' }, qvRow(QV_HUE.slice(0, 5), { seed: 6, n: 4, more: '…' }));
      box.append(h('div', { class: 'calc', style: { alignItems: 'center', gap: '0', flexWrap: 'nowrap' } },
        h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap' }, '查询输出 Z [32, 768]'), qvRow(QV_HUE, { seed: 3, more: '…' })), link('线性层', '768 → d', { kind: 'lin' }),
        h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap' }, '软提示 [32, d]'), qvRow(QV_HUE, { seed: 6, n: 8, more: '…' })), car(),
        h('div', { class: 'vstack', style: { gap: '6px' } },
          h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lab', style: { minWidth: '120px' } }, '解码器 LLM（OPT）'), sp(), ...['图', '中', '是'].map(t => h('span', { class: 'tok' }, t)), h('span', { class: 'note' }, '→ 直接按语言模型损失续写')),
          h('div', { class: 'calc', style: { gap: '6px', flexWrap: 'nowrap' } }, h('span', { class: 'lab', style: { minWidth: '120px' } }, '编码器-解码器（FlanT5）'), sp(), h('span', { class: 'tok' }, '前半句'), h('span', { class: 'note' }, '进编码器 →'), h('span', { class: 'tok' }, '后半句'), h('span', { class: 'note' }, '由解码器生成')))),
        h('div', { class: 'calc', style: { gap: '18px', marginTop: '10px', fontSize: '12.5px' } }, h('span', { class: 'lbl' }, '线性层 768 → d 的参数'),
          ...[['OPT-2.7B', 2560], ['OPT-6.7B', 4096], ['FlanT5-XL', 2048], ['FlanT5-XXL', 4096]].map(([n, d]) => h('span', null, h('b', null, n), ` d = ${d}：${fmt((768 * d + d) / 1e6, 2)}M`))),
        h('div', { class: 'note', style: { marginTop: '8px', maxWidth: '940px' } }, 'LLM 全程冻结，只训 Q-Former 和线性层。第 1 阶段已经让查询输出「贴近文字」，第 2 阶段只需把它对齐到 LLM 的输入空间，所以冻结的 LLM 也能读懂。换一个 LLM 只要重训这一步，Q-Former 的第 1 阶段可以复用。'));
      return;
    }
    const m = MODES[k], [t, sub, desc] = INFO[m];
    box.append(h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '26px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `${t} · 4 条查询 + 5 个文本 token 示意`), mask(m)),
      h('div', { class: 'vstack', style: { gap: '8px', maxWidth: '480px' } }, h('b', { style: { fontSize: '14px' } }, sub), h('span', { class: 'note', style: { fontSize: '13.5px' } }, desc),
        h('div', { class: 'calc', style: { gap: '12px', fontSize: '12.5px' } },
          h('span', null, h('span', { class: 'sw', style: { background: '#2b8a3e' } }), '查询发出的注意力'),
          h('span', null, h('span', { class: 'sw', style: { background: '#5b84b1' } }), '文字发出的注意力'),
          h('span', null, h('span', { class: 'sw', style: { background: '#f1efea', border: '1px solid #cfcbc0' } }), '被掩掉')))));
  }
  draw(0);
  return { step: k => draw(k) };
};

/* 图 10.3　Perceiver Resampler：输入多少帧、多少特征，都读成 64 个向量。
   结构按 Flamingo 论文附录的算法 1；每帧 256 个特征、宽 1024、前馈 4 倍是示例配置，计算量按它在浏览器里实时估算。 */
FIG.perceiver = (st, fig) => {
  const S = 256, D = 1024, R = 64, NL = 6;
  let T = 8, k = 0;
  const sl = h('input', { type: 'range', min: 1, max: 30, value: T, style: { width: '200px' } });
  const lt = h('span', { class: 'num' });
  const box = h('div');
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '帧数 T'), sl, lt,
    h('span', { class: 'note' }, `每帧 S = ${S} 个特征、宽 d = ${D}（示例配置）；单张图就是 T = 1`)), box);
  sl.addEventListener('input', () => { T = +sl.value; draw(); fig.drawWires(); });
  // 一次前向的乘加 ×2：K、V 投影要对全部 T·S + 64 行做；Q、O 投影和前馈只对 64 行做
  const resF = N => NL * 2 * ((N + R) * 2 * D * D + R * 2 * D * D + 2 * R * (N + R) * D + R * 8 * D * D);
  const trfF = N => NL * 2 * (N * 12 * D * D + 2 * N * N * D);
  const G = v => fmt(v / 1e9, v < 1e10 ? 1 : 0) + ' GFLOP';
  const hide = (el, on, gone) => { if (!on) el.style[gone ? 'display' : 'visibility'] = gone ? 'none' : 'hidden'; return el; };   // gone：第 1 步还用不到的上半截直接不占地方
  // 结构：按论文图 5 从下往上画。帧多时只画前两帧和最后一帧；每帧的 S 个特征画成 3×3 = 9 格，展平后是 9 根蓝色竖条
  function diagram() {
    const N = T * S, shown = T <= 3 ? [...Array(T).keys()] : [0, 1, T - 1], cols = [], xfs = [];
    shown.forEach((t, c) => {
      if (T > 3 && c === 2) { cols.push(h('span', { class: 'pv-dots' }, '…')); xfs.push(h('span', { class: 'qv-more' }, '…')); }
      cols.push(h('div', { class: 'pv-fcol' }, h('span', { class: 'pv-te' }, `⊕ t=${t}`),
        h('span', { class: 'pv-grid' }, ...Array.from({ length: 9 }, (_, j) => h('b', { style: { background: `hsl(212, 45%, ${qvL(j, t, 1)}%)` } }))),
        vlUp(), h('div', { class: 'vl-enc' }, '视觉编码器 ❄'), vlCat({ w: 40, dx: (t % 3 - 1) * 4 })));
      xfs.push(...Array.from({ length: 9 }, (_, j) => qvBar(212, j + t, { thin: true, n: 5, sat: 45, seed: 1 })));
    });
    const xfW = h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap' }, `X_f [${N.toLocaleString()}, d]`), h('span', { class: 'qv-row' }, ...xfs));
    const latW = hide(h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap q' }, `可学习潜变量 X [${R}, d]`), qvRow(QV_HUE, { more: '…' })), k >= 1);
    const res = () => h('span', { class: 'pv-res' }, h('i', null, '⊕'), h('small', null, '残差'));
    const attn = vlBlk('注意力', 'Q = X　K = V = [X_f, X]', 'xa');
    const layer = hide(h('div', { class: 'qf-stack pv-layer' }, h('span', { class: 'qf-n' }, k >= 2 ? `× ${NL} 层，每层参数不同` : '一层'),
      res(), vlBlk('前馈层', 'd → 4d → d', 'ff'), res(), attn), k >= 1, k === 0);
    const out = hide(h('div', { class: 'pv-out' }, h('div', { class: 'qf-io' }, h('span', { class: 'qf-cap' }, `输出 [${R}, d]，与 T 无关`), qvRow(QV_HUE, { seed: 5, more: '…' })),
      h('div', { class: 'pv-to' }, car(), link('门控交叉注意力', '在语言模型里当 K、V', { kind: 'attn', nolink: true }))), k >= 2, k === 0);
    if (k >= 1) for (const a of [xfW, latW]) fig.wire(a, attn, { from: 't', to: 'b', color: '#8f8470' });
    return h('div', { class: 'pv' }, out, hide(vlUp(), k >= 2, k === 0), layer,
      h('div', { class: 'pv-base' },
        h('div', { class: 'pv-left' }, xfW, vlUp(), h('div', { class: 'pv-flat' }, '展平：[T, S, d] → [T·S, d]'), vlUp(), h('div', { class: 'pv-frames' }, ...cols), h('span', { class: 'qf-cap' }, `输入 ${T} 帧`)),
        latW));
  }
  function draw() {
    lt.textContent = T;
    const N = T * S;
    box.innerHTML = '';
    fig.wires = fig.wires.filter(w => w.a.isConnected);
    if (k === 3) {
      const Ts = [...new Set([1, 8, 30, T])].sort((a, b) => a - b);
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } },
        h('table', { class: 't compact', style: { margin: 0 } },
          h('tr', null, h('th', null, '帧数 T'), h('th', null, '输入特征 T·S'), h('th', null, '每层注意力矩阵'), h('th', null, 'Resampler 6 层'), h('th', null, '对照：6 层自注意力读全部特征'), h('th', null, '语言模型要读的视觉向量')),
          ...Ts.map(t => { const n = t * S; return h('tr', t === T ? { style: { background: '#fde8ef' } } : null,
            h('td', { class: 'num' }, t), h('td', { class: 'num' }, n.toLocaleString()), h('td', { class: 'num' }, `${R} × ${(n + R).toLocaleString()}`),
            h('td', { class: 'num' }, G(resF(n))), h('td', { class: 'num' }, `${G(trfF(n))}（${fmt(trfF(n) / resF(n), 1)} 倍）`), h('td', { class: 'num' }, `${R}（不压缩是 ${n.toLocaleString()}）`)); })),
        h('span', { class: 'note', style: { maxWidth: '940px' } }, `Resampler 的计算随 T·S 线性增长，大头是每层给全部特征算 K、V 投影；注意力矩阵只有 ${R} 行，不会出现 (T·S)² 项。更要紧的是最后一列：语言模型每一层交叉注意力只读 ${R} 个向量，视频再长也一样。代价是所有帧都挤进这 ${R} 个向量，长视频里的细节和先后顺序要靠时间嵌入和潜变量自己记住。`)));
      return;
    }
    const side = h('div', { class: 'qf-side' });
    if (k === 0) side.append(
      h('p', null, h('b', null, '照论文的原理图从下往上读。'), '每帧过冻结的视觉编码器，得到 S 个特征（这里每帧画 3×3 = 9 格），加上这一帧的时间嵌入 t，所有帧再展平成一长串 X_f。每根蓝色竖条是其中一个特征向量。'),
      h('p', null, '只加时间嵌入，不加空间位置嵌入：论文发现加了没有帮助，卷积编码器的特征本身已经带着位置信息。训练时每段视频取 8 帧，推理时可以取到 30 帧，时间嵌入按需插值。单张图就是 T = 1 的特例。'));
    if (k === 1) {
      const W = 60 + 340 * (N + R) / (30 * S + R), wl = Math.max(6, W * R / (N + R)), lg = `linear-gradient(90deg, ${qvGrad})`;
      side.append(
        h('p', null, h('b', null, `彩色竖条是 ${R} 条可学习潜变量`), '（画了 8 条），和 Q-Former 的查询一样是参数，跟输入无关。它们当查询 Q，键和值是 X_f 和潜变量自己拼起来；注意力和前馈层后面都加回输入（残差）。'),
        h('span', { class: 'lbl' }, `一层的注意力矩阵：${R} 行（查询）× ${(N + R).toLocaleString()} 列（键）`),
        h('div', { class: 'pr-att', style: { width: W + 'px' } }, h('i', { class: 'vis', style: { flex: '1 1 auto' } }), h('i', { class: 'lat', style: { width: wl + 'px', background: lg } })),
        h('div', { class: 'calc', style: { gap: '18px', fontSize: '12.5px' } },
          h('span', null, h('span', { class: 'sw', style: { background: '#8fb0d6' } }), `读视觉特征：${N.toLocaleString()} 列`),
          h('span', null, h('span', { class: 'sw', style: { background: lg } }), `潜变量互相看：${R} 列`)),
        h('p', null, '键和值把视觉特征和潜变量拼在一起，同一个 softmax 里既读图、又让潜变量互相交换信息，省掉了一层单独的自注意力。原版 Perceiver 是交叉注意力和潜变量自注意力两步交替。'));
    }
    if (k === 2) side.append(
      h('p', null, h('b', null, '顶上的输出和潜变量颜色一一对应，深浅变了：'), '每条潜变量读过这段视频，内容就不同了。'),
      h('p', null, `拖动帧数：输入从 ${S} 到 ${(30 * S).toLocaleString()} 个特征，输出永远是 ${R} × ${D}。图片和视频都变成同样大小的一块，交给语言模型里的门控交叉注意力去读；同一段序列里有几张图，就有几块 ${R} 个向量。和 Q-Former 不同，它全程不碰文字，只靠语言模型的损失端到端训练，论文消融里比同等规模的 MLP 和普通 Transformer 都好。`));
    box.append(h('div', { class: 'qf-wrap' }, diagram(), side));
  }
  draw();
  return { step: i => { k = i; draw(); } };
};
