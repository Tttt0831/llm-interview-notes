/* 图 5.1　一张猫的照片穿过 Qwen3-VL：上方是立方体示意的全局数据流（正面贴真实数据），下方是当前这一步的计算 */
function photoGrid(src, size, o = {}) {
  // 照片 + 切块网格 + 跟踪框
  const wrap = h('div', { style: { position: 'relative', width: size + 'px', height: size + 'px', flex: 'none' } }, img(src, { style: { width: size + 'px', height: size + 'px', display: 'block', borderRadius: '2px' } }));
  const g = o.grid || 32, c = size / g;
  if (o.lines !== false) wrap.append(h('div', { style: { position: 'absolute', inset: 0, backgroundImage: `linear-gradient(#ffffff55 1px, transparent 1px), linear-gradient(90deg, #ffffff55 1px, transparent 1px)`, backgroundSize: `${c}px ${c}px` } }));
  if (o.mark) for (const [r, cc, rs, cs, col] of o.mark) wrap.append(h('div', { style: { position: 'absolute', left: cc * c + 'px', top: r * c + 'px', width: (cs || 1) * c + 'px', height: (rs || 1) * c + 'px', outline: `2px solid ${col || 'var(--track)'}`, outlineOffset: '0px' } }));
  if (o.heat) {
    const n = o.heat.n, mx = o.heat.max || Math.max(...o.heat.a);
    const cv = h('canvas', { width: n, height: n, style: { position: 'absolute', inset: 0, width: size + 'px', height: size + 'px', imageRendering: o.heat.smooth ? 'auto' : 'pixelated', mixBlendMode: 'multiply' } });
    const gx = cv.getContext('2d'), im = gx.createImageData(n, n);
    o.heat.a.forEach((v, i) => { const t = Math.min(1, v / mx), col = [255 - 40 * t, 255 - 200 * t, 255 - 230 * t]; im.data.set([col[0], col[1], col[2], 255], i * 4); });
    gx.putImageData(im, 0, 0); wrap.append(cv);
  }
  return wrap;
}
function patchCanvas(src, r, c, scale = 8, n = 16) {
  const cv = h('canvas', { width: n, height: n, style: { width: n * scale + 'px', height: n * scale + 'px', imageRendering: 'pixelated', outline: '2px solid var(--track)' } });
  const im = new Image();
  im.onload = () => cv.getContext('2d').drawImage(im, c * 16, r * 16, n, n, 0, 0, n, n);
  im.src = DATA.img[src];
  return cv;
}

FIG.vlmFlow = (st, fig) => {
  let v = 'cat';
  const head = h('div', { class: 'fhead' }), body = h('div');
  st.append(head, body);
  head.append(seg(['猫的照片', '狗的照片'], i => { v = i ? 'dog' : 'cat'; render(); fig.go(fig.k); }),
    h('span', { class: 'note' }, '切换照片，所有贴图、热图和概率都换成另一次真实前向的结果'));
  const PIX = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';
  const COL = { text: '#7ea3d6', vis: '#e3a25a', pad: '#c9c4bb', w: '#b9c0c7' };
  const chanRGB = (x, i) => { const c = Math.floor(i / 512), u = Math.max(0, Math.min(255, (x * .5 + .5) * 255)); return c === 0 ? [u, 0, 0] : c === 1 ? [0, u, 0] : [0, 0, u]; };

  function render() {
    body.innerHTML = '';
    const n = ND('vlm.' + v), P = 'vlm.' + v + '.', tr = n.track, tg = tr.tok, gr = Math.floor(tg / 16), gc = tg % 16;
    const photo = v + '512', pos = n.pos, ans = n.top[0], L = n.L, vs = n.vstart, ve = n.vend;
    const mkP = [tr.pidx / 1024, (tr.pidx + 1) / 1024], mkT = [tg / 256, (tg + 1) / 256], mkS = [tr.seqpos / L, (tr.seqpos + 1) / L];
    const seqTex = (visCol) => texBands([[0, vs, COL.text], [vs, ve + 1, visCol], [ve + 1, L, COL.text]], L);
    const it = (s, f, name, o, note) => cubeItem(name, o, note, { 'data-s': s, 'data-f': f });
    // ---------- 上：全局数据流（立方体示意，正面贴真实数据的缩略图） ----------
    const lk = (s, name, sub, kind, stack) => link(name, sub, { kind, stack, attrs: { 'data-s': s } });
    const frow = (...k) => h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, ...k);
    const rowL = t => h('div', { class: 'lbl', style: { width: '44px', flex: 'none' } }, t);
    const top = h('div', { class: 'vstack', style: { gap: '4px' } },
      frow(rowL('视觉'),
        it(0, '0', '① 照片', { w: 52, hgt: 52, d: 10, stack: [{ tex: photo }, { fill: '#58a55c' }, { fill: '#4f7fd9' }], dims: { h: '512', w: '512', d: '3' } }),
        lk(1, '切块', '16×16 · 2 帧', 'op'),
        it(1, '1', '② 图块', { w: 46, hgt: 52, tex: v + '_pix_thumb', mark: mkP, dims: { h: '1024', w: '1536' } }),
        lk(2, 'W<sub>patch</sub> + 位置', '1536 → 1024', 'lin'),
        it(2, '2', '③ 嵌入', { w: 42, hgt: 52, tex: v + '_pe_thumb', mark: mkP, dims: { h: '1024', w: '1024' } }),
        lk(3, 'ViT', '24 层', 'enc', true),
        it(3, '3', '④ ViT 输出', { w: 42, hgt: 52, tex: v + '_vit_thumb', mark: mkP, dims: { h: '1024', w: '1024' } }),
        lk(4, 'merger', '2×2 → 1 · MLP', 'mlp'),
        it(4, '4', '⑤ 视觉 token', { w: 54, hgt: 26, tex: v + '_out_thumb', mark: mkT, dims: { h: '256', w: '2048' } })),
      frow(rowL('文字'),
        h('div', { class: 'citem', 'data-s': 5 }, h('div', { class: 'cn' }, '提示词'), h('div', { class: 'note', style: { fontSize: '11.5px', lineHeight: 1.45, width: '128px' } }, `${vs} 个 token + &lt;|image_pad|&gt;×256 + ${L - ve - 1} 个 token`.replace(/&lt;/g, '<').replace(/&gt;/g, '>'))),
        lk(5, '嵌入表 E', '查表', 'emb'),
        it(5, '5', '占位的序列', { w: 54, hgt: 56, tex: seqTex(COL.pad), dims: { h: String(L), w: '2048' } }),
        lk(6, '按位置替换', '用 ⑤ 覆盖占位行', 'op'),
        it(6, '6,7', '⑥ 输入序列', { w: 54, hgt: 56, tex: seqTex(COL.vis), mark: mkS, dims: { h: String(L), w: '2048' } }),
        lk(8, 'LLM', '28 层', 'llm', true),
        h('div', { class: 'citem', 'data-s': 8, 'data-f': '8,9' }, h('div', { class: 'cn' }, '⑦ 下一个字'),
          h('span', { style: { font: '700 30px var(--serif)', color: 'var(--accent)', lineHeight: 1.2 } }, ans.t), h('span', { class: 'num' }, pct(ans.p)))));
    body.append(top);

    // ---------- 下：当前这一步的计算 ----------
    const ins = h('div', { class: 'insets' });
    const pv = T(P + 'pv').a;
    const box = (k, ...kids) => at(`${k}-${k}`, null, h('div', { class: 'vstack', style: { gap: '10px' } }, ...kids));
    const note = (t, w = 860) => h('div', { class: 'note', style: { maxWidth: w + 'px' }, html: t });
    // 0 切块
    ins.append(box(0, h('div', { class: 'calc', style: { gap: '22px' } },
      photoGrid(photo, 208, { mark: [[tr.r, tr.c]] }), arrow(),
      h('div', { class: 'vstack', style: { alignItems: 'center' } }, patchCanvas(photo, tr.r, tr.c, 7), h('span', { class: 'note' }, `第 ${tr.r} 行第 ${tr.c} 列，16×16 像素`)),
      note('照片缩放到 512×512（边长必须是 32 的倍数：16 像素一块，之后再 2×2 合并）。每 16×16 像素是一个图块，共 32×32 = 1024 块。粉框是我们一路跟踪的那一块，落在猫的左眼上。', 320))));
    // 1 展平
    const pc = cropInto(cube({ w: 44, hgt: 44, d: 9, stack: [{ tex: PIX }, { fill: '#58a55c' }, { fill: '#4f7fd9' }], dims: { h: '16', w: '16', d: '3' } }), photo, tr.c * 16, tr.r * 16, 16, 16);
    ins.append(box(1, h('div', { class: 'cflow', style: { flexWrap: 'nowrap' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '一个图块'), pc),
      link('复制 2 帧 · 展平', '3 × 2 × 16 × 16', { kind: 'op' }),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '一行：1536 个数'), vslab(pv, { w: 330, hgt: 14, rgb: chanRGB }), h('div', { class: 'cnote' }, 'R（2 帧） · G（2 帧） · B（2 帧）')),
      link('1024 块各一行', '', { kind: 'op' }),
      cubeItem('[1024, 1536]', { w: 46, hgt: 52, tex: v + '_pix_thumb', mark: mkP, dims: { h: '1024', w: '1536' } })),
      note(`颜色就是像素本身：每个数先除以 255，再减 0.5 除以 0.5，落在 −1 到 1 之间。复制成两帧，是为了和视频共用同一个切块层（视频每 2 帧切一块）。1024 行的顺序不是逐行扫描：同一个 2×2 合并组的 4 块排在相邻 4 行，跟踪的这块是第 ${tr.pidx} 行（粉带）。`)));
    // 2 切块嵌入 + 位置
    ins.append(box(2, h('div', { class: 'cflow', style: { flexWrap: 'nowrap' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '像素向量'), vslab(pv, { w: 180, rgb: chanRGB })),
      link('W<sub>patch</sub>', '1536×1024', { kind: 'lin' }),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '切块嵌入'), vslab(T(P + 'pe').a, { w: 120 })),
      h('span', { class: 'op' }, '+'),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '位置编码'), vslab(T(P + 'pos').a, { w: 120 })),
      h('span', { class: 'op' }, '='),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '进入 ViT'), vslab(T(P + 'pe+pos').a, { w: 120 }))),
      note('切块层在官方实现里是核大小等于步长的 Conv3d，对每个图块恰好就是一次 1536 → 1024 的线性变换。位置编码是 48×48 张可学习的向量，按 32×32 的网格双线性插值得到；ViT 里还有二维 RoPE。从这里开始，颜色不再是像素颜色，而是特征的数值（红正蓝负）。')));
    // 3 ViT
    const pcas = [['pe', '进入 ViT'], ['b5', '第 5 层后'], ['b11', '第 11 层后'], ['b23', '第 23 层后']];
    ins.append(box(3, h('div', { class: 'calc', style: { gap: '14px', alignItems: 'flex-start' } },
      ...pcas.map(([k, t]) => h('div', { class: 'vstack', style: { alignItems: 'center' } }, photoGrid(v + '_pca_' + k, 116, { lines: false, mark: [[tr.r, tr.c]] }), h('span', { class: 'note' }, t))),
      h('div', { class: 'vstack', style: { alignItems: 'center' } }, photoGrid(photo, 116, { lines: false, heat: { a: n.vattn[11], n: 32 }, mark: [[tr.r, tr.c]] }), h('span', { class: 'note' }, '第 11 层：这块看向哪里'))),
      note('前四张图把每块的 1024 维特征用主成分投成三种颜色，颜色接近 = 特征接近（每块先做 LayerNorm，和 merger 的输入一致）。第 5 层还主要反映颜色和纹理；第 11 层已经按部位分组：眼睛、鼻子、耳朵、背景各成一片；到第 23 层，大部分图块反而变得很像，只有眼睛等少数部位突出，另有零散的离群块。24 层双向注意力让每一块都混进了全图的信息，这一点第 9 章的遮挡实验会再用到。' + (v === 'cat' ? '最右图是跟踪的左眼块在第 11 层的注意力（16 头平均）：除了自己，它主要看向另一只眼睛。' : '最右图是跟踪的那一块在第 11 层的注意力（16 头平均）。'))));
    // 4 merger
    const ln = T(P + 'g.ln');
    const four = h('div', { class: 'vstack', style: { gap: '4px' } });
    for (let j = 0; j < 4; j++) {
      const rr = gr * 2 + (j >> 1), cc = gc * 2 + (j & 1);
      four.append(h('div', { class: 'calc', style: { gap: '6px' } }, patchCanvas(photo, rr, cc, 1.25), vslab(ln.a.subarray(j * 1024, (j + 1) * 1024), { w: 64, hgt: 11, d: 7, scale: ln.ds, dimw: j === 3 ? '1024' : ' ', cube: { padB: j === 3 ? 16 : 1 } })));
    }
    ins.append(box(4, h('div', { class: 'cflow', style: { flexWrap: 'nowrap' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '2×2 的 4 块（ViT 输出 → LayerNorm）'), four),
      link('拼接', '4 × 1024', { kind: 'op' }),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, '拼接后'), vslab(ln.a, { w: 120, scale: ln.ds })),
      link('W<sub>1</sub> · GELU', '4096×4096', { kind: 'mlp' }),
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, 'GELU 后'), vslab(T(P + 'g.gelu').a, { w: 120 })),
      link('W<sub>2</sub>', '4096×2048', { kind: 'lin' }),
      h('div', { class: 'citem' }, h('div', { class: 'cn', style: { color: 'var(--vis)' } }, '1 个视觉 token'), vslab(T(P + 'g.out').a, { w: 110 }))),
      h('div', { class: 'calc', style: { gap: '16px' } }, h('span', { class: 'big-eq' }, '上面完整算了一组：4 块 → 1 个 token。256 组各算一次 →'),
        cubeItem('[256, 2048]', { w: 54, hgt: 26, tex: v + '_out_thumb', mark: mkT, dims: { h: '256', w: '2048' } })),
      note(`这就是 merger（也叫 MLP projector）：两层全连接，把 ViT 的 1024 维特征换到语言模型的 2048 维空间，同时把 token 数压到 1/4。跟踪的眼睛块属于第 ${tg} 号视觉 token。`)));
    // 5 文字与占位
    const tl = h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '3px', alignItems: 'center', maxWidth: '980px' } });
    n.toks.forEach((t, i) => {
      if (t == null) { if (i === vs) tl.append(h('span', { class: 'tok vis', title: 'ID 151655 重复 256 次' }, '<|image_pad|> × 256')); return; }
      tl.append(h('span', { class: 'vstack', style: { alignItems: 'center', gap: '1px' } }, tokEl(t), h('span', { class: 'id', style: { fontSize: '10px' } }, n.ids[i])));
    });
    const tw = tokText(n.toks[ve + 2]);
    ins.append(box(5, tl,
      h('div', { class: 'cflow' },
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, `「${tw}」查词表`), vslab(row(P + 'txtemb', vs + 1), { w: 200 })),
        h('div', { style: { width: '30px' } }),
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, '&lt;|image_pad|&gt; 查词表'), vslab(T(P + 'padrow').a, { w: 200 }), h('div', { class: 'cnote' }, `256 个占位符查到 256 行一模一样的向量（模长 ${fmt(n.padnorm, 2)}）`)),
        h('div', { style: { width: '30px' } }),
        cubeItem(`[${L}, 2048]`, { w: 54, hgt: 56, tex: seqTex(COL.pad), dims: { h: String(L), w: '2048' } }, '灰色 = 占位')),
      note('处理器先根据图片大小算出需要 256 个视觉 token，就在文字里放 256 个 &lt;|image_pad|&gt; 占位，前后用 &lt;|vision_start|&gt;、&lt;|vision_end|&gt; 包起来。整段文本照常查词表。')));
    // 6 替换
    ins.append(box(6, h('div', { class: 'cflow', style: { flexWrap: 'nowrap' } },
      cubeItem('替换前', { w: 54, hgt: 56, tex: seqTex(COL.pad), mark: mkS, dims: { h: String(L), w: '2048' } }),
      link('masked_scatter', '', { kind: 'op' }),
      cubeItem('替换后', { w: 54, hgt: 56, tex: seqTex(COL.vis), mark: mkS, dims: { h: String(L), w: '2048' } }),
      h('div', { style: { width: '24px' } }),
      h('div', { class: 'vstack', style: { gap: '6px' } },
        h('div', { class: 'calc' }, h('span', { class: 'lab' }, `第 ${tr.seqpos} 行`), vslab(T(P + 'padrow').a, { w: 160 }), h('span', { class: 'note' }, '占位向量')),
        h('div', { class: 'calc' }, h('span', { class: 'lab' }, '→'), vslab(T(P + 'g.out').a, { w: 160 }), h('span', { class: 'note' }, `第 ${tg} 号视觉 token（模长 ${fmt(n.tokvnorm, 1)}）`)))),
      h('pre', null, 'image_mask = input_ids == 151655                 # 哪些位置是占位符\ninputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)   # 按顺序整行覆盖'),
      note(`语言模型不需要视觉 token 的「词表 ID」：它接收的本来就是 2048 维向量序列，ID 只用来在查表之后找到要覆盖的位置。替换后第 0 层看到的是「${vs} 行文字 + 256 行视觉 + ${L - ve - 1} 行文字」。它能读懂这些视觉向量，是因为对齐训练让 merger 把图像特征映射到了语言模型熟悉的方向上（第 9 章）。`)));
    // 7 M-RoPE
    const tpos = (i) => `(${pos[0][i]}, ${pos[1][i]}, ${pos[2][i]})`;
    const ptab = h('table', { class: 't compact', style: { margin: 0 } },
      h('tr', null, h('th', null, '序列位置'), h('th', null, 'token'), h('th', null, '位置 (t, h, w)')),
      ...[0, 1, 2, 3, vs, vs + 1, vs + 15, vs + 16, tr.seqpos, ve, ve + 1, ve + 2, L - 1].map(i => h('tr', { style: i === tr.seqpos ? { background: '#fde8ef' } : null }, h('td', { class: 'num' }, i), h('td', null, n.toks[i] == null ? `视觉 #${i - vs}` : tokText(n.toks[i])), h('td', { class: 'num' }, tpos(i)))));
    ins.append(box(7, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px' } }, ptab,
      note(`M-RoPE 给每个 token 三个位置坐标。文字的三个坐标相同，退化成普通 RoPE。视觉 token 的 t 相同，h、w 是它在 16×16 网格里的行列号再加上起始偏移，所以「上下相邻」「左右相邻」的关系被保留下来。图片之后的文字从 ${pos[0][ve + 1]} 继续编号，而不是从序列位置 ${ve + 1}：一张图只占 16 个位置的跨度。跟踪的视觉 token 在网格第 ${gr} 行第 ${gc} 列。`, 420))));
    // 8 读图
    const sel = h('input', { type: 'range', min: 0, max: 28, value: 28, style: { width: '220px' } });
    const hm = h('div'), lab = h('span', { class: 'num' });
    const drawL = () => { const l = +sel.value; hm.innerHTML = ''; hm.append(photoGrid(photo, 208, { grid: 16, lines: false, heat: { a: layerAttn(n, P, l === 28 ? 'avg' : l), n: 16 }, mark: [[gr * 2, gc * 2, 2, 2]] })); lab.textContent = l === 28 ? '28 层平均' : `第 ${l} 层（16 头平均）`; };
    sel.addEventListener('input', drawL); drawL();
    const tshare = layerVisShare(n, P);
    ins.append(box(8, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '24px' } },
      h('div', { class: 'vstack' }, hm, h('div', { class: 'calc' }, sel, lab)),
      h('div', { class: 'vstack', style: { maxWidth: '460px' } },
        note('最后一个位置（要预测答案的那一行）分给 256 个视觉 token 的注意力，叠在照片上，可拖动逐层查看。粉框是跟踪的视觉 token（2×2 个图块）。'),
        note(`每层分给整张图的注意力合计：${tshare.map((x, i) => i % 4 === 0 ? `第 ${i} 层 ${pct(x, 0)}` : null).filter(Boolean).join('，')}。其余大多停在第一个 token（注意力汇）上。`),
        note('DeepStack：ViT 第 5、11、17 层的中间特征经过各自的 merger，直接加到语言模型第 0、1、2 层输出的视觉位置上（第 8 章）。')))));
    // 9 输出
    const other = n.top.find(d => d.extra);
    ins.append(box(9, h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '30px' } },
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '下一个字（前 6 名）'), pbars(n.top, 6)),
      note(`和第 1 章完全相同：最后一行乘词表矩阵，再 softmax。「${ans.t}」${pct(ans.p)}，「${other.t}」${other.p < 1e-5 ? '不到 0.001%' : pct(other.p, 3)}。切换到${v === 'cat' ? '狗' : '猫'}的照片，同一句提问答「${v === 'cat' ? '汪' : '喵'}」。整个过程中，语言模型的输入里从没出现过「${v === 'cat' ? '猫' : '狗'}」这个字，它是从 256 个视觉向量里读出来的。`, 440))));
    body.append(ins);
  }
  render();
};
function layerAttn(n, P, l) {
  const A = T(P + 'attnvis').a, out = new Float32Array(256);
  const ls = l === 'avg' ? [...Array(28).keys()] : [l];
  for (const L of ls) for (let hd = 0; hd < 16; hd++) for (let j = 0; j < 256; j++) out[j] += A[(L * 16 + hd) * 256 + j];
  return out;
}
function layerVisShare(n, P) {
  const A = T(P + 'attnvis').a, r = [];
  for (let L = 0; L < 28; L++) { let s = 0; for (let hd = 0; hd < 16; hd++) for (let j = 0; j < 256; j++) s += A[(L * 16 + hd) * 256 + j]; r.push(s / 16); }
  return r;
}
