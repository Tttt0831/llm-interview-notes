/* ===== 第五部分补充：注意力、MoE 和量化的算子实现 =====
   数字来源：FlashAttention-2（Dao, 2023）、FlashAttention-3（Shah et al., 2024）、Flash-Decoding（Dao, Haziza, Massa, Sizov, 2023）、
   MegaBlocks（Gale et al., 2022）、DeepEP / DeepGEMM 的 README、Marlin（Frantar et al., 2024）。H100、本书模型的常数见 95_ops.js。 */
const KN_LANE = (lab, blocks, w, lw = 120) => h('div', { class: 'cg-lane' }, h('span', { class: 'lbl', style: { width: lw + 'px' } }, lab), h('div', { class: 'cg-track', style: { width: w + 'px' } }, ...blocks));
const KN_BLK = (x0, x1, px, bg, t) => h('i', { title: t, style: { left: x0 * px + 'px', width: Math.max(1, (x1 - x0) * px - 1) + 'px', background: bg } }, t ? h('span', { class: 'kn-bt' }, t) : null);

/* 图 23.2　FlashAttention 1 → 2 → 3：同一个算法，怎样再快两倍、再快一倍 */
FIG.faVersions = (st, fig) => {
  let k = 0;
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const TB = ['#4f7fd9', '#c26a12', '#2b8a3e', '#7a3fd6'];
  const order = (fa2) => {                 // 4 个 Q 行块 × 4 个 K/V 列块，格子里写访问顺序
    const g = h('div', { class: 'fv-grid' });
    g.append(h('span'), ...[0, 1, 2, 3].map(j => h('span', { class: 'fv-h' }, 'K/V' + (j + 1))));
    for (let i = 0; i < 4; i++) {
      g.append(h('span', { class: 'fv-h' }, 'Q' + (i + 1)));
      for (let j = 0; j < 4; j++) g.append(h('i', { style: fa2 ? { background: TB[i] + '26', borderColor: TB[i] } : {} }, fa2 ? j + 1 : j * 4 + i + 1));
    }
    return g;
  };
  function draw() {
    box.innerHTML = ''; side.innerHTML = '';
    if (k === 0) {
      const N = 8192, d = 128, Tb = N / 128;
      box.append(h('div', { class: 'calc', style: { gap: '30px', alignItems: 'flex-start', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '6px', alignItems: 'center' } }, h('span', { class: 'lbl' }, 'FA1：外层 K/V，内层 Q'), order(false),
          h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '230px' } }, '每走一格都要把 O、m、ℓ 从显存读进来、再写回去')),
        h('div', { class: 'vstack', style: { gap: '6px', alignItems: 'center' } }, h('span', { class: 'lbl' }, 'FA2：外层 Q，内层 K/V'), order(true),
          h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '230px' } }, '一种颜色是一个线程块，4 行同时算；O 一直留在片上'))),
        h('table', { class: 't compact', style: { margin: '10px 0 0' } }, h('tr', null, h('th', null, `一个头，N = ${N}，块 128`), h('th', null, 'O 的显存读写'), h('th', null, '批 1、16 头时的线程块数')),
          h('tr', null, h('td', null, 'FA1'), h('td', { class: 'num' }, fmt(2 * Tb * N * d * 2 / 1e6, 0) + ' MB'), h('td', { class: 'num' }, '16')),
          h('tr', null, h('td', null, 'FA2'), h('td', { class: 'num' }, fmt(N * d * 2 / 1e6, 0) + ' MB'), h('td', { class: 'num' }, (16 * Tb).toLocaleString()))));
      side.append(h('p', null, h('b', null, 'FA2 第一个改动是把两层循环对调。'), 'FA1 外层遍历 K/V 块、内层遍历 Q 块，每个 Q 块的输出 O 和统计量 m、ℓ 在内层每一步都要从显存读进来、更新、写回去。FA2 外层遍历 Q 块，一个线程块拿着一块 Q 把全部 K/V 扫完，O 始终在片上，最后写一次。'),
        h('p', null, '顺带解决了并行度：FA1 只按「批 × 头」分线程块，长序列、小批量时线程块比 SM 还少（A100 有 108 个 SM）；FA2 的各个 Q 块互相独立，可以再按序列长度并行。反向传播改成按 K/V 块并行，dQ 用原子加累加。'));
    }
    if (k === 1) {
      const c1 = ['S = Q Kⱼᵀ', 'm_b = rowmax(S)　P = exp(S − m_b)', 'ℓ_b = rowsum(P)　m_new = max(m, m_b)', 'ℓ_new = e^(m−m_new)·ℓ + e^(m_b−m_new)·ℓ_b', 'O = (ℓ·e^(m−m_new)·O', '　　+ e^(m_b−m_new)·P Vⱼ) / ℓ_new', '写回 O、m、ℓ'];
      const c2 = ['S = Q Kⱼᵀ', 'm_new = max(m, rowmax(S))', 'P = exp(S − m_new)', 'ℓ = e^(m−m_new)·ℓ + rowsum(P)', 'Õ = e^(m−m_new)·Õ + P Vⱼ', '循环结束：O = Õ / ℓ，只存 L = m + log ℓ'];
      const col = (t, L, hi) => h('div', { class: 'vstack', style: { gap: '3px', maxWidth: '330px' } }, h('span', { class: 'lbl' }, t), ...L.map((x, i) => h('code', { class: 'fv-l' + (hi.includes(i) ? ' hi' : '') }, x)));
      box.append(h('div', { class: 'calc', style: { gap: '22px', alignItems: 'flex-start', flexWrap: 'nowrap' } }, col('FA1：每块都重新归一化', c1, [4, 5, 6]), col('FA2：最后才除一次', c2, [5])),
        h('div', { style: { marginTop: '10px' } }, barRows([{ t: '矩阵乘（Tensor Core）', v: 312, c: '#4f7fd9' }, { t: '其他运算（FP32）', v: 19.5, c: '#c26a12' }], { f: v => v + ' TFLOPS', lw: 150, bw: 260 })),
        h('span', { class: 'note', style: { fontSize: '12px' } }, 'A100 的峰值：同样一次浮点运算，不走矩阵乘就贵 16 倍'));
      side.append(h('p', null, h('b', null, '第二个改动：少做矩阵乘以外的运算。'), 'A100 的 FP16 矩阵乘峰值 312 TFLOPS，其他 FP32 运算只有 19.5 TFLOPS，一次非矩阵运算相当于 16 次矩阵运算。FA1 每处理一块 K/V 都把输出重新归一化一次（粉色行）；FA2 让输出保持未归一化的 Õ，循环结束才除以 ℓ。'),
        h('p', null, '反向传播只需要每行的 logsumexp：L = m + log ℓ，FA2 只存这一个数，不再分别存 m 和 ℓ。'));
    }
    if (k === 2) {
      const warp = (lab, cls) => h('div', { class: 'vstack', style: { gap: '6px', alignItems: 'center' } }, h('span', { class: 'lbl' }, lab), h('div', { class: 'fv-tb ' + cls },
        ...[0, 1, 2, 3].map(w => h('i', { style: { background: TB[w] + '33', borderColor: TB[w] } }, 'warp ' + (w + 1)))));
      box.append(h('div', { class: 'calc', style: { gap: '36px', alignItems: 'flex-start', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '6px', alignItems: 'center' } }, warp('FA1：split-K，4 个 warp 分 K/V', 'col'), h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '240px' } }, '每个 warp 只算出部分和，要写进共享内存、同步、再相加')),
        h('div', { class: 'vstack', style: { gap: '6px', alignItems: 'center' } }, warp('FA2：split-Q，4 个 warp 分 Q', 'row'), h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '240px' } }, '每个 warp 负责自己那几行，K/V 大家共用，不需要互相通信'))));
      side.append(h('p', null, h('b', null, '第三个改动在线程块内部。'), '一个线程块通常有 4 个 warp。FA1 把 K、V 按列分给 4 个 warp，每个 warp 只算出 QKᵀ 的一部分，必须经共享内存交换、同步后才能做 softmax 和乘 V。FA2 改成把 Q 按行分给 4 个 warp，K、V 所有 warp 都能读，每个 warp 独立算完自己的行。'),
        h('p', null, '三个改动合起来，FA2 比 FA1 快约 2 倍（1.7–3.0 倍），在 A100 上达到理论峰值的 50%–73%，最高 230 TFLOPs/s；端到端训练 GPT 每张 A100 达到 225 TFLOPs/s，即 72% 的 MFU。'));
    }
    if (k === 3) {
      const PX = 8, END = 72, G = 6, S = 6, row = (lab, segs) => KN_LANE(lab, segs.filter(q => q[1] <= END).map(([a, b, c, t]) => KN_BLK(a, b, PX, c, t)), END * PX, 150);
      const C = { g: '#4f7fd9', s: '#c26a12', l: '#9aa7b5' };
      const serial = [], ping1 = [], ping2 = [], tma = [];
      for (let i = 0; i < 4; i++) { const o = i * (2 * G + S); serial.push([o, o + G, C.g, 'GEMM0'], [o + G, o + G + S, C.s, 'softmax'], [o + G + S, o + 2 * G + S, C.g, 'GEMM1']); }
      for (let i = 0; i < 3; i++) { const o = i * 4 * G; ping1.push([o, o + 2 * G, C.g, 'GEMM'], [o + 2 * G, o + 2 * G + S, C.s, 'softmax']); ping2.push([o + 2 * G, o + 4 * G, C.g, 'GEMM'], [o + 4 * G, o + 4 * G + S, C.s, 'softmax']); }
      for (let o = 0; o < END; o += 2 * G) tma.push([o, o + 4, C.l, o ? '' : 'K/V']);
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '时间线（示意）：蓝色占用 Tensor Core，橙色是 softmax 的指数运算'),
        h('span', { class: 'note', style: { fontSize: '12px' } }, '不重叠（FA2 的做法）：Tensor Core 等 softmax'), row('warpgroup', serial),
        h('span', { class: 'note', style: { fontSize: '12px', marginTop: '6px' } }, 'ping-pong（FA3）：两个 warpgroup 轮流用 Tensor Core'),
        row('warpgroup 1', ping1), row('warpgroup 2', ping2), row('生产者 warp（TMA）', tma),
        h('div', { style: { marginTop: '8px' } }, barRows([{ t: 'FP16 矩阵乘', v: 989, c: '#4f7fd9' }, { t: '指数等特殊函数', v: 3.9, c: '#c26a12' }], { f: v => v + ' TFLOPS', lw: 150, bw: 260 }))));
      side.append(h('p', null, h('b', null, 'FA2 在 H100 上只用到峰值的 35%。'), 'H100 的 FP16 矩阵乘有 989 TFLOPS，指数这类特殊函数只有 3.9 TFLOPS。头宽 128 时矩阵乘的运算量是指数的 512 倍，但指数的吞吐低 256 倍，算下来指数要占矩阵乘一半的时间，Tensor Core 有一半时间在等 softmax。'),
        h('p', null, 'FlashAttention-3 用了 Hopper 的三样新东西：生产者 warp 专门用 TMA 搬数据，消费者 warp 专门用异步的 wgmma 算矩阵乘（warp 专门化）；两个 warpgroup 错开半拍，一个算 softmax 时另一个用 Tensor Core（ping-pong），论文里这一项把头宽 128、长 8192 的前向从 570 提到 620–640 TFLOPS；warpgroup 内部再把这一块的 softmax 和下一块的矩阵乘做成两级流水。'));
    }
    if (k === 4) {
      const R = [['FA1 · A100', 25, 40, '#9aa7b5'], ['FA2 · A100', 50, 73, '#4f7fd9'], ['FA2 · H100', 35, 35, '#9aa7b5'], ['FA3 · H100 FP16', 75, 75, '#c26a12']];
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '注意力前向占理论峰值的比例（各论文报告的范围）'),
        h('div', { class: 'fv-bars' }, ...R.flatMap(([t, a, b, c]) => [h('span', { class: 'lbl' }, t), h('div', { class: 'fv-tr' }, h('i', { style: { left: a * 4 + 'px', width: Math.max(4, (b - a) * 4) + 'px', background: c } }), h('i', { class: 'fv-bg', style: { width: a * 4 + 'px' } })),
          h('span', { class: 'num' }, a === b ? a + '%' : `${a}–${b}%`)])),
        h('table', { class: 't compact', style: { margin: '10px 0 0' } }, h('tr', null, h('th', null, '版本'), h('th', null, '关键改动'), h('th', null, '结果')),
          h('tr', null, h('td', null, 'FA1（2022）'), h('td', null, '分块 + 在线 softmax，N×N 不写回显存'), h('td', null, 'A100 峰值的 25–40%')),
          h('tr', null, h('td', null, 'FA2（2023）'), h('td', null, '循环对调、按序列并行、少做非矩阵运算、split-Q'), h('td', null, '约 2 倍，50–73%')),
          h('tr', null, h('td', null, 'FA3（2024）'), h('td', null, 'warp 专门化 + TMA、ping-pong 重叠 softmax、FP8'), h('td', null, 'H100 上再快 1.5–2.0 倍，FP16 最高 740 TFLOPs/s')))));
      side.append(h('p', null, h('b', null, '三代 FlashAttention 算的是同一个精确的注意力，'), '差别全在怎样贴合硬件：FA1 解决显存读写，FA2 解决并行度和非矩阵运算，FA3 解决 Hopper 上计算单元之间的等待。'),
        h('p', null, 'FA3 的 FP8 版本接近 1.2 PFLOPs/s。FP8 的难点是离群值：它按块量化，并在量化前把 Q、K 乘一个随机正交矩阵（Hadamard 变换加随机符号），把离群值摊到各个维度上，论文报告误差比按张量量化的 FP8 注意力低 2.6 倍。'));
    }
  }
  draw();
  return { step: i => { k = i; draw(); } };
};

/* 图 23.3　Flash-Decoding：解码时只有一行查询，把 K/V 切开并行，再用 logsumexp 合并 */
FIG.flashDecode = (st, fig) => {
  let k = 0, bi = 0, ci = 1, si = 2;
  const BS = [1, 4, 16, 64], CT = [4096, 32768, 131072], SP = [1, 4, 16, 64];
  const bSeg = seg(BS.map(String), i => { bi = i; draw(); }, 0), cSeg = seg(['4K', '32K', '128K'], i => { ci = i; draw(); }, 1), sSeg = seg(SP.map(String), i => { si = i; draw(); }, 2);
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '批大小'), bSeg, h('span', { class: 'lbl' }, '上下文'), cSeg, h('span', { class: 'lbl fd-s' }, '切成几段'), sSeg);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(head, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const att = (B, T, s) => { const blocks = B * OM.nkv * s, occ = Math.min(1, blocks / HW.sm), bytes = B * T * 2 * OM.nkv * OM.hd * 2; return { blocks, occ, t: bytes / (HW.bw * occ) + (s > 1 ? 3e-6 : 0) }; };
  function draw() {
    const B = BS[bi], T = CT[ci], s = k === 0 ? 1 : SP[si];
    head.style.display = k === 2 ? 'none' : ''; sSeg.style.display = head.querySelector('.fd-s').style.display = k === 1 || k === 3 ? '' : 'none';
    box.innerHTML = ''; side.innerHTML = '';
    if (k !== 2) {
      const a = att(B, T, s), a1 = att(B, T, 1);
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, `H100 的 132 个 SM：线程块 = 批 ${B} × ${OM.nkv} 组 KV 头 × ${s} 段 = ${a.blocks.toLocaleString()}`),
        h('div', { class: 'fd-sm' }, ...Array.from({ length: HW.sm }, (_, i) => h('i', { class: i < a.blocks ? 'on' : '' }))),
        h('span', { class: 'num', style: { fontSize: '12.5px' } }, `占用 ${pct(a.occ, 0)} 的 SM　一层注意力约 ${us(a.t)}` + (s > 1 ? `（不切分 ${us(a1.t)}，快 ${fmt(a1.t / a.t, 1)} 倍）` : ''))));
    }
    if (k === 0) side.append(h('p', null, h('b', null, '训练和预填充时，FlashAttention 按「批 × 头 × Q 块」分线程块，'), '几千个 token 的查询有足够多的块把 GPU 填满。解码时每个请求只有 1 个查询，Q 块只有一个，线程块数就是「批 × 头」。'),
      h('p', null, `本书模型有 ${OM.nkv} 组 KV 头，批大小 1 时只有 ${OM.nkv} 个线程块，132 个 SM 大部分闲着；每个线程块却要独自把整段 KV 缓存读完。Flash-Decoding 的作者在 A100 上的说法更直接：批大小 1 时，FlashAttention 用不到 GPU 的 1%。`));
    if (k === 1) side.append(h('p', null, h('b', null, '把 K/V 沿长度切成几段，'), '每段交给一个线程块，用 FlashAttention 算出这一段的部分结果，并多写一个数：这一段每行的 logsumexp。线程块数乘上段数，SM 就填满了。'),
      h('p', null, '切分本身只是换一种看法（视图），不搬数据。图中耗时按「KV 缓存字节 ÷（带宽 × SM 占用比例）」粗估，即假设带宽按忙碌的 SM 数成比例分到，再加 3 µs 的合并开销；切得太细，合并的开销就超过收益，所以实际实现按批大小和长度自动选段数。'));
    if (k === 2) {
      const sc = [1.2, -0.3, 2.8, 0.5, 3.1, -1.0, 0.0, 2.2, 1.7, -0.6, 2.9, 0.4], vv = [0.5, -1.2, 0.8, 0.1, 1.5, -0.7, 0.3, -0.2, 1.1, 0.6, -0.9, 0.4];
      const part = c => { const S = sc.slice(c * 4, c * 4 + 4), V = vv.slice(c * 4, c * 4 + 4), m = Math.max(...S), l = S.reduce((a, x) => a + Math.exp(x - m), 0); return { o: S.reduce((a, x, i) => a + Math.exp(x - m) * V[i], 0) / l, lse: m + Math.log(l) }; };
      const P = [0, 1, 2].map(part), lse = Math.log(P.reduce((a, p) => a + Math.exp(p.lse), 0)), o = P.reduce((a, p) => a + Math.exp(p.lse - lse) * p.o, 0);
      const mm = Math.max(...sc), den = sc.reduce((a, x) => a + Math.exp(x - mm), 0), direct = sc.reduce((a, x, i) => a + Math.exp(x - mm) * vv[i], 0) / den;
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '一个查询、12 个键，切成 3 段（值取一维方便手算）'),
        h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, '段'), h('th', null, '分数'), h('th', null, '这一段的输出 oⱼ'), h('th', null, 'lseⱼ'), h('th', null, '权重 e^(lseⱼ − lse)')),
          ...P.map((p, c) => h('tr', null, h('td', null, c + 1), h('td', { class: 'num' }, sc.slice(c * 4, c * 4 + 4).map(x => fmt(x, 1)).join('  ')), h('td', { class: 'num' }, fmt(p.o, 4)), h('td', { class: 'num' }, fmt(p.lse, 4)), h('td', { class: 'num' }, fmt(Math.exp(p.lse - lse), 4))))),
        ipEq(`lse = log Σ e^(lseⱼ) = ${fmt(lse, 4)}　o = Σ e^(lseⱼ − lse)·oⱼ = ${fmt(o, 4)}　直接算整行 = ${fmt(direct, 4)}`, '12.5px')));
      side.append(h('p', null, h('b', null, '合并只需要每段的输出和 logsumexp。'), '某一段的 lse 是这段分母的对数；全行的分母是各段分母之和，所以 e^(lseⱼ − lse) 正好是第 j 段在整行 softmax 里所占的比重，按它把各段输出加权相加，结果和一次算完整行相同（只差浮点舍入）。'),
        h('p', null, '这和 FlashAttention 内部的在线 softmax、第 33 章环形注意力合并各卡结果是同一个公式。'));
    }
    if (k === 3) side.append(h('p', null, h('b', null, '什么时候最有用：上下文长、批量小。'), '这时 KV 缓存很大，线程块又少。论文作者在 A100 上用 CodeLlama-34B 测试，长度从 512 到 64K：注意力本身最高快 50 倍，端到端生成最高快 8 倍，序列越长差距越大。'),
      h('p', null, '批量大的时候「批 × 头」已经够多，切分没有好处，图里把批大小调到 64 可以看到。现在主流的解码 kernel（如 FlashInfer、DeepSeek 针对 MLA 的 FlashMLA）都沿用切分 KV 再合并的做法；MLA 解码的算术强度接近拐点（第 30 章），优化重点又变回计算。'));
  }
  draw();
  return { step: i => { k = i; draw(); } };
};

/* 图 24.2　MoE 的算子：路由之后，token 怎样分到专家、怎样算、怎样回来 */
FIG.moeKernel = (st, fig) => {
  let k = 0, cfi = 0;
  const E = 4, EC = ['#4f7fd9', '#c26a12', '#2b8a3e', '#7a3fd6'], R = [[0, 2], [0, 1], [2, 3], [0, 2], [3, 0], [0, 2], [1, 2], [0, 3]];
  const CF = [1.0, 1.25, 2.0];
  const cfSeg = seg(CF.map(v => '容量因子 ' + v), i => { cfi = i; draw(); }, 0);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(h('div', { class: 'fhead mk-h' }, cfSeg), h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const pairs = R.flatMap((es, t) => es.map((e, j) => ({ t, e, j }))), sorted = pairs.slice().sort((a, b) => a.e - b.e || a.t - b.t);
  const cnt = [0, 1, 2, 3].map(e => pairs.filter(p => p.e === e).length);
  const tok = (t, e, cls = '') => h('span', { class: 'mk-t ' + cls, style: e == null ? {} : { background: EC[e] + '30', borderColor: EC[e] } }, 't' + t);
  function draw() {
    box.innerHTML = ''; side.innerHTML = '';
    box.parentNode.previousSibling.style.display = k === 1 ? '' : 'none';
    if (k === 0) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '8 个 token，4 个专家，每个 token 选 2 个'),
        h('div', { class: 'mk-row' }, ...R.map((es, t) => h('div', { class: 'mk-col' }, tok(t), ...es.map(e => h('span', { class: 'mk-e', style: { background: EC[e] } }, 'E' + e))))),
        h('span', { class: 'lbl', style: { marginTop: '6px' } }, '重排：每个（token, 专家）配对复制一份，按专家排好'),
        h('div', { class: 'mk-row' }, ...sorted.map(p => tok(p.t, p.e))),
        h('div', { class: 'calc', style: { gap: '14px', fontSize: '12.5px' } }, ...cnt.map((c, e) => h('span', null, h('span', { class: 'sw', style: { background: EC[e] } }), `E${e}：${c} 个`)))));
      side.append(h('p', null, h('b', null, '路由完成后，每个专家要处理的 token 散落在整批各处。'), '要用矩阵乘高效地算，先把它们按专家聚到一起：每个 token 按选中的专家复制 k 份，按专家编号排序（permute），同时记下每份原来的位置。'),
        h('p', null, '排完以后每个专家对应一段连续的行，长度各不相同：这里 E0 分到 6 个，E1 只有 2 个。负载均衡（上一张图）做得再好，一个批次里也总有多有少。'));
    }
    if (k === 1) {
      const cap = Math.ceil(CF[cfi] * pairs.length / E), blk = 4;
      const lane = (lab, e, slots) => h('div', { class: 'mk-lane' }, h('span', { class: 'lbl' }, lab), ...slots);
      const capRows = [0, 1, 2, 3].map(e => { const mine = sorted.filter(p => p.e === e); return lane('E' + e, e, [...Array.from({ length: cap }, (_, i) => i < mine.length ? tok(mine[i].t, e) : h('span', { class: 'mk-t pad' }, '0')), ...mine.slice(cap).map(p => tok(p.t, e, 'drop'))]); });
      const dropped = cnt.reduce((a, c) => a + Math.max(0, c - cap), 0), padded = cnt.reduce((a, c) => a + Math.max(0, cap - c), 0);
      const grp = [0, 1, 2, 3].map(e => { const mine = sorted.filter(p => p.e === e), L = Math.ceil(mine.length / blk) * blk; return lane('E' + e, e, Array.from({ length: L }, (_, i) => i < mine.length ? tok(mine[i].t, e) : h('span', { class: 'mk-t pad' }, '0'))); });
      box.append(h('div', { class: 'calc', style: { gap: '30px', alignItems: 'flex-start', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, `按容量：每个专家固定 ${cap} 格`), ...capRows, h('span', { class: 'note', style: { fontSize: '12px' } }, `丢掉 ${dropped} 个（划线），补零 ${padded} 格`)),
        h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, `分组矩阵乘：每段对齐到 ${blk} 行`), ...grp, h('span', { class: 'note', style: { fontSize: '12px' } }, '不丢 token，只在每段末尾补到块大小'))));
      side.append(h('p', null, h('b', null, '最早的实现给每个专家一个固定容量'), '（容量因子 × 平均负载），超出的 token 直接丢掉，不足的补零，这样每个专家都是一样大的矩阵乘，可以批量算。容量因子小就丢 token，大就浪费算力和显存；切换上面的按钮看两者此消彼长。'),
        h('p', null, 'MegaBlocks 把 MoE 改写成块稀疏矩阵乘，各专家的行数可以不同，从不丢 token，论文报告比 Tutel 快最多 40%。现在的分组矩阵乘（grouped GEMM）一次启动算完所有专家：DeepGEMM 的「连续布局」把各专家的 token 拼在一起，只在 M 方向分组，每段对齐到矩阵乘的块大小。逐个专家循环也能算，但要启动很多个小矩阵乘，专家越多、每个分到的 token 越少，越吃亏。'));
    }
    if (k === 2) {
      const gpu = (g) => h('div', { class: 'mk-gpu' }, h('b', null, 'GPU ' + g), h('div', { class: 'mk-row' }, ...R.slice(g * 4, g * 4 + 4).map((_, i) => tok(g * 4 + i))),
        h('div', { class: 'calc', style: { gap: '6px' } }, ...[2 * g, 2 * g + 1].map(e => h('span', { class: 'mk-e', style: { background: EC[e] } }, `专家 E${e}`))));
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '专家并行：2 张卡各放 2 个专家'),
        h('div', { class: 'calc', style: { gap: '40px', flexWrap: 'nowrap', alignItems: 'flex-start' } }, gpu(0), gpu(1)),
        h('div', { class: 'mk-steps' }, ...[['dispatch', 'all-to-all：每个 token 发到它的专家所在的卡'], ['专家计算', '各卡用分组矩阵乘算自己的专家'], ['combine', 'all-to-all：结果发回 token 原来的卡']].map(([t, s2], i) => h('div', null, h('b', null, `${i + 1}. ${t}`), h('span', null, s2))))));
      const cross = pairs.filter(p => Math.floor(p.e / 2) !== Math.floor(p.t / 4)).length;
      side.append(h('p', null, h('b', null, '专家多到一张卡放不下时，按专家切到多张卡上（专家并行，第 34 章）。'), `每层 MoE 要做两次 all-to-all：先把 token 发到专家所在的卡，算完再发回来。这里 16 份里有 ${cross} 份要跨卡。`),
        h('p', null, '这两次通信在关键路径上，DeepEP 专门为它写了 kernel：节点内走 NVLink、跨节点走 RDMA，有高吞吐（训练、预填充）和低延迟（解码）两类，并支持用 FP8 发送以减半流量。通信和计算还可以重叠：一个微批在发 token 时，另一个微批在算专家。'));
    }
    if (k === 3) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, ipEq('y<sub>t</sub> = Σ<sub>e ∈ topk(t)</sub> g<sub>t,e</sub> · Expert<sub>e</sub>(x<sub>t</sub>)', '13.5px'),
        h('span', { class: 'lbl' }, '还原：按记下的位置把每份结果放回原处，乘门控权重相加'),
        h('div', { class: 'mk-row', style: { gap: '10px 14px', maxWidth: '500px' } }, ...R.map((es, t) => h('div', { class: 'mk-col' }, tok(t), h('span', { class: 'mk-sum' }, ...es.flatMap((e, j) => [j ? ' + ' : null, h('span', { class: 'mk-e', style: { background: EC[e] } }, 'g·E' + e)])))))));
      side.append(h('p', null, h('b', null, '最后一步是排序的逆操作（unpermute）。'), '每份专家输出按记下的位置散回原 token，乘上门控权重相加。这一步常和乘门控权重、加残差融合成一个 kernel。'),
        h('p', null, '解码时还有一个麻烦：开了 CUDA Graph（第 30 章）以后，形状必须固定，CPU 也不知道每个专家这一步分到几个 token。DeepGEMM 的「掩码布局」给每个专家预留固定的最大行数，再用一个掩码告诉 kernel 实际有几行，只算有效的部分。'));
    }
  }
  draw();
  return { step: i => { k = i; draw(); } };
};

/* 图 29.3　W4A16：权重 4 位、计算 16 位，解码为什么快将近 4 倍 */
FIG.w4a16 = (st, fig) => {
  let k = 0, ni = 0;
  const NS_ = [1, 4, 16, 64, 128, 256, 512];
  const nSeg = seg(NS_.map(String), i => { ni = i; draw(); }, 0);
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '批大小（一次前向的 token 数）'), nSeg);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(head, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const BITS = 4 + 16 / 128;                                      // 每 128 个权重一个 FP16 缩放
  const tB = n => roofT(2 * n * OM_W, 2 * OM_W + 2 * n * OM_IO), tQ = n => roofT(2 * n * OM_W, OM_W * BITS / 8 + 2 * n * OM_IO);
  function curve(n0) {
    const NS = 'http://www.w3.org/2000/svg', W = 440, H = 220, L = 40, R = 14, T = 12, B = 34;
    const X = n => L + Math.log2(n) / 10 * (W - L - R), Y = v => T + (1 - (v - 0.5) / 3.7) * (H - T - B);
    const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const q in a) e.setAttribute(q, a[q]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    for (const v of [1, 2, 3, 4]) { add('line', { x1: L, y1: Y(v), x2: W - R, y2: Y(v), stroke: '#00000012' }); add('text', { x: L - 5, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: '#7b8590' }, v + '×'); }
    for (let e = 0; e <= 10; e += 2) add('text', { x: X(2 ** e), y: H - B + 14, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#7b8590' }, 2 ** e);
    add('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 11, fill: '#5d6670' }, '批大小');
    let d = '';
    for (let e = 0; e <= 100; e++) { const n = 2 ** (e / 10); d += (e ? 'L' : 'M') + X(n) + ',' + Y(tB(n) / tQ(n)) + ' '; }
    add('path', { d, fill: 'none', stroke: '#2b8a3e', 'stroke-width': 2.2 });
    const sp = tB(n0) / tQ(n0);
    add('circle', { cx: X(n0), cy: Y(sp), r: 5, fill: '#2b8a3e', stroke: '#fff', 'stroke-width': 1.5 });
    add('text', { x: X(n0) + (n0 > 100 ? -8 : 8), y: Y(sp) - 8, 'text-anchor': n0 > 100 ? 'end' : 'start', 'font-size': 11, 'font-weight': 600, fill: '#2b8a3e' }, fmt(sp, 2) + '×');
    return svg;
  }
  function draw() {
    const n = NS_[ni];
    head.style.display = k === 1 ? '' : 'none';
    box.innerHTML = ''; side.innerHTML = '';
    if (k === 0) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '一个权重占多少位'),
        barRows([{ t: 'BF16', v: 16, c: '#9aa7b5' }, { t: 'INT8 + 每组缩放', v: 8 + 16 / 128, c: '#4f7fd9' }, { t: 'INT4 + 每组缩放', v: BITS, c: '#2b8a3e' }], { f: v => fmt(v, 3) + ' 位', lw: 130, bw: 280 }),
        ipEq(`解码（批大小 1）一层线性层：BF16 ${us(tB(1))}　→　INT4 ${us(tQ(1))}，快 ${fmt(tB(1) / tQ(1), 2)} 倍`, '12.5px')));
      side.append(h('p', null, h('b', null, 'W4A16 的意思是：权重存 4 位，激活和计算仍用 16 位。'), '解码受带宽限制（第 30 章），耗时约等于读权重的时间，权重小 4 倍就快将近 4 倍。每 128 个权重配一个 FP16 缩放，平均每个权重 4.125 位，理想加速比是 16 ÷ 4.125 ≈ 3.88。'),
        h('p', null, '难点在于真的跑出这个数：反量化要额外计算，权重的读法也和普通矩阵乘不同，写不好的 kernel 在批大小稍大时就比 FP16 还慢。'));
    }
    if (k === 1) {
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '本书模型一层线性层，INT4 相对 BF16 的理想加速比（H100）'), curve(n),
        h('span', { class: 'num', style: { fontSize: '12.5px' } }, `批 ${n}：BF16 ${us(tB(n))}，INT4 ${us(tQ(n))}`)));
      side.append(h('p', null, h('b', null, '批大小变大，权重被更多 token 复用，矩阵乘逐渐受算力限制。'), 'INT4 只省读权重的时间，不省计算（反量化后仍用 FP16 Tensor Core 算），所以批大到一定程度加速比就降到 1。按 H100 的理想估算，本书模型批 32 时还有约 3.6 倍；INT4 读的字节少，批 100 左右就碰到算力屋顶，批 128 降到约 2.5 倍；BF16 要到批 380 左右才碰到屋顶，此后两者一样快。'),
        h('p', null, 'Marlin 论文在 A10 上实测：批大小 16–32 以内接近 4 倍（约 3.9 倍），批 128 时降到约 1.5 倍；放进 vLLM 后，端到端推理最高快 2.8 倍。'));
    }
    if (k === 2) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, 'Marlin 一块权重从显存到 Tensor Core 的路径'),
        h('div', { class: 'ce-flow' }, ...[['显存', 'INT4，离线重排好', 'xa'], ['cp.async', '异步搬运，4 级流水', 'ff'], ['共享内存', '', 'xa'], ['寄存器', 'lop3 位运算反量化，乘组缩放', 'sa'], ['Tensor Core', 'FP16 mma，FP32 累加', 'ff2']]
          .flatMap(([t, s2, c], i) => [i ? car() : null, h('div', { class: 'qf-blk ' + c }, h('b', null, t), s2 ? h('small', null, s2) : null)])),
        h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '620px' } }, '激活很小，几乎总在 L2 里，读进寄存器后被反复使用；权重读一次就不再用，加载时带「优先淘汰」的缓存提示，不挤占 L2。')));
      side.append(h('p', null, h('b', null, 'Marlin 的核心是让反量化藏在读权重的时间里。'), '权重用 Ampere 的 cp.async 指令异步搬进共享内存，流水 4 级，算这一块时下一块已经在路上；反量化在寄存器里做，不逐个做类型转换，而是用 lop3 这类位运算指令配合浮点数的位技巧，几条指令就能批量转换。'),
        h('p', null, '权重和缩放事先离线重排成与 Tensor Core 的数据片段对应的布局，每个线程一次宽读取就拿到接下来要用的权重，读取连续、不浪费带宽。Marlin 主要针对 Ampere 和 Ada 架构；同样的思路扩展到 2:4 稀疏（Sparse-Marlin），再快最多 65%。'));
    }
    if (k === 3) {
      box.append(h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, '格式'), h('th', null, '省什么'), h('th', null, '在屋顶线上'), h('th', null, '适合')),
        h('tr', null, h('td', null, 'W4A16 / W8A16'), h('td', null, '读权重的字节'), h('td', null, '点往右走'), h('td', null, '小批量解码、显存紧张')),
        h('tr', null, h('td', null, 'W8A8（INT8）'), h('td', null, '权重字节 + 计算'), h('td', null, '右移 + 屋顶抬高'), h('td', null, '大批量、预填充')),
        h('tr', null, h('td', null, 'FP8 W8A8'), h('td', null, '同上，范围更大'), h('td', null, 'H100 FP8 稠密峰值是 BF16 的 2 倍'), h('td', null, 'Hopper 上的训练和推理')),
        h('tr', null, h('td', null, 'KV 缓存 FP8 / INT8'), h('td', null, '缓存的显存和读取'), h('td', null, '注意力点右移'), h('td', null, '长上下文、大并发'))));
      side.append(h('p', null, h('b', null, '选哪种量化，先看瓶颈在哪。'), '解码受带宽限制，只要权重变小就快，激活保持 16 位，精度损失最小；预填充和大批量受算力限制，权重变小没用，要让激活也降到 8 位，用 INT8 或 FP8 的 Tensor Core 才能提速，代价是要处理激活的离群值（SmoothQuant 一类方法）。'),
        h('p', null, '实际部署常常混用：权重 INT4 或 FP8，KV 缓存 FP8，注意力和归一化保持 16 位。'));
    }
  }
  draw();
  return { step: i => { k = i; draw(); } };
};
