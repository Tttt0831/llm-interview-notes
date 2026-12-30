/* ===== 第 30 章：单张卡上的算子 =====
   硬件取 H100 SXM 的官方规格：BF16 Tensor Core 稠密 989 TFLOPS（规格表上的 1979 含 2:4 稀疏）、HBM3 3.35 TB/s、132 个 SM；
   模型取本书的语言部分：宽 2048、28 层、FFN 6144、16 个查询头、8 组 K/V、头宽 128、词表 151,936、约 1.72B 参数。
   图里的时间都是按「读写字节 ÷ 带宽」和「运算次数 ÷ 峰值」取较大者的理想估算，真实算子会落在屋顶下方。 */
const HW = { tf: 989e12, bw: 3.35e12, sm: 132 };
const OM = { d: 2048, L: 28, ff: 6144, nq: 16, nkv: 8, hd: 128, V: 151936, P: 1.72e9 };
const OM_W = 2 * OM.d * OM.d + 2 * OM.d * OM.nkv * OM.hd + 3 * OM.d * OM.ff;   // 一层全部线性层的参数 ≈ 50.3M
const OM_IO = 2 * (OM.d + OM.d) + 2 * (OM.d + OM.nkv * OM.hd) + 2 * (OM.d + OM.ff) + (OM.ff + OM.d);   // 7 个矩阵输入输出宽度之和，算激活读写
const RIDGE = HW.tf / HW.bw;
const linI = n => n * OM_W / (OM_W + n * OM_IO);                               // n 个 token 过一层线性层的算术强度（BF16）
const roofT = (flop, byte) => Math.max(flop / HW.tf, byte / HW.bw);          // 理想耗时：算力和带宽谁慢听谁的
const us = s => s < 1e-3 ? fmt(s * 1e6, s < 1e-5 ? 1 : 0) + ' µs' : fmt(s * 1e3, 2) + ' ms';
const opBtn = (t, f) => h('button', { class: 'seg', style: { padding: '3px 12px', cursor: 'pointer' }, onclick: f }, t);
const fI = v => v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? fmt(v, 0) : v >= 1 ? fmt(v, 1) : fmt(v, 2);

/* 屋顶线：横轴算术强度、纵轴可达算力，都取对数。pts: [{I, t, c, dx, dy, a}]；arrows: [{a, b, t, dy}] */
function roofPlot(pts, arrows = [], o = {}) {
  const NS = 'http://www.w3.org/2000/svg', W = o.w || 540, H = o.h || 330, L = 50, R = 18, T = 14, B = 38, x0 = -1, x1 = 4, y0 = -1, y1 = 3.4;
  const X = I => L + (Math.log10(I) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (Math.log10(v) - y0) / (y1 - y0)) * (H - T - B);
  const att = I => Math.min(HW.tf, HW.bw * I) / 1e12;
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
  add('defs', {}).innerHTML = '<marker id="rfah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#d6336c"/></marker>';
  add('rect', { x: L, y: T, width: X(RIDGE) - L, height: H - T - B, fill: '#eef3fa' });
  add('rect', { x: X(RIDGE), y: T, width: W - R - X(RIDGE), height: H - T - B, fill: '#fbf1e6' });
  for (let e = x0; e <= x1; e++) {
    add('line', { x1: X(10 ** e), y1: T, x2: X(10 ** e), y2: H - B, stroke: '#00000012' });
    add('text', { x: X(10 ** e), y: H - B + 14, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#7b8590' }, e < 0 ? '0.1' : (10 ** e).toLocaleString());
  }
  for (let e = y0; e <= 3; e++) {
    add('line', { x1: L, y1: Y(10 ** e), x2: W - R, y2: Y(10 ** e), stroke: '#00000012' });
    add('text', { x: L - 5, y: Y(10 ** e) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: '#7b8590' }, e < 0 ? '0.1' : (10 ** e).toLocaleString());
  }
  add('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#5d6670' }, '算术强度（每读写 1 字节做几次运算，FLOP / 字节）');
  add('text', { x: L + 6, y: T + 13, 'font-size': 11, fill: '#5d6670' }, '可达算力 TFLOPS');
  add('text', { x: L + 6, y: H - B - 8, 'font-size': 11, 'font-weight': 600, fill: '#4f7fd9' }, '受带宽限制');
  add('text', { x: W - R - 6, y: H - B - 8, 'text-anchor': 'end', 'font-size': 11, 'font-weight': 600, fill: '#c26a12' }, '受算力限制');
  add('line', { x1: X(RIDGE), y1: Y(att(RIDGE)), x2: X(RIDGE), y2: H - B, stroke: '#9aa3ab', 'stroke-dasharray': '3 3' });
  add('path', { d: `M${X(0.1)},${Y(att(0.1))} L${X(RIDGE)},${Y(att(RIDGE))} L${X(1e4)},${Y(att(1e4))}`, fill: 'none', stroke: '#1f2a36', 'stroke-width': 2.2 });
  add('text', { x: X(RIDGE) + 6, y: Y(att(RIDGE)) - 6, 'font-size': 11, 'font-weight': 600, fill: '#1f2a36' }, `峰值 ${HW.tf / 1e12} TFLOPS`);
  add('text', { x: X(RIDGE) - 4, y: Y(att(RIDGE)) + 16, 'text-anchor': 'end', 'font-size': 10.5, fill: '#5d6670' }, `拐点 ≈ ${Math.round(RIDGE)}`);
  add('text', { x: L + 6, y: T + 28, 'font-size': 11, fill: '#1f2a36' }, `斜线 = 带宽 ${HW.bw / 1e12} TB/s × 强度`);
  for (const r of arrows) {
    add('path', { d: `M${X(r.a)},${Y(att(r.a)) + (r.dy || 0)} L${X(r.b)},${Y(att(r.b)) + (r.dy || 0)}`, stroke: '#d6336c', 'stroke-width': 1.6, fill: 'none', 'marker-end': 'url(#rfah)', 'stroke-dasharray': r.dash ? '4 3' : '' });
    if (r.t) add('text', { x: X(r.b) + 8, y: Y(att(r.b)) + (r.dy || 0) + 4, 'font-size': 10.5, 'font-weight': 600, fill: '#d6336c' }, r.t);
  }
  for (const p of pts) {
    const cx = X(p.I), cy = Y(att(p.I));
    add('circle', { cx, cy, r: p.r || 5, fill: p.c || '#4f7fd9', stroke: '#fff', 'stroke-width': 1.5, opacity: p.op ?? 1 });
    if (p.t) add('text', { x: cx + (p.dx ?? 8), y: cy + (p.dy ?? -8), 'text-anchor': p.a || 'start', 'font-size': 11, 'font-weight': 600, fill: p.c || '#4f7fd9', opacity: p.op ?? 1 }, p.t);
  }
  return svg;
}

/* 图 30.1　Roofline：同一张卡上，不同算子为什么快慢差几百倍 */
FIG.roofline = (st, fig) => {
  let k = 0, ni = 0;
  const NS_ = [1, 4, 16, 64, 256, 1024, 4096];
  const nSeg = seg(NS_.map(String), i => { ni = i; draw(); }, 0);
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '一次前向的 token 数 n'), nSeg,
    h('span', { class: 'note' }, '解码时 n = 批大小；预填充时 n = 提示词总长'));
  const plot = h('div'), side = h('div', { class: 'qf-side' });
  st.append(head, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, plot, side));
  const nStar = RIDGE * OM_W / (OM_W - RIDGE * OM_IO);
  const EW = [{ I: 1 / 6, t: '残差加法 0.17', c: '#7a3fd6', dx: 8, dy: -8 }, { I: 4 / 6, t: 'softmax（未融合）', c: '#7a3fd6', dx: -8, dy: -10, a: 'end' },
    { I: 5 / 6, t: 'SwiGLU 激活', c: '#7a3fd6', dx: 8, dy: 14 }, { I: 1, t: 'RMSNorm 1.0', c: '#7a3fd6', dx: 8, dy: -8 }];
  const MLA_I = 2 * 128 * (576 + 512) / (576 * 2);
  const ATT = [{ I: 1, t: 'MHA 解码 1', c: '#2b8a3e', dx: -8, dy: 16, a: 'end' }, { I: OM.nq / OM.nkv, t: `本书 GQA 解码 ${OM.nq / OM.nkv}`, c: '#2b8a3e', dx: 8, dy: 16 },
    { I: MLA_I, t: `MLA 解码 ≈ ${Math.round(MLA_I)}`, c: '#2b8a3e', dx: -8, dy: -8, a: 'end' }, { I: 4096 / 3, t: '预填充注意力（长 4096）', c: '#2b8a3e', dx: -10, dy: 24, a: 'middle' }];
  function draw() {
    const n = NS_[ni], I = linI(n), flop = 2 * n * OM_W, byte = 2 * (OM_W + n * OM_IO), t = roofT(flop, byte), u = flop / t / HW.tf;
    nSeg.style.visibility = k === 1 || k === 4 ? 'visible' : 'hidden';
    const lin = { I, t: `线性层 n=${n}：${fI(I)}`, c: '#4f7fd9', dx: I > 200 ? -8 : 8, dy: I > 200 ? 18 : -8, a: I > 200 ? 'end' : 'start' };
    let pts = [], arrows = [];
    if (k === 1) pts = [lin];
    if (k === 2) pts = EW;
    if (k === 3) pts = ATT;
    if (k === 4) {
      pts = [{ I: 1, t: '解码 n=1', c: '#4f7fd9', dx: 8, dy: -8 }];
      arrows = [{ a: 1.15, b: linI(64), t: '' }, { a: 0.5, b: 5 / 6, t: '融合', dy: 24 }, { a: 1, b: linI(5), t: '投机解码', dy: 50, dash: 1 },
        { a: 1, b: 16 / 4.125, t: '权重 INT4', dy: 76 }, { a: 2, b: 4, t: 'KV FP8', dy: 102 }];
      pts.push({ I: linI(64), t: '批处理 n=64', c: '#d6336c', r: 3.5, dx: 8, dy: 4 });
    }
    plot.innerHTML = '';
    plot.append(roofPlot(pts, arrows));
    side.innerHTML = '';
    if (k === 0) side.append(ipEq('可达算力 = min(峰值算力, 带宽 × 算术强度)', '13px'),
      h('p', null, h('b', null, '算术强度 = 运算次数 ÷ 从显存读写的字节数。'), `H100 SXM 的 BF16 Tensor Core 峰值 ${HW.tf / 1e12} TFLOPS，显存带宽 ${HW.bw / 1e12} TB/s，两者相除得到拐点 ≈ ${Math.round(RIDGE)}：每从显存读写 1 个字节，至少要做约 300 次运算，算力才不会闲着。`),
      h('p', null, '拐点左边，算子在等数据，受带宽限制（memory-bound），提速只能靠少读写；右边算子在等计算，受算力限制（compute-bound），提速要靠更快的计算单元或更低的精度。下面把本书模型的几类算子放上去。'));
    if (k === 1) side.append(ipEq(`强度 = 2·n·W ÷ 2·(W + n·${OM_IO.toLocaleString()}) = ${fI(I)}`, '12.5px'),
      h('p', null, h('b', null, `一层的线性层 W ≈ ${fmt(OM_W / 1e6, 1)}M 参数，n = ${n}：`), `理想耗时 ${us(t)}，算力利用率 ${pct(u, u < 0.1 ? 2 : 0)}。`),
      h('p', null, `解码时批大小为 1，每读 2 字节的权重只做 2 次运算，强度约为 1，算力只用到千分之三左右。批越大，同一份权重被越多 token 复用，点就往右走；本书模型约在 n ≈ ${Math.round(nStar)} 时越过拐点。预填充一次处理整段提示词，天然在右边。`));
    if (k === 2) side.append(
      h('p', null, h('b', null, '逐元素算子永远在左下角。'), '残差加法每个元素读 2 个数、写 1 个数（BF16 共 6 字节），只做 1 次加法，强度 0.17；激活函数、RMSNorm、softmax 也只有零点几到 1。强度和批大小无关，批再大也不会往右走。'),
      h('p', null, '它们的运算量在整个模型里微不足道，耗时却不小：每个这样的算子都要把整块激活从显存读一遍、写一遍。唯一的办法是少读写，把相邻的几个算子融合成一个（本章第 3、4 节）。'));
    if (k === 3) side.append(ipEq(`解码注意力强度 = 4·n_q·d·T ÷ 4·n_kv·d·T = n_q ÷ n_kv`, '12.5px'),
      h('p', null, h('b', null, '解码注意力每步都要把整段 KV 缓存读一遍，'), '每个 K、V 元素只和本组的几个查询头相乘，强度就等于每组的查询头数：MHA 是 1，本书的 GQA 是 2。批处理帮不上忙，每个请求读的都是自己的缓存。'),
      h('p', null, `DeepSeek 的 MLA 让 128 个头共用一份 576 维的潜向量缓存（第 22 章），强度约 ${Math.round(MLA_I)}，已经靠近拐点。预填充注意力（FlashAttention，因果掩码）强度约为序列长度的三分之一，长 4096 时在拐点右边很远。`));
    if (k === 4) side.append(
      h('p', null, h('b', null, '各种提速手段在图上只有两种动作：'), '让每个字节多做运算（点往右走），或者干脆少读写字节（同样往右走，因为分母变小）。'),
      h('p', null, '批处理、连续批处理和投机解码让同一份权重服务更多 token；权重 INT4（含每 128 个数一个 FP16 缩放）每个参数只读 4.125 位，同样的运算强度约提高 3.9 倍；KV 缓存 FP8 让注意力强度翻倍；融合把中间结果留在片上。FlashAttention 把注意力的 N × N 分数矩阵留在片上，是同一个思路。'),
      h('p', null, '量化到 FP8 计算则是把屋顶抬高：H100 的 FP8 稠密峰值是 BF16 的两倍。'));
  }
  draw();
  return { step: i => { k = i; draw(); } };
};

/* 图 30.2　矩阵乘的分块：一块数据搬进片上以后反复用 */
FIG.gemmTile = (st, fig) => {
  const N = 8;
  let k = 0, b = 1, p = 0, sz = 4096;
  const bSeg = seg(['1（朴素）', '2', '4'], i => { b = [1, 2, 4][i]; p = 0; draw(); }, 0);
  const next = opBtn('k 方向下一块 →', () => { p = (p + 1) % (N / b); draw(); });
  const szSeg = seg(['1024', '4096', '16384'], i => { sz = [1024, 4096, 16384][i]; draw(); }, 1);
  const ctl = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '块大小 b'), bSeg, next);
  const ctl2 = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '方阵边长 M = N = K'), szSeg);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(ctl, ctl2, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const grid = (nm, cls) => {               // cls(r, c) → '' | 'on' | 'cur'
    const g = h('div', { class: 'gt-grid' });
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) g.append(h('i', { class: cls(r, c) }));
    return h('div', { class: 'gt-m' }, h('span', { class: 'qf-cap' }, nm), g);
  };
  function draw() {
    ctl.style.display = k <= 1 ? '' : 'none'; ctl2.style.display = k === 3 ? '' : 'none';
    const lo = p * b, hi = lo + b;
    const A = grid('A [M, K]', (r, c) => r < b ? (c >= lo && c < hi ? 'cur' : 'on') : '');
    const B = grid('B [K, N]', (r, c) => c < b ? (r >= lo && r < hi ? 'cur' : 'on') : '');
    const C = grid('C = A·B', (r, c) => r < b && c < b ? 'out' : '');
    box.innerHTML = '';
    if (k <= 2) box.append(h('div', { class: 'gt-lay' }, h('span'), B, A, C));
    if (k === 2) box.append(h('div', { class: 'gt-mem' }, ...[['显存 HBM', '80 GB · 3.35 TB/s', '#dfe6ef'], ['L2 缓存', '50 MB，所有 SM 共用', '#e6ecf3'], ['共享内存 / L1', '每个 SM 256 KB', '#efe9f6'], ['寄存器', '每个线程自己的', '#f6ede4'], ['Tensor Core', '一条指令算一小块矩阵乘', '#fde6cf']]
      .map(([t, s, c], i) => h('div', { style: { background: c, width: 330 - i * 20 + 'px' } }, h('b', null, t), h('small', null, s)))));
    side.innerHTML = '';
    const loads = 2 * N ** 3 / b;
    if (k === 0) side.append(ipEq(`C[i, j] = Σ<sub>k</sub> A[i, k] · B[k, j]`, '13px'),
      h('p', null, h('b', null, '朴素写法：一个线程算一个输出元素。'), `它要读 A 的一整行和 B 的一整列，做 ${N} 次乘加。整个 ${N}×${N} 的 C 一共从显存读 2·N³ = ${loads} 个数，每读一个数只做 1 次乘加，强度和逐元素算子差不多。`),
      h('p', null, '问题在于浪费：A 的同一行被算 C 这一行的 N 个线程各读一遍，B 的同一列也被读 N 遍。'));
    if (k === 1) side.append(ipEq(`从显存读的总数 = 2·N³ ÷ b = ${loads}`, '13px'),
      h('p', null, h('b', null, `一个线程块负责 C 的一个 ${b}×${b} 块。`), `它沿 k 方向一次把 A、B 各一块（${b}×${b}）搬进片上的共享内存，块内每个数被用 ${b} 次，再换下一块；点「下一块」看 k 方向怎么走。`),
      h('p', null, '块越大，复用越多、显存读得越少，但块要放得进共享内存和寄存器。实际的块常取 128×128 或 128×256，k 方向每次 32 或 64。'));
    if (k === 2) side.append(
      h('p', null, h('b', null, '分块要分好几层。'), '线程块之间靠 L2 缓存共享读过的块（相邻线程块按一定顺序排布，读到同一块的概率更高）；块内搬进共享内存；每个 warp 再从共享内存取一小块进寄存器。'),
      h('p', null, `最里层交给 Tensor Core：一条 mma 指令算一个 16×8×16 的小矩阵乘。H100 的 BF16 Tensor Core 稠密峰值 ${HW.tf / 1e12} TFLOPS，普通 FP32 单元只有 67 TFLOPS，差十几倍；不走 Tensor Core 的矩阵乘先天就慢。`),
      h('p', null, 'Hopper 还加了 TMA：由专门的硬件把一整块数据从显存搬到共享内存，线程不用逐个地址去搬，可以专心计算（FlashAttention-3 就靠它，第 23 章）。'));
    if (k === 3) {
      const M = sz, flop = 2 * M ** 3, ideal = 2 * 3 * M * M, tile = (bm, bn) => 2 * M ** 3 * (1 / bm + 1 / bn) + 2 * M * M;
      const rows = [['每个数只读一次（理想）', ideal], ['128×256 的块，不算 L2 复用', tile(128, 256)], ['128×128 的块，不算 L2 复用', tile(128, 128)], ['朴素：每次乘加读 2 个数', 2 * 2 * M ** 3]];
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, `${M}×${M} 的 BF16 矩阵乘：${fmt(flop / 1e12, flop < 1e12 ? 2 : 1)} TFLOP`),
        h('table', { class: 't compact', style: { margin: 0 } }, h('tr', null, h('th', null, '读显存的方式'), h('th', null, '读写字节'), h('th', null, '算术强度'), h('th', null, '理想耗时')),
          ...rows.map(([t, by]) => h('tr', null, h('td', null, t), h('td', { class: 'num' }, fmt(by / 1e9, by < 1e9 ? 3 : 1) + ' GB'), h('td', { class: 'num' }, fI(flop / by)), h('td', { class: 'num' }, us(roofT(flop, by))))))));
      side.append(h('p', null, h('b', null, '大矩阵乘本来就在拐点右边，'), '前提是读过的数被充分复用。只看一个线程块，128×128 的块强度约 64，仍在拐点左边；整张卡上，相邻线程块读的是同一批 A 行和 B 列，大部分在 L2 里就命中了，真正从显存读的接近「每个数一次」。'),
        h('p', null, '所以 cuBLAS、CUTLASS 的大矩阵乘能跑到峰值的八九成；形状太小、太扁（比如解码时 M = 1）时，复用不起来，只能受带宽限制。'));
    }
  }
  draw();
  return { step: i => { k = i; if (k === 0) { b = 1; bSeg.querySelectorAll('button').forEach((x, j) => x.classList.toggle('on', j === 0)); } if (k === 1 && b === 1) { b = 4; bSeg.querySelectorAll('button').forEach((x, j) => x.classList.toggle('on', j === 2)); } p = 0; draw(); } };
};

/* 图 30.3　归约类算子：softmax 从三遍到两遍，warp 内的树形归约，以及把逐元素算子融合起来 */
FIG.reduceOps = (st, fig) => {
  const X = [1.2, -0.3, 2.8, 0.5, 3.1, -1.0, 0.0, 2.2, 1.7, -0.6, 2.9, 0.4];
  let k = 0, ni = 1;
  const NS_ = [1024, 4096, 16384];
  const nSeg = seg(NS_.map(v => v.toLocaleString()), i => { ni = i; draw(); }, 1);
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '一批 token 数 n'), nSeg);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(head, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const m = Math.max(...X), l = X.reduce((a, x) => a + Math.exp(x - m), 0);
  const cells = (vals, f = v => fmt(v, 1), hl = () => '') => h('div', { class: 'ro-row' }, ...vals.map((v, i) => h('span', { class: 'ro-c ' + hl(i) }, f(v, i))));
  const pass = (t, acc, res) => h('div', { class: 'ro-pass' }, h('b', null, t), h('span', { class: 'ro-acc' }, acc), h('span', { class: 'num' }, res));
  function warpSvg() {
    const NS = 'http://www.w3.org/2000/svg', V = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], dx = 33, W = 16 * dx + 70, H = 5 * 46 + 8;
    const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const add = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const q in a) e.setAttribute(q, a[q]); if (txt != null) e.textContent = txt; svg.append(e); return e; };
    let v = V.slice();
    for (let lev = 0; lev < 5; lev++) {
      const y = 8 + lev * 46, off = 16 >> lev, act = 16 >> lev;
      add('text', { x: 0, y: y + 15, 'font-size': 10.5, fill: '#7b8590' }, lev ? `offset ${off}` : '初始');
      v.forEach((x, i) => {
        add('rect', { x: 64 + i * dx, y, width: dx - 5, height: 22, rx: 3, fill: lev && i < act ? '#fde6cf' : '#f1efea', stroke: lev && i < act ? '#e3a568' : '#d9d4c8' });
        add('text', { x: 64 + i * dx + (dx - 5) / 2, y: y + 15, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 600, fill: lev && i < act ? '#8a4b12' : '#5d6670' }, x);
      });
      if (lev < 4) {
        const o = 8 >> lev;
        for (let i = 0; i < o; i++) add('line', { x1: 64 + (i + o) * dx + (dx - 5) / 2, y1: y + 22, x2: 64 + i * dx + (dx - 5) / 2 + 4, y2: y + 46, stroke: '#c26a12', 'stroke-width': 1.2, opacity: .7 });
        v = v.map((x, i) => i < o ? x + v[i + o] : x);
      }
    }
    return svg;
  }
  function draw() {
    const n = NS_[ni];
    head.style.display = k === 3 ? '' : 'none';
    box.innerHTML = ''; side.innerHTML = '';
    if (k === 0) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, '一行注意力分数 x（12 个数示意）'), cells(X),
        pass('第 1 遍', '读 x，求最大值', `m = ${fmt(m, 1)}`), pass('第 2 遍', '读 x，累加 e^(x − m)', `l = ${fmt(l, 3)}`), pass('第 3 遍', '读 x，写 y = e^(x − m) / l', ''),
        cells(X.map(x => Math.exp(x - m) / l), v => fmt(v, 2))));
      side.append(ipEq('softmax(x)<sub>i</sub> = e<sup>x<sub>i</sub> − m</sup> ÷ Σ<sub>j</sub> e<sup>x<sub>j</sub> − m</sup>', '13px'),
        h('p', null, h('b', null, '减去最大值 m 是为了不溢出'), '（e 的 80 次方就超出 FP16 的范围了），代价是要先扫一遍求 m。于是标准的「安全 softmax」要扫三遍：求最大值、求分母、写结果，每个元素从显存读 3 次、写 1 次，共 4 次访存。'),
        h('p', null, 'softmax 本身只有几次运算，它的耗时就等于这 4 次访存。'));
    }
    if (k === 1) {
      let mm = -Infinity, ll = 0;
      const rows = X.map(x => { const nm = Math.max(mm, x), ch = nm !== mm && mm !== -Infinity; ll = ll * Math.exp(mm - nm) + Math.exp(x - nm); mm = nm; return { mm, ll, ch }; });
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '第 1 遍：边读边更新 m 和 l（橙色 = 最大值变了，旧的 l 乘 e^(m旧 − m新)）'),
        cells(X, v => fmt(v, 1)), cells(rows, r => fmt(r.mm, 1), i => rows[i].ch ? 'ch' : ''), cells(rows, r => fmt(r.ll, 2), i => rows[i].ch ? 'ch' : ''),
        h('div', { class: 'calc', style: { gap: '18px', fontSize: '12px', color: 'var(--sub)' } }, h('span', null, '第 1 行 x　第 2 行 m　第 3 行 l'), h('span', null, `结果 m = ${fmt(mm, 1)}，l = ${fmt(ll, 3)}，和三遍法相同`)),
        pass('第 2 遍', '读 x，写 y = e^(x − m) / l', '')));
      side.append(ipEq('m<sub>新</sub> = max(m, x)　l ← l · e<sup>m − m<sub>新</sub></sup> + e<sup>x − m<sub>新</sub></sup>', '12.5px'),
        h('p', null, h('b', null, '在线 softmax 把前两遍合成一遍。'), '读到一个更大的数时，前面累加的分母都是按旧的最大值算的，只要整体乘一个系数就能改正。访存从 4 次降到 3 次（读 2、写 1）。NVIDIA 的 Milakov 和 Gimelshein（2018）在 V100 上测到 softmax 最高快 1.3 倍。'),
        h('p', null, '它真正的用处在融合：softmax 后面紧跟 top-k 时，两步融合成一遍，每个输入只读 1 次，论文测到最高快 5 倍；FlashAttention 把 softmax 和前后两个矩阵乘融合，分数矩阵根本不写回显存（第 23 章），用的就是这个公式。'));
    }
    if (k === 2) {
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '16 条线程求和（真实的 warp 有 32 条，多一步）'), warpSvg()));
      side.append(ipEq('for off in 16, 8, 4, 2, 1:　v += shfl_down(v, off)', '12.5px'),
        h('p', null, h('b', null, '求最大值、求分母都是归约：很多数合成一个。'), 'GPU 上一个 warp 是 32 条同步执行的线程，shuffle 指令让它们直接读邻居寄存器里的值，不经过共享内存。每一步把后一半加到前一半上，log₂32 = 5 步后第 0 条线程拿到总和。'),
        h('p', null, '一行有几千个数时，一个线程块里的每个 warp 先各自归约，把结果写进共享内存，再由一个 warp 归约一次。RMSNorm 的平方和、LayerNorm 的均值方差、交叉熵的 logsumexp 都是这个套路。'));
    }
    if (k === 3) {
      const sw = n * OM.ff * 2, rn = n * OM.d * 2;
      const chain = (t, ks, acc) => h('div', { class: 'ro-chain' }, h('span', { class: 'lbl', style: { width: '160px' } }, t), ...ks.flatMap((x, i) => [i ? car() : null, h('span', { class: 'ro-k' }, x)]), h('span', { class: 'num ro-n' }, acc));
      const rows = [['SwiGLU 未融合', ['silu：读 g，写 s', '乘法：读 s、u，写 y'], 5, sw], ['SwiGLU 融合', ['读 g、u，写 y'], 3, sw],
        ['残差 + RMSNorm 未融合', ['加法：读 x、r，写 h', 'RMSNorm：读 h，写 y'], 5, rn], ['残差 + RMSNorm 融合', ['读 x、r，写 h、y'], 4, rn]];
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } }, h('span', { class: 'lbl' }, `每层每次前向，n = ${n.toLocaleString()} 个 token，BF16`),
        ...rows.map(([t, ks, a, sz]) => chain(t, ks, `${a} 次访存 · ${fmt(a * sz / 1e6, 0)} MB · ${us(a * sz / HW.bw)}`))));
      const save = 2 * sw + rn * 2;
      side.append(h('p', null, h('b', null, '融合就是让中间结果留在寄存器里。'), 'silu 的输出 s 写回显存又马上被读回来，融合后这一来一回就省了；残差加法的结果 h 下一层还要用，必须写回，但 RMSNorm 不必再读一次。'),
        h('p', null, `本书模型每层有 1 个 SwiGLU、2 个「残差 + RMSNorm」，n = ${n.toLocaleString()} 时每层每次前向少读写约 ${fmt(save / 1e6, 0)} MB，28 层合计约 ${us(28 * save / HW.bw)}。训练时省得更多：融合的 SwiGLU 不保存 s，反向时从 g 重算，激活显存也少了。`),
        h('p', null, '这类融合可以手写 CUDA 或 Triton kernel（Liger Kernel、Apex），也可以交给编译器：torch.compile 会自动把相邻的逐元素算子和归约融合成 Triton kernel。'));
    }
  }
  draw();
  return { step: i => { k = i; draw(); } };
};

/* 图 30.4　融合的线性层 + 交叉熵：不把 [token 数, 词表] 的 logits 整个存下来 */
FIG.fusedCE = (st, fig) => {
  let k = 0, ni = 1, ci = 1, cur = 0;
  const NS_ = [2048, 8192, 32768, 65536], CS = [1024, 2048, 4096];
  const nSeg = seg(NS_.map(v => v >= 1024 ? v / 1024 + 'K' : v), i => { ni = i; cur = 0; draw(); }, 1);
  const cSeg = seg(CS.map(String), i => { ci = i; cur = 0; draw(); }, 1);
  const nxt = opBtn('下一块 →', () => { cur++; draw(); });
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '一步训练的 token 数（批 × 长度）'), nSeg, h('span', { class: 'lbl ce-c' }, '块大小'), cSeg, nxt);
  const box = h('div'), side = h('div', { class: 'qf-side' });
  st.append(head, h('div', { class: 'qf-wrap', style: { alignItems: 'flex-start' } }, box, side));
  const G = v => fmt(v / 1e9, v < 1e10 ? 2 : 1) + ' GB';
  function draw() {
    const n = NS_[ni], c = CS[ci], V = OM.V, nc = Math.ceil(n / c);
    cSeg.style.display = nxt.style.display = k === 1 ? '' : 'none'; head.querySelector('.ce-c').style.display = k === 1 ? '' : 'none';
    box.innerHTML = ''; side.innerHTML = '';
    const full = [{ t: '整个模型的 BF16 权重', v: 2 * OM.P, c: '#9aa7b5' }, { t: 'logits（BF16）', v: n * V * 2, c: '#4f7fd9' }, { t: '转 FP32 算 softmax', v: n * V * 4, c: '#c26a12' }, { t: 'logits 的梯度（FP32）', v: n * V * 4, c: '#d6336c' }];
    if (k === 0) {
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, `n = ${n.toLocaleString()} 个 token，词表 ${V.toLocaleString()}`),
        barRows(full, { f: G, lw: 150, bw: 300 }), h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '520px' } }, '按常见的未融合实现估算：输出头先算出整块 logits，再转成 FP32 算 softmax 和交叉熵，反向时再存一份同样大小的梯度。')));
      side.append(ipEq(`logits = h · W<sub>head</sub><sup>T</sup>　[${n.toLocaleString()}, 2048] × [2048, ${V.toLocaleString()}]`, '12px'),
        h('p', null, h('b', null, '最后一层最占显存的往往不是模型，而是 logits。'), `本书模型的词表有 ${V.toLocaleString()} 个词，每个 token 都要对全部词打一次分。n = ${n.toLocaleString()} 时，光这几块就要 ${G(n * V * 10)}，是整个模型权重的 ${fmt(n * V * 10 / (2 * OM.P), 1)} 倍。`),
        h('p', null, 'Liger Kernel 论文举的例子更夸张：Gemma 的词表 256K，批 8、长 4096 时，BF16 的 logits 一块就有 16.8 GB。'));
    }
    if (k === 1) {
      const shown = Math.min(nc, 32), at_ = cur % nc;
      box.append(h('div', { class: 'vstack', style: { gap: '10px' } },
        h('span', { class: 'lbl' }, `把 ${n.toLocaleString()} 个 token 按 ${c} 个一块，共 ${nc} 块，依次处理`),
        h('div', { class: 'ce-chunks' }, ...Array.from({ length: shown }, (_, i) => h('i', { class: i < at_ ? 'done' : i === at_ ? 'cur' : '' })), nc > shown ? h('span', { class: 'qv-more' }, `… ${nc}`) : null),
        h('div', { class: 'ce-flow' }, ...[['h 的一块', `[${c}, 2048]`], ['× W 得 logits', `[${c}, ${V.toLocaleString()}]`], ['交叉熵内核', '算损失，梯度原地写回'], ['反传这一块', 'dh = dz · W　dW += hᵀ · dz'], ['丢掉 logits', '换下一块']].flatMap(([t, s], i) => [i ? car() : null, h('div', { class: 'qf-blk ' + ['xa', 'sa', 'ff', 'ff2', 'xa'][i] }, h('b', null, t), h('small', null, s))])),
        barRows([{ t: '未融合：整块 logits', v: n * V * 10, c: '#c26a12' }, { t: '分块：一块 FP32 logits', v: c * V * 4, c: '#2b8a3e' }], { f: G, lw: 150, bw: 300, max: n * V * 10 })));
      side.append(h('p', null, h('b', null, '分块以后，任何时候只有一块 logits 在显存里。'), `每块算完损失，立刻在前向里把这一块对 h 和 W 的梯度也算掉，然后丢弃这一块的 logits。峰值从 ${G(n * V * 10)} 降到约 ${G(c * V * 4)}，而且不随 n 增长。`),
        h('p', null, 'Liger 的 FusedLinearCrossEntropy 就是这样做的：把 [批, 长度, 隐藏维] 压平成二维，按块依次过输出头，块大小取接近隐藏维度；每块的梯度按「块大小 ÷ 总 token 数」缩放，保证和整批取平均一致。反向时梯度已经算好，直接返回。'));
    }
    if (k === 2) {
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } },
        ipEq('loss = logsumexp(z) − z<sub>y</sub>　　∂loss / ∂z = softmax(z) − onehot(y)', '13px'),
        h('div', { class: 'ce-flow' }, ...[['第 1 遍', '读 z：在线求 m、l', 'xa'], ['算损失', 'm + log l − z_y', 'sa'], ['第 2 遍', '读 z，写回 e^(z − m)/l，再在 y 处减 1', 'ff']].flatMap(([t, s, c2], i) => [i ? car() : null, h('div', { class: 'qf-blk ' + c2 }, h('b', null, t), h('small', null, s))])),
        h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '520px' } }, '写回的位置就是 z 自己：logits 和它的梯度从不同时存在。')));
      side.append(h('p', null, h('b', null, '交叉熵的梯度只要 softmax 的结果，'), '所以前向里就能算好：第 1 遍用在线 softmax 求出最大值和分母，顺便得到损失；第 2 遍把每个位置改写成 softmax 概率，再在正确答案的位置减 1。'),
        h('p', null, '原地写回省掉一份 [块大小, 词表] 的张量，也省掉反向时再读一遍 logits。这就是上一节的「在线 softmax + 融合」用在损失函数上。'));
    }
    if (k === 3) {
      const tens = OM.L * 11 + 2;
      box.append(h('div', { class: 'vstack', style: { gap: '8px' } },
        h('span', { class: 'lbl' }, `AdamW 更新一步要启动几次 kernel（本书模型约 ${tens} 个参数张量）`),
        barRows([{ t: '逐个张量循环', v: tens * 6, c: '#c26a12' }, { t: 'foreach：一批张量一起', v: 40, c: '#4f7fd9' }, { t: 'fused：多张量 kernel', v: 8, c: '#2b8a3e' }], { f: v => v > 100 ? '约 ' + v.toLocaleString() : v > 20 ? '几十' : '几个', lw: 170, bw: 260 }),
        h('span', { class: 'note', style: { fontSize: '12px', maxWidth: '520px' } }, '逐个张量按每个 6 个逐元素运算（更新 m、v，偏差修正，更新参数）粗略估算；foreach 和 fused 把很多张量打包进同一次启动，次数只是量级。')));
      side.append(h('p', null, h('b', null, '融合不只省显存读写，也省启动次数。'), 'AdamW 对每个参数张量做的都是逐元素运算，逐个张量循环会启动上千个小 kernel；PyTorch 的 foreach 实现把同一种运算对一批张量一起做，fused 实现把整个更新写成一个多张量 kernel。'),
        h('p', null, 'SwiGLU 融合后反向重算激活，不存中间结果；RMSNorm 融合后前向顺便存下每行的归一化系数，反向不用再求一次平方和。Liger Kernel 把 RMSNorm、RoPE、SwiGLU、交叉熵等写成 Triton kernel，论文报告和 Hugging Face 的实现相比，平均训练吞吐提高 20%、显存减少 60%。'));
    }
  }
  draw();
  return { step: i => { k = i; cur = 0; draw(); } };
};

/* 图 30.5　启动开销与 CUDA Graph。一层 13 个 kernel，GPU 耗时按批大小 1 的解码估算（读权重 ÷ 带宽，小 kernel 记 2 µs） */
FIG.cudaGraph = (st, fig) => {
  let k = 0, cpu = 6, bsz = 5;
  const KS = [['RMSNorm', 2], ['QKV 矩阵乘', OM.d * (OM.d + 2 * OM.nkv * OM.hd) * 2 / HW.bw * 1e6], ['q/k 归一化', 2], ['RoPE', 2], ['写 KV 缓存', 2], ['注意力', 3],
    ['O 矩阵乘', OM.d * OM.d * 2 / HW.bw * 1e6], ['残差', 2], ['RMSNorm', 2], ['gate/up 矩阵乘', 2 * OM.d * OM.ff * 2 / HW.bw * 1e6], ['SwiGLU', 2], ['down 矩阵乘', OM.d * OM.ff * 2 / HW.bw * 1e6], ['残差', 2]];
  const sl = h('input', { type: 'range', min: 2, max: 20, value: cpu, style: { width: '160px' } }), lt = h('span', { class: 'num' });
  const bl = h('input', { type: 'range', min: 1, max: 40, value: bsz, style: { width: '160px' } }), bt = h('span', { class: 'num' });
  sl.addEventListener('input', () => { cpu = +sl.value; draw(); });
  bl.addEventListener('input', () => { bsz = +bl.value; draw(); });
  const head = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '每个算子 CPU 侧耗时'), sl, lt, h('span', { class: 'note' }, 'Python、框架分发和 CUDA 驱动加在一起，可拖动'));
  const head2 = h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '当前批大小'), bl, bt);
  const box = h('div');
  st.append(head, head2, box);
  let PX = 5;
  function sim(n) {                    // 逐个 kernel：CPU 发射完它才能开始，GPU 还在忙就排队
    let c = 0, g = 0; const ev = [];
    for (let i = 0; i < n; i++) { const [t, d] = KS[i % KS.length]; c += cpu; const s0 = Math.max(c, g); g = s0 + d; ev.push({ t, c0: c - cpu, c1: c, s0, g }); }
    return { ev, end: g };
  }
  const lane = (lab, blocks, w) => h('div', { class: 'cg-lane' }, h('span', { class: 'lbl' }, lab), h('div', { class: 'cg-track', style: { width: w + 'px' } }, ...blocks));
  const blk = (x0, x1, cls, t) => h('i', { class: cls, title: t, style: { left: x0 * PX + 'px', width: Math.max(1, (x1 - x0) * PX - 1) + 'px' } });
  function draw() {
    lt.textContent = cpu + ' µs'; bt.textContent = bsz;
    head2.style.display = k === 2 ? '' : 'none';
    const one = sim(KS.length), nStep = OM.L * KS.length + 4, gpuStep = OM.L * KS.reduce((a, x) => a + x[1], 0) + 2 * OM.V * OM.d / HW.bw * 1e6 + 6;
    const eagerStep = sim(nStep).end + 2 * OM.V * OM.d / HW.bw * 1e6, graphStep = gpuStep + cpu;
    PX = 620 / one.end;
    const W = 628;
    box.innerHTML = '';
    const rows = [h('span', { class: 'lbl' }, '本书模型一层的 13 个 kernel（批大小 1 的解码）')];
    rows.push(lane('逐个发射：CPU', one.ev.map(e => blk(e.c0, e.c1, 'cpu', e.t)), W), lane('GPU', one.ev.map(e => blk(e.s0, e.g, 'gpu', e.t)), W));
    if (k >= 1) {
      let g = cpu; const gev = KS.map(([t, d]) => { const s0 = g; g += d; return { t, s0, g }; });
      rows.push(lane('CUDA Graph：CPU', [blk(0, cpu, 'cpu', '一次 graph launch')], W), lane('GPU', gev.map(e => blk(e.s0, e.g, 'gpu', e.t)), W));
    }
    const sum = h('div', { class: 'calc', style: { gap: '22px', fontSize: '13px', marginTop: '4px' } },
      h('span', null, `整步 ${nStep} 个 kernel，GPU 实际干活 ${us(gpuStep * 1e-6)}`), h('span', null, h('b', null, '逐个发射 '), us(eagerStep * 1e-6), `（GPU 忙 ${pct(gpuStep / eagerStep, 0)}）`),
      k >= 1 ? h('span', null, h('b', null, 'CUDA Graph '), us(graphStep * 1e-6), `，快 ${fmt(eagerStep / graphStep, 1)} 倍`) : null);
    box.append(h('div', { class: 'vstack', style: { gap: '6px' } }, ...rows, sum));
    if (k === 0) box.append(ipNote('解码时一个 kernel 往往只跑几微秒，CPU 发射它的时间却差不多甚至更长：GPU 干完一个，下一个还没发过来，时间线上全是空隙（灰色）。批大小 1 时把一步的 kernel 数乘上去，CPU 侧的开销能比 GPU 实际计算还长。vLLM 的文档原话：解码时 CPU 发射小 kernel 的时间可能和 GPU 执行一样长。'));
    if (k === 1) box.append(ipNote('CUDA Graph 先把一整步的 kernel 序列「录」下来（capture），之后每步只发射一次（replay），跳过 Python、C++ 框架和驱动的参数准备与分发，GPU 上的 kernel 首尾相接。录的时候用真实的 kernel 跑一遍，所以结果和逐个发射完全一样。'));
    if (k === 2) {
      const caps = [1, 2, 4, 8, 16, 24, 32, 40], pad = caps.find(c => c >= bsz);
      box.append(h('div', { class: 'vstack', style: { gap: '6px', marginTop: '8px' } },
        h('div', { class: 'calc', style: { gap: '4px' } }, h('span', { class: 'lbl', style: { width: '150px' } }, '事先录好的批大小'), ...caps.map(c => h('span', { class: 'tok' + (c === pad ? ' vis' : ''), style: { minWidth: '30px', height: '24px', fontSize: '12px' } }, c))),
        h('div', { class: 'calc', style: { gap: '2px' } }, h('span', { class: 'lbl', style: { width: '150px' } }, `批 ${bsz} → 用 ${pad} 的图`), ...Array.from({ length: pad }, (_, i) => h('i', { class: 'cg-slot' + (i >= bsz ? ' pad' : '') }))),
        ipNote(`录下来的图里，每个 kernel 的参数、指针地址、张量形状都是固定的，所以只能用于静态形状。vLLM 的做法是事先为一组批大小各录一张图，实际批大小向上补齐到最近的那张（这里补了 ${pad - bsz} 个空位），超过最大值就退回逐个发射。MoE 的分组矩阵乘在 CUDA Graph 下不知道每个专家分到几个 token，DeepGEMM 为此提供了按掩码计算的版本（第 24 章）。torch.compile 的 reduce-overhead 模式也会自动用 CUDA Graph，同时把小算子融合起来，kernel 数本身也变少了。`)));
    }
  }
  draw();
  return { step: i => { k = i; draw(); } };
};
