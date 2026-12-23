/* ===== 试验台：浏览器里的微型自动求导 + 可拼装的 Transformer =====
   语料：12 首五言绝句（公有领域）；图片：书中的猫（CC0）与狗（公有领域）照片。
   模型宽 8 维、2 层、2 个头，用 Adam 真实训练；训练前后的矩阵直接取自模型参数与前向结果。 */
const LAB = (() => {
  /* ---------- 二维张量与反向传播 ---------- */
  let tape = [];
  class Tn { constructor(r, c, d) { this.r = r; this.c = c; this.d = d || new Float32Array(r * c); this.g = null; this.back = null; } }
  const G = t => t.g || (t.g = new Float32Array(t.r * t.c));
  const node = (r, c, back) => { const t = new Tn(r, c); t.back = back; tape.push(t); return t; };
  function matmul(A, B) {
    const n = A.r, k = A.c, m = B.c, O = node(n, m, null), a = A.d, b = B.d, o = O.d;
    for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) { const av = a[i * k + p]; if (!av) continue; const bo = p * m, oo = i * m; for (let j = 0; j < m; j++) o[oo + j] += av * b[bo + j]; }
    O.back = () => { const g = O.g; if (!g) return; const gA = G(A), gB = G(B);
      for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) { let s = 0; const av = a[i * k + p]; for (let j = 0; j < m; j++) { s += g[i * m + j] * b[p * m + j]; gB[p * m + j] += av * g[i * m + j]; } gA[i * k + p] += s; } };
    return O;
  }
  function add(A, B) { const O = node(A.r, A.c, null); for (let i = 0; i < O.d.length; i++) O.d[i] = A.d[i] + B.d[i];
    O.back = () => { if (!O.g) return; const gA = G(A), gB = G(B); for (let i = 0; i < O.g.length; i++) { gA[i] += O.g[i]; gB[i] += O.g[i]; } }; return O; }
  function gather(W, ids) { const c = W.c, O = node(ids.length, c, null); ids.forEach((id, i) => O.d.set(W.d.subarray(id * c, id * c + c), i * c));
    O.back = () => { if (!O.g) return; const gW = G(W); ids.forEach((id, i) => { for (let j = 0; j < c; j++) gW[id * c + j] += O.g[i * c + j]; }); }; return O; }
  function addPos(X, P, T) { const c = X.c, O = node(X.r, c, null); for (let i = 0; i < X.r; i++) for (let j = 0; j < c; j++) O.d[i * c + j] = X.d[i * c + j] + P.d[(i % T) * c + j];
    O.back = () => { if (!O.g) return; const gX = G(X), gP = G(P); for (let i = 0; i < X.r; i++) for (let j = 0; j < c; j++) { gX[i * c + j] += O.g[i * c + j]; gP[(i % T) * c + j] += O.g[i * c + j]; } }; return O; }
  function rmsnorm(X, g) { const n = X.r, c = X.c, O = node(n, c, null), R = new Float32Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < c; j++) s += X.d[i * c + j] ** 2; R[i] = Math.sqrt(s / c + 1e-5); for (let j = 0; j < c; j++) O.d[i * c + j] = X.d[i * c + j] / R[i] * g.d[j]; }
    O.back = () => { if (!O.g) return; const gX = G(X), gg = G(g);
      for (let i = 0; i < n; i++) { let dot = 0; for (let j = 0; j < c; j++) { const xh = X.d[i * c + j] / R[i], dxh = O.g[i * c + j] * g.d[j]; gg[j] += O.g[i * c + j] * xh; dot += dxh * xh; }
        for (let j = 0; j < c; j++) { const xh = X.d[i * c + j] / R[i], dxh = O.g[i * c + j] * g.d[j]; gX[i * c + j] += (dxh - xh * dot / c) / R[i]; } } }; return O; }
  function silu(X) { const O = node(X.r, X.c, null), S = new Float32Array(X.d.length); for (let i = 0; i < X.d.length; i++) { S[i] = 1 / (1 + Math.exp(-X.d[i])); O.d[i] = X.d[i] * S[i]; }
    O.back = () => { if (!O.g) return; const gX = G(X); for (let i = 0; i < X.d.length; i++) gX[i] += O.g[i] * S[i] * (1 + X.d[i] * (1 - S[i])); }; return O; }
  // 多头注意力：每 T 行是一条序列；causal = 是否挡住未来
  function attention(Q, K, V, T, H, causal) {
    const n = Q.r, c = Q.c, dh = c / H, B = n / T, sc = 1 / Math.sqrt(dh), O = node(n, c, null), P = new Float32Array(B * H * T * T);
    for (let b = 0; b < B; b++) for (let hh = 0; hh < H; hh++) for (let i = 0; i < T; i++) {
      const qi = (b * T + i) * c + hh * dh, pr = ((b * H + hh) * T + i) * T; let mx = -1e30;
      for (let j = 0; j < T; j++) { if (causal && j > i) { P[pr + j] = -1e30; continue; } let s = 0; const kj = (b * T + j) * c + hh * dh; for (let e = 0; e < dh; e++) s += Q.d[qi + e] * K.d[kj + e]; P[pr + j] = s * sc; if (P[pr + j] > mx) mx = P[pr + j]; }
      let z = 0; for (let j = 0; j < T; j++) { P[pr + j] = P[pr + j] <= -1e29 ? 0 : Math.exp(P[pr + j] - mx); z += P[pr + j]; }
      for (let j = 0; j < T; j++) { P[pr + j] /= z; const vj = (b * T + j) * c + hh * dh; for (let e = 0; e < dh; e++) O.d[qi + e] += P[pr + j] * V.d[vj + e]; } }
    O.P = P;
    O.back = () => { if (!O.g) return; const gQ = G(Q), gK = G(K), gV = G(V), dP = new Float32Array(T);
      for (let b = 0; b < B; b++) for (let hh = 0; hh < H; hh++) for (let i = 0; i < T; i++) {
        const qi = (b * T + i) * c + hh * dh, pr = ((b * H + hh) * T + i) * T; let s2 = 0;
        for (let j = 0; j < T; j++) { const vj = (b * T + j) * c + hh * dh; let s = 0; for (let e = 0; e < dh; e++) { s += O.g[qi + e] * V.d[vj + e]; gV[vj + e] += P[pr + j] * O.g[qi + e]; } dP[j] = s; s2 += s * P[pr + j]; }
        for (let j = 0; j < T; j++) { const ds = P[pr + j] * (dP[j] - s2) * sc; if (!ds) continue; const kj = (b * T + j) * c + hh * dh; for (let e = 0; e < dh; e++) { gQ[qi + e] += ds * K.d[kj + e]; gK[kj + e] += ds * Q.d[qi + e]; } } } };
    return O;
  }
  // 把视觉 token（每个样本 nv 行）放在文字（每个样本 nt 行）前面，拼成每个样本 nv + nt 行
  function splice(Vt, Tx, nv, nt) { const c = Tx.c, B = Tx.r / nt, O = node(B * (nv + nt), c, null);
    for (let b = 0; b < B; b++) { O.d.set(Vt.d.subarray(b * nv * c, (b + 1) * nv * c), b * (nv + nt) * c); O.d.set(Tx.d.subarray(b * nt * c, (b + 1) * nt * c), (b * (nv + nt) + nv) * c); }
    O.back = () => { if (!O.g) return; const gV = G(Vt), gT = G(Tx);
      for (let b = 0; b < B; b++) { for (let i = 0; i < nv * c; i++) gV[b * nv * c + i] += O.g[b * (nv + nt) * c + i]; for (let i = 0; i < nt * c; i++) gT[b * nt * c + i] += O.g[(b * (nv + nt) + nv) * c + i]; } }; return O; }
  function crossEntropy(Lg, tg) { const n = Lg.r, V = Lg.c, Pm = new Float32Array(n * V); let loss = 0, cnt = 0;
    for (let i = 0; i < n; i++) { if (tg[i] < 0) continue; let mx = -1e30; for (let j = 0; j < V; j++) mx = Math.max(mx, Lg.d[i * V + j]); let z = 0; for (let j = 0; j < V; j++) { Pm[i * V + j] = Math.exp(Lg.d[i * V + j] - mx); z += Pm[i * V + j]; }
      for (let j = 0; j < V; j++) Pm[i * V + j] /= z; loss -= Math.log(Pm[i * V + tg[i]] + 1e-12); cnt++; }
    const O = node(1, 1, null); O.d[0] = loss / cnt; O.P = Pm;
    O.back = () => { const gL = G(Lg); for (let i = 0; i < n; i++) { if (tg[i] < 0) continue; for (let j = 0; j < V; j++) gL[i * V + j] += (Pm[i * V + j] - (j === tg[i] ? 1 : 0)) / cnt; } }; return O; }
  function backward(loss) { loss.g = new Float32Array([1]); for (let i = tape.length - 1; i >= 0; i--) tape[i].back && tape[i].back(); }

  /* ---------- 随机数 ---------- */
  const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const gauss = r => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const param = (r, c, std, rnd, fill) => { const t = new Tn(r, c); for (let i = 0; i < t.d.length; i++) t.d[i] = fill != null ? fill : gauss(rnd) * std; return t; };

  /* ---------- 语料：12 首五言绝句（公有领域） ---------- */
  const POEMS = [
    ['静夜思', '李白', '床前明月光，疑是地上霜。举头望明月，低头思故乡。'], ['春晓', '孟浩然', '春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。'],
    ['登鹳雀楼', '王之涣', '白日依山尽，黄河入海流。欲穷千里目，更上一层楼。'], ['相思', '王维', '红豆生南国，春来发几枝。愿君多采撷，此物最相思。'],
    ['鹿柴', '王维', '空山不见人，但闻人语响。返景入深林，复照青苔上。'], ['江雪', '柳宗元', '千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。'],
    ['寻隐者不遇', '贾岛', '松下问童子，言师采药去。只在此山中，云深不知处。'], ['悯农', '李绅', '锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。'],
    ['竹里馆', '王维', '独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。'], ['宿建德江', '孟浩然', '移舟泊烟渚，日暮客愁新。野旷天低树，江清月近人。'],
    ['夜宿山寺', '李白', '危楼高百尺，手可摘星辰。不敢高声语，恐惊天上人。'], ['鸟鸣涧', '王维', '人闲桂花落，夜静春山空。月出惊山鸟，时鸣春涧中。']];
  const HALVES = POEMS.flatMap(p => [p[2].slice(0, 12), p[2].slice(12, 24)]);
  const CHARS = [...new Set(HALVES.join(''))], CI = Object.fromEntries(CHARS.map((c, i) => [c, i]));
  const VIS_TXT = '图里的动物叫声是', ANS = ['喵', '汪'], VCH = [...new Set(VIS_TXT + ANS.join('') + '。')], VI = Object.fromEntries(VCH.map((c, i) => [c, i]));

  /* ---------- 可拼装的模型 ---------- */
  const D = 8, H = 2, FF = 32, NL = 2;
  // parts：emb pos norm attn mask ffn resid head ｜ VLM：patch venc conn splice
  function build(parts, mode, seed) {
    const r = rng(seed), V = mode === 'vlm' ? VCH.length : CHARS.length, T = mode === 'vlm' ? VIS_TXT.length + 1 : 11, NV = 16, VW = 12;
    const P = { E: param(V, D, .5, r), Pos: param(mode === 'vlm' ? NV + T : T, D, .3, r), Wout: param(D, V, 1 / Math.sqrt(D), r), gF: param(1, D, 0, r, 1), L: [] };
    for (let l = 0; l < NL; l++) P.L.push({ g1: param(1, D, 0, r, 1), g2: param(1, D, 0, r, 1), Wq: param(D, D, 1 / Math.sqrt(D), r), Wk: param(D, D, 1 / Math.sqrt(D), r), Wv: param(D, D, 1 / Math.sqrt(D), r), Wo: param(D, D, 1 / Math.sqrt(D), r), W1: param(D, FF, 1 / Math.sqrt(D), r), W2: param(FF, D, 1 / Math.sqrt(FF), r) });
    if (mode === 'vlm') Object.assign(P, { Wp: param(192, VW, 1 / Math.sqrt(192), r), vg: param(1, VW, 0, r, 1), Vq: param(VW, VW, 1 / Math.sqrt(VW), r), Vk: param(VW, VW, 1 / Math.sqrt(VW), r), Vv: param(VW, VW, 1 / Math.sqrt(VW), r), Vo: param(VW, VW, 1 / Math.sqrt(VW), r), C1: param(VW, 16, 1 / Math.sqrt(VW), r), C2: param(16, D, 1 / 4, r) });
    const list = [P.E, P.Pos, P.Wout, P.gF, ...P.L.flatMap(l => Object.values(l)), ...(mode === 'vlm' ? [P.Wp, P.vg, P.Vq, P.Vk, P.Vv, P.Vo, P.C1, P.C2] : [])];
    return { P, list, parts, mode, V, T, NV, VW };
  }
  function check(m) {
    const p = m.parts;
    if (!p.emb) return '缺少词嵌入：编号进不了模型，没有任何可算的向量。';
    if (!p.head) return '缺少输出头：模型输出的是 8 维向量，变不成词表上的概率，无法计算损失。';
    if (m.mode === 'vlm') {
      if (!p.patch) return '缺少切块嵌入：图片的像素进不了模型。';
      if (p.splice && !p.conn) return `形状对不上：视觉 token 是 ${m.VW} 维，语言模型是 ${D} 维，没有连接器就拼不进去。`;
    }
    return null;
  }
  // 前向：返回 {logits, attnP(第 1 层), x0(嵌入后)}；opt.forceMask 用于评测
  function forward(m, batch, opt = {}) {
    tape = [];
    const p = m.parts, P = m.P, causal = opt.forceMask ? true : !!p.mask;
    let X = gather(P.E, batch.ids), T = m.T, x0 = X;
    if (m.mode === 'vlm' && p.splice) {
      let Vt = matmul(batch.patches, P.Wp);                                  // 切块嵌入：[B·16, 192] → [B·16, 12]
      if (p.venc) { const h = p.norm ? rmsnorm(Vt, P.vg) : Vt; const a = matmul(attention(matmul(h, P.Vq), matmul(h, P.Vk), matmul(h, P.Vv), m.NV, 2, false), P.Vo); Vt = p.resid ? add(Vt, a) : a; }
      Vt = matmul(silu(matmul(Vt, P.C1)), P.C2);                              // 连接器：12 → 16 → 8
      var vis = Vt; X = splice(Vt, X, m.NV, T); T = m.NV + T;
    }
    if (p.pos) X = addPos(X, P.Pos, T);
    let attnP = null;
    for (const L of P.L) {
      if (p.attn) { const h = p.norm ? rmsnorm(X, L.g1) : X; const at = attention(matmul(h, L.Wq), matmul(h, L.Wk), matmul(h, L.Wv), T, H, causal); if (!attnP) attnP = at.P; const a = matmul(at, L.Wo); X = p.resid ? add(X, a) : a; }
      if (p.ffn) { const h = p.norm ? rmsnorm(X, L.g2) : X; const f = matmul(silu(matmul(h, L.W1)), L.W2); X = p.resid ? add(X, f) : f; }
    }
    if (p.norm) X = rmsnorm(X, P.gF);
    return { logits: matmul(X, P.Wout), attnP, x0, T, vis: typeof vis === 'undefined' ? null : vis };
  }

  /* ---------- 数据 ---------- */
  // 每个样本：从某首诗的随机位置截 12 个字，前 11 个是输入、后 11 个是目标（评测时取全部起点）
  const win = (ps, o) => { const s = ps.slice(o, o + 12); return s; };
  function lmBatch(r, n = 32) { const ids = [], tg = [], add = s => { for (let i = 0; i < 11; i++) { ids.push(CI[s[i]]); tg.push(CI[s[i + 1]]); } };
    if (!r) { POEMS.forEach(p => { for (let o = 0; o <= 12; o++) add(win(p[2], o)); }); return { ids, tg }; }
    for (let k = 0; k < n; k++) { const p = POEMS[Math.floor(r() * POEMS.length)][2]; add(win(p, Math.floor(r() * 13))); } return { ids, tg }; }
  let IMG = null;                       // 两张照片缩到 48×48 的像素
  function loadImgs(done) { if (IMG) return done(); const out = []; let k = 0;
    ['cat512', 'dog512'].forEach((n, i) => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas'); c.width = c.height = 48; const g = c.getContext('2d'); g.drawImage(im, 0, 0, 48, 48); out[i] = g.getImageData(0, 0, 48, 48).data; if (++k === 2) { IMG = out; done(); } }; im.src = DATA.img[n]; }); }
  function crop(lab, r) {              // 随机裁 32×32（缩放到 32）、随机翻转、亮度抖动 → 16 个 8×8×3 的图块
    const src = IMG[lab], s = 32 + Math.floor(r() * 17), x0 = Math.floor(r() * (48 - s + 1)), y0 = Math.floor(r() * (48 - s + 1)), fl = r() < .5, br = .8 + .4 * r(), px = new Float32Array(32 * 32 * 3);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) { const sx = x0 + Math.floor((fl ? 31 - x : x) * s / 32), sy = y0 + Math.floor(y * s / 32), k = (sy * 48 + sx) * 4; for (let ch = 0; ch < 3; ch++) px[(y * 32 + x) * 3 + ch] = Math.min(1, src[k + ch] / 255 * br) - .5; }
    const pt = new Float32Array(16 * 192);
    for (let py = 0; py < 4; py++) for (let pxi = 0; pxi < 4; pxi++) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) for (let ch = 0; ch < 3; ch++) pt[(py * 4 + pxi) * 192 + (y * 8 + x) * 3 + ch] = px[((py * 8 + y) * 32 + pxi * 8 + x) * 3 + ch];
    return pt;
  }
  function vlmBatch(n, r) { const labs = [], ids = [], tg = [], pt = new Float32Array(n * 16 * 192); const txt = VIS_TXT;
    for (let b = 0; b < n; b++) { const lab = b % 2; labs.push(lab); pt.set(crop(lab, r), b * 16 * 192); const s = txt + ANS[lab];
      for (let i = 0; i < s.length; i++) { ids.push(VI[s[i]]); tg.push(i + 1 < s.length ? VI[s[i + 1]] : VI['。']); } }
    return { ids, tg, labs, patches: new Tn(n * 16, 192, pt) }; }

  /* ---------- 训练 ---------- */
  function makeTrainer(m, o = {}) {
    const lr0 = o.lr || .03, total = o.steps || 600, b1 = .9, b2 = .999, Mm = m.list.map(t => new Float32Array(t.d.length)), Vv = m.list.map(t => new Float32Array(t.d.length));
    const r = rng(o.seed || 1), evR = rng(99), evBatch = m.mode === 'vlm' ? (IMG ? vlmBatch(32, evR) : null) : lmBatch();
    let step = 0;
    const tgOf = (bt, T) => { if (m.mode !== 'vlm' || !m.parts.splice) return bt.tg; const out = []; const nt = m.T, B = bt.tg.length / nt; for (let b = 0; b < B; b++) { for (let i = 0; i < m.NV; i++) out.push(-1); for (let i = 0; i < nt; i++) out.push(bt.tg[b * nt + i]); } return out; };
    const ansAcc = (bt, f) => { if (m.mode !== 'vlm') return null; const nt = m.T, Tt = f.T, V = m.V, B = bt.labs.length; let ok = 0, lp = 0;
      for (let b = 0; b < B; b++) { const row = b * Tt + (Tt - 1) - 1 + 1 - 1; const i = b * Tt + (Tt - 2); let mx = -1e30, z = 0; for (let j = 0; j < V; j++) mx = Math.max(mx, f.logits.d[i * V + j]); for (let j = 0; j < V; j++) z += Math.exp(f.logits.d[i * V + j] - mx);
        const pc = Math.exp(f.logits.d[i * V + VI[ANS[bt.labs[b]]]] - mx) / z, po = Math.exp(f.logits.d[i * V + VI[ANS[1 - bt.labs[b]]]] - mx) / z; ok += pc > po; lp -= Math.log(pc + 1e-12); }
      return { acc: ok / B, aloss: lp / B }; };
    function evaluate() { const bt = evBatch, f = forward(m, bt, { forceMask: true }), ce = crossEntropy(f.logits, tgOf(bt, f.T)); return Object.assign({ loss: ce.d[0] }, ansAcc(bt, f) || {}); }
    function trainStep() {
      const bt = m.mode === 'vlm' ? vlmBatch(16, r) : lmBatch(r), f = forward(m, bt), ce = crossEntropy(f.logits, tgOf(bt, f.T));
      m.list.forEach(t => { t.g = null; }); backward(ce); step++;
      const lr = lr0 * (.1 + .45 * (1 + Math.cos(Math.PI * Math.min(1, step / total))));   // 余弦衰减到 10%
      m.list.forEach((t, k) => { if (!t.g) return; const M = Mm[k], Vq = Vv[k]; for (let i = 0; i < t.d.length; i++) { const g = Math.max(-5, Math.min(5, t.g[i])); M[i] = b1 * M[i] + (1 - b1) * g; Vq[i] = b2 * Vq[i] + (1 - b2) * g * g; t.d[i] -= lr * (M[i] / (1 - b1 ** step)) / (Math.sqrt(Vq[i] / (1 - b2 ** step)) + 1e-8); } });
      return ce.d[0];
    }
    return { trainStep, evaluate, get step() { return step; } };
  }
  // 续写（逐字，贪心）：模型只看到已经写出来的部分
  function generate(m, prompt, n = 10) { let s = prompt;
    for (let k = 0; k < n && s.length < 12; k++) { const ids = [...s].map(c => CI[c]).concat(Array(11 - Math.min(11, s.length)).fill(0)).slice(0, 11); const f = forward(m, { ids }, {}); const i = s.length - 1, V = m.V; let best = 0; for (let j = 1; j < V; j++) if (f.logits.d[i * V + j] > f.logits.d[i * V + best]) best = j; s += CHARS[best]; }
    return s; }
  function nextDist(m, prompt) { const ids = [...prompt].map(c => CI[c]).concat(Array(11 - prompt.length).fill(0)); const f = forward(m, { ids }, {}); const i = prompt.length - 1, V = m.V, row = Array.from(f.logits.d.subarray(i * V, i * V + V)); const mx = Math.max(...row), e = row.map(x => Math.exp(x - mx)), z = e.reduce((a, b) => a + b); return e.map((x, j) => [CHARS[j], x / z]).sort((a, b) => b[1] - a[1]).slice(0, 5); }
  return { build, check, forward, makeTrainer, generate, nextDist, loadImgs, vlmBatch, rng, CHARS, CI, VCH, VI, ANS, POEMS, HALVES, D, VIS_TXT, get IMG() { return IMG; } };
})();
