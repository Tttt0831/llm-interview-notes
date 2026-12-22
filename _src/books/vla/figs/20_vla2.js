/* 图 3.1　动作怎样变成 token：逐维分箱 vs FAST（DCT + 量化 + BPE），全部在浏览器里实时计算 */
function dct(x) { const N = x.length; return Array.from({ length: N }, (_, k) => { let s = 0; for (let n = 0; n < N; n++) s += x[n] * Math.cos(Math.PI * (n + .5) * k / N); return s * Math.sqrt((k ? 2 : 1) / N); }); }
function idct(C) { const N = C.length; return Array.from({ length: N }, (_, n) => C.reduce((s, c, k) => s + c * Math.sqrt((k ? 2 : 1) / N) * Math.cos(Math.PI * (n + .5) * k / N), 0)); }
FIG.fast = (st, fig) => {
  const H = 50, D = 7, tr = demoTraj(H);
  // 7 维动作（已归一化到 [−1, 1]）：x、y、z 位移，三个转角，夹爪
  const X = Array.from({ length: D }, (_, d) => Array.from({ length: H }, (_, i) => {
    const u = i / (H - 1);
    return [(tr[i][0] - 30) / 25, (tr[i][1] - 18) / 12, .6 * Math.sin(Math.PI * u) - .2, .25 * Math.sin(2 * Math.PI * u), -.15 + .3 * u, .1 * Math.cos(3 * u), i < 22 ? .9 : -.9][d];
  }));
  const C = X.map(dct);
  let gam = 10;
  const box = h('div');
  const mat = (cols, sc) => { const m = new Float32Array(H * D); cols.forEach((c, d) => c.forEach((v, i) => m[i * D + d] = v)); return texURL(m, H, D, { scale: sc }); };
  const plot = (series, w = 300, hh = 120) => {
    const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', w); svg.setAttribute('height', hh);
    const add = (t, a) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); svg.append(e); return e; };
    add('line', { x1: 0, y1: hh / 2, x2: w, y2: hh / 2, stroke: '#ddd' });
    for (const s of series) add('polyline', { points: s.y.map((v, i) => `${i / (s.y.length - 1) * (w - 4) + 2},${hh / 2 - v * hh * .45}`).join(' '), fill: 'none', stroke: s.c, 'stroke-width': s.w || 1.6, 'stroke-dasharray': s.dash || '' });
    return svg;
  };
  function draw(k) {
    const Q = C.map(c => c.map(v => Math.round(gam * v))), nz = Q.flat().filter(v => v).length;
    const R = Q.map(q => idct(q.map(v => v / gam))), err = Math.max(...R.flatMap((r, d) => r.map((v, i) => Math.abs(v - X[d][i]))));
    const bins = X.map(c => c.map(v => Math.min(255, Math.floor((v + 1) / 2 * 256)))), binR = bins.map(c => c.map(b => (b + .5) / 256 * 2 - 1));
    const binErr = Math.max(...binR.flatMap((r, d) => r.map((v, i) => Math.abs(v - X[d][i]))));
    box.innerHTML = '';
    const left = h('div', { class: 'citem' }, h('div', { class: 'cn' }, '动作块 [50, 7]'), cube({ w: 56, hgt: 100, d: 10, tex: mat(X, 1), dims: { h: '50', w: '7' } }));
    if (k === 0) box.append(h('div', { class: 'calc', style: { gap: '24px' } }, left,
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, 'x 位移（红）、z 位移（蓝）、夹爪（灰）随 50 个控制步变化'), plot([{ y: X[0], c: '#c0392b' }, { y: X[2], c: '#2f62a8' }, { y: X[6], c: '#9aa3ab' }])),
      h('span', { class: 'note', style: { maxWidth: '300px' } }, '每一维都已按分位数归一化到 [−1, 1]。曲线很平滑：相邻两步的数值几乎一样。')));
    if (k === 1) box.append(h('div', { class: 'calc', style: { gap: '24px' } }, left,
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '640px' } },
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `第 0 步 x = ${fmt(X[0][0], 4)}　→　箱号 ⌊(x + 1)/2 × 256⌋ = ${bins[0][0]}　→　还原 ${fmt(binR[0][0], 4)}`),
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `token 数 = 50 步 × 7 维 = 350；最大还原误差 ${fmt(binErr, 4)}（半个箱宽 = 1/256）`),
        h('span', { class: 'note' }, `误差不是问题，问题在 token 的信息量：x 维相邻两步的箱号相同的比例是 ${pct(bins[0].slice(1).filter((b, i) => b === bins[0][i]).length / (H - 1), 0)}。下一个 token 几乎总能从上一个猜到，自回归训练的损失很快变小，模型却没学到多少。控制频率越高，这个问题越严重。`))));
    if (k === 2) {
      const en = Array.from({ length: H }, (_, i) => C.reduce((a, c) => a + c[i] ** 2, 0)), tot = en.reduce((a, b) => a + b), cum5 = en.slice(0, 5).reduce((a, b) => a + b) / tot;
      box.append(h('div', { class: 'calc', style: { gap: '18px' } }, left, link('DCT', '每一维沿时间', { kind: 'op' }),
        h('div', { class: 'citem' }, h('div', { class: 'cn' }, '系数 [50, 7]'), cube({ w: 56, hgt: 100, d: 10, tex: mat(C, 1.2), dims: { h: '频率 0–49', w: '7' } })),
        h('div', { class: 'vstack', style: { maxWidth: '360px' } }, h('span', { class: 'lbl' }, '各频率的能量（7 维合计）'), plot([{ y: en.map(e => e / en[0] * 2 - 1), c: '#8a2b1f' }], 300, 90),
          h('span', { class: 'note' }, `前 5 个频率占了 ${pct(cum5, 1)} 的能量。平滑的曲线只需要少数低频余弦叠加。`))));
    }
    if (k === 3) box.append(h('div', { class: 'calc', style: { gap: '18px' } },
      h('div', { class: 'citem' }, h('div', { class: 'cn' }, `round(${gam} × 系数)`), cube({ w: 56, hgt: 100, d: 10, rows: null, tex: mat(Q, gam), dims: { h: '50', w: '7' } })),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '520px' } },
        h('div', null, seg(['γ = 4', 'γ = 10', 'γ = 30'], i => { gam = [4, 10, 30][i]; draw(3); }, [4, 10, 30].indexOf(gam))),
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `非零系数 ${nz} / 350　　逆 DCT 还原的最大误差 ${fmt(err, 3)}`),
        h('span', { class: 'note' }, `x 维的前 6 个整数：[${Q[0].slice(0, 6).join(', ')}]，后面几乎全是 0。γ 越大保留越多细节，token 也越多；FAST 默认 γ = 10。`)),
      h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, 'x 维：原始（红）与还原（黑虚线）'), plot([{ y: X[0], c: '#c0392b', w: 2.4 }, { y: R[0], c: '#222', dash: '4 3' }], 260, 110))));
    if (k === 4) {
      const flat = []; for (let i = 0; i < H; i++) for (let d = 0; d < D; d++) flat.push(Q[d][i]);
      const last = flat.reduce((a, v, i) => v ? i : a, 0);
      box.append(h('div', { class: 'vstack', style: { gap: '6px' } },
        h('span', { class: 'lbl' }, '按频率从低到高展平：先放 7 维的第 0 个系数，再放第 1 个……'),
        h('pre', { class: 'json', style: { maxWidth: '980px' } }, flat.slice(0, 70).join(' ') + ' …'),
        h('span', { class: 'note', style: { maxWidth: '900px' } }, `350 个整数里最后一个非零值在第 ${last} 位，之后全是 0。再用 BPE（第 1 章的分词方法）把常见的整数组合和成串的 0 合并成词表里的 token，序列长度就从 350 降到几十，而且长度随动作复杂程度变化。解码时反过来：BPE 还原整数 → 除以 γ → 逆 DCT。`)));
    }
  }
  st.append(box);
  return { step: k => draw(k) };
};

/* 图 4.1　流匹配：先手算一个数，再看一群粒子怎样从噪声走到两种动作 */
FIG.flow = (st, fig) => {
  const A = 2, eps = -1, t0 = .5;
  const ins = h('div', { class: 'insets', style: { borderTop: 0, marginTop: 0, paddingTop: 0 } });
  const eq = s => h('span', { class: 'big-eq', style: { fontSize: '14px' }, html: s.replace(/x_t/g, 'x<sub>t</sub>').replace(/v_θ/g, 'v<sub>θ</sub>').replace(/x₀\.₅/g, 'x<sub>0.5</sub>').replace(/x₁/g, 'x<sub>1</sub>').replace(/x₀/g, 'x<sub>0</sub>') });
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    eq(`训练样本：示范动作 A = ${A}，抽噪声 ε = ${eps}，抽时间 t = ${t0}`),
    eq(`x_t = t·ε + (1 − t)·A = ${t0} × (${eps}) + ${1 - t0} × ${A} = ${fmt(t0 * eps + (1 - t0) * A, 1)}`),
    eq(`目标速度 u = dx_t/dt = ε − A = ${eps} − ${A} = ${eps - A}　　损失 L = ‖v_θ(x_t, t, o) − u‖²`),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, '训练时不需要解任何方程：随机抽一个 t，在噪声和真实动作之间连一条直线，让网络预测这条直线的斜率。π0 的 t 从 Beta(1.5, 1) 中采样，更偏向噪声大的一端。'))));
  ins.append(at('1-1', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    eq(`推理：从 x₁ = ε = ${eps} 出发，步长 Δt = −0.5`),
    eq(`x₀.₅ = x₁ + Δt·v = ${eps} + (−0.5) × (${eps - A}) = ${fmt(eps + .5 * (A - eps), 1)}`),
    eq(`x₀ = x₀.₅ + Δt·v = ${fmt(eps + .5 * (A - eps), 1)} + (−0.5) × (${eps - A}) = ${A}`),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, '时间从 1 走到 0，Δt 为负，所以是「减去」速度。这里假设网络预测得完全准确，两步就回到了 A。但实际网络不知道 ε 对应哪个 A：同一个 x_t 可能来自很多对 (ε, A)，它只能学到平均速度。'))));
  // 二维：两种走法（上绕 / 下绕）的混合分布，用精确的边缘速度场积分
  const MU = [[1, .8], [1, -.8]], S2 = .12 ** 2, NP = 360, r = rngV(5);
  const E0 = Array.from({ length: NP }, () => [gauss(r), gauss(r)]);
  const vel = (x, t) => {
    const s2 = (1 - t) ** 2 * S2 + t * t;
    const w = MU.map(m => Math.exp(-((x[0] - (1 - t) * m[0]) ** 2 + (x[1] - (1 - t) * m[1]) ** 2) / (2 * s2))), z = w[0] + w[1] || 1;
    let v = [0, 0];
    MU.forEach((m, k) => { for (let j = 0; j < 2; j++) { const dlt = x[j] - (1 - t) * m[j], Ee = t / s2 * dlt, Ea = m[j] + (1 - t) * S2 / s2 * dlt; v[j] += w[k] / z * (Ee - Ea); } });
    return v;
  };
  const run = K => { const out = [E0.map(p => p.slice())]; let P = E0.map(p => p.slice()); for (let k = 0; k < K; k++) { const t = 1 - k / K, dt = -1 / K; P = P.map(p => { const v = vel(p, t); return [p[0] + dt * v[0], p[1] + dt * v[1]]; }); out.push(P); } return out; };
  const S = 210, R = 2.6;
  const plot = (P, lab, col) => {
    const cv = h('canvas', { width: S * 2, height: S * 2, style: { width: S + 'px', height: S + 'px', border: '1px solid var(--line)', borderRadius: '3px', background: '#fff' } });
    const g = cv.getContext('2d'); g.scale(2, 2);
    const X = v => (v + R) / (2 * R) * S, Y = v => (R - v) / (2 * R) * S;
    g.strokeStyle = '#eee'; g.beginPath(); g.moveTo(X(0), 0); g.lineTo(X(0), S); g.moveTo(0, Y(0)); g.lineTo(S, Y(0)); g.stroke();
    MU.forEach(m => { g.strokeStyle = '#2b8a3e'; g.lineWidth = 1.2; g.beginPath(); g.arc(X(m[0]), Y(m[1]), 9, 0, 7); g.stroke(); });
    P.forEach((p, i) => { g.fillStyle = col(i); g.globalAlpha = .7; g.beginPath(); g.arc(X(p[0]), Y(p[1]), 1.6, 0, 7); g.fill(); });
    return h('div', { class: 'vstack', style: { alignItems: 'center' } }, cv, h('span', { class: 'note' }, lab));
  };
  const box = h('div');
  const draw = K => {
    const tr = run(K), fin = tr[K], col = i => fin[i][1] > 0 ? '#7a3fd6' : '#c26a12';
    const mid = tr[Math.max(1, Math.round(K / 2))];
    box.innerHTML = '';
    box.append(h('div', { class: 'calc', style: { gap: '14px', flexWrap: 'nowrap' } },
      plot(tr[0], 't = 1：噪声', col), h('span', { class: 'big-eq' }, '→'), plot(mid, K > 1 ? `t = ${fmt(1 - Math.round(K / 2) / K, 1)}` : 't = 0', col), h('span', { class: 'big-eq' }, '→'), plot(fin, `t = 0：${K} 步之后`, col),
      h('span', { class: 'note', style: { maxWidth: '250px' } }, K === 1 ? '只走 1 步：所有粒子都落到两个峰的中点 (1, 0)，和均方误差回归完全一样（第 2 章）。因为 t = 1 时网络只看到纯噪声，最优速度只能指向数据的平均值。' : `${K} 步：粒子分成两群，各自落在一个峰上（绿圈），颜色按终点分。越早的步骤决定去哪个峰，后面的步骤只做细化。`)));
  };
  const sg = seg(['1 步', '2 步', '10 步'], i => draw([1, 2, 10][i]), 2);
  ins.append(at('2-3', null, h('div', { class: 'vstack', style: { gap: '8px' } }, h('div', { class: 'calc', style: { gap: '12px' } }, sg, h('span', { class: 'note' }, '二维动作的两种走法：上绕 (1, 0.8) 与下绕 (1, −0.8)。速度场用两峰混合分布的精确解析式计算，相当于一个完美训练的网络。')), box)));
  draw(10);
  st.append(ins);
  return { step: k => { if (k >= 2) { const K = k === 2 ? 1 : 10; draw(K); sg.querySelectorAll('button').forEach((b, i) => b.classList.toggle('on', [1, 2, 10][i] === K)); } } };
};

/* 图 5.1　π0 的注意力掩码：前缀不看动作，所以 10 次积分只重算后缀 */
FIG.pi0mask = (st, fig) => {
  const T = [['图 1', 'p'], ['图 2', 'p'], ['图 3', 'p'], ['指令', 'p'], ['状态', 's'], ['a₁', 'a'], ['a₂', 'a'], ['…', 'a'], ['a₅₀', 'a']];
  const n = T.length, C = 30, blk = { p: 0, s: 1, a: 2 };
  const can = (i, j) => blk[T[j][1]] <= blk[T[i][1]];
  const g = h('div', { style: { display: 'grid', gridTemplateColumns: `52px repeat(${n}, ${C}px)`, gap: '2px' } });
  g.append(h('span'), ...T.map(t => h('span', { class: 'lbl', style: { textAlign: 'center', fontSize: '11.5px' } }, t[0])));
  const col = { p: '#5f8f62', s: '#c26a12', a: '#7a3fd6' };
  T.forEach((ti, i) => {
    const s = String(blk[ti[1]]);
    g.append(h('span', { class: 'lbl', 'data-s': s, style: { fontSize: '11.5px', textAlign: 'right', paddingRight: '4px', lineHeight: C + 'px' } }, ti[0]));
    T.forEach((tj, j) => g.append(h('div', { 'data-s': s, style: { height: C + 'px', borderRadius: '2px', background: can(i, j) ? col[ti[1]] : '#f1f1ef', opacity: can(i, j) ? .85 : 1 } })));
  });
  const nets = h('div', { class: 'vstack', style: { gap: '8px', alignItems: 'flex-start' } },
    h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, net('PaliGemma 权重', '宽 2048 · 处理前缀', { kind: 'llm', stack: true, attrs: { 'data-f': '0' } })),
    h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } }, net('动作专家权重', '宽 1024 · 处理状态和动作', { kind: 'llm', stack: true, attrs: { 'data-f': '1,2' } })),
    h('span', { class: 'note', style: { maxWidth: '300px' } }, '两套权重、同样 18 层。每一层里各自算 Q、K、V，再拼在一起做一次注意力（共享注意力），按左边的掩码决定谁能看谁。'));
  const ins = h('div', { class: 'insets' });
  const prefT = 2 * 2.0e9 * 816, vit = 2 * .4e9 * 768, suf = 2 * .3e9 * 51;
  ins.append(at('0-0', null, h('span', { class: 'note' }, '前缀（3 × 256 个图像 token + 指令）内部双向注意力，和 VLM 预训练时一样。它看不到后面的状态和动作。')));
  ins.append(at('1-1', null, h('span', { class: 'note' }, '状态 token 能看前缀和自己。把它单独成块，使它的 K、V 在积分过程中也不变。')));
  ins.append(at('2-2', null, h('span', { class: 'note' }, '50 个动作 token 能看所有内容，彼此之间也双向可见：整块动作一起去噪，而不是一个接一个生成。')));
  ins.append(at('3-3', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `前缀（含 SigLIP）≈ 2 × 2.0B × 816 + 2 × 0.4B × 768 ≈ ${fmt((prefT + vit) / 1e12, 1)} TFLOPs，只算 1 次`),
    h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `后缀 ≈ 2 × 0.3B × 51 ≈ ${fmt(suf / 1e9, 0)} GFLOPs，× 10 步 = ${fmt(suf * 10 / 1e12, 2)} TFLOPs`),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, `粗略只算矩阵乘法。有缓存时 10 步积分只占总计算的 ${pct(suf * 10 / (prefT + vit + suf * 10), 0)}；如果每一步都把前缀重算一遍，总量会变成约 ${fmt((prefT + vit + suf) * 10 / 1e12, 0)} TFLOPs。掩码设计的目的就是让「图和指令」与「动作草稿」解耦。`))));
  st.append(h('div', { class: 'calc', style: { gap: '30px', alignItems: 'flex-start', flexWrap: 'nowrap' } }, g, nets), ins);
};
