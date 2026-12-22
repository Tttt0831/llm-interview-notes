/* ===== VLA 讲义：公共场景与工具 =====
   贯穿任务：「把蓝杯放到杯垫上」。桌面俯视图在浏览器里画出（单位 cm），
   所有轨迹、量化、流匹配积分都在浏览器里实时计算。 */
const VS = { W: 60, H: 40, cup: [18, 24], pad: [46, 14], start: [8, 8], ob: [26, 13, 8, 14] };   // ob: 障碍 [x, y, w, h]
function scene(px, o = {}) {
  const H = Math.round(px * VS.H / VS.W), s = px / VS.W;
  const cv = h('canvas', { width: px * 2, height: H * 2, style: { width: px + 'px', height: H + 'px', borderRadius: '4px', display: 'block' } });
  const g = cv.getContext('2d'); g.scale(2 * s, 2 * s);
  g.fillStyle = '#efe7d6'; g.fillRect(0, 0, VS.W, VS.H);
  g.strokeStyle = '#e2d7c0'; g.lineWidth = .15; for (let x = 5; x < VS.W; x += 5) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, VS.H); g.stroke(); } for (let y = 5; y < VS.H; y += 5) { g.beginPath(); g.moveTo(0, y); g.lineTo(VS.W, y); g.stroke(); }
  const circ = (c, r, f, st) => { g.beginPath(); g.arc(c[0], c[1], r, 0, 7); g.fillStyle = f; g.fill(); if (st) { g.strokeStyle = st; g.lineWidth = .5; g.stroke(); } };
  const pad = o.pad || VS.pad;
  circ(pad, 5.5, '#c9b38a', '#a8915f');
  if (o.obstacle) { g.fillStyle = '#8a8f96'; g.fillRect(...VS.ob); }
  const cup = o.cup || VS.cup; circ(cup, 3.6, '#2f62c8', '#1d3f8a'); circ(cup, 2.6, '#6d97e6');
  for (const t of o.trajs || []) {
    g.strokeStyle = t.c || '#d6336c'; g.lineWidth = t.w || .55; g.setLineDash(t.dash ? [1, .8] : []); g.globalAlpha = t.a ?? 1;
    g.beginPath(); t.p.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    if (t.dots) for (const [x, y] of t.p) circ([x, y], t.dots, t.c || '#d6336c');
    g.globalAlpha = 1; g.setLineDash([]);
  }
  for (const p of o.pts || []) circ([p[0], p[1]], p[2] || .5, p[3] || '#d6336c');
  const gr = o.grip || VS.start;
  g.fillStyle = '#3a3f45'; g.fillRect(gr[0] - 2.4, gr[1] - .6, 1.1, 3); g.fillRect(gr[0] + 1.3, gr[1] - .6, 1.1, 3); g.fillRect(gr[0] - 2.4, gr[1] - 1.4, 4.8, .9);
  if (o.label !== false) { g.fillStyle = '#5b6670'; g.font = '2px sans-serif'; g.fillText('蓝杯', cup[0] - 2, cup[1] + 6.2); g.fillText('杯垫', pad[0] - 2, pad[1] + 8); }
  return cv;
}
// 平滑的示范轨迹：起点 → 杯子（抓取）→ 杯垫，返回 [H, 2]
function demoTraj(H = 50) {
  const P = [VS.start, [VS.cup[0], VS.cup[1] - 1], VS.pad], out = [];
  for (let i = 0; i < H; i++) {
    const u = i / (H - 1), k = u < .45 ? 0 : 1, v = k ? (u - .45) / .55 : u / .45, e = v * v * (3 - 2 * v);
    out.push([P[k][0] + (P[k + 1][0] - P[k][0]) * e, P[k][1] + (P[k + 1][1] - P[k][1]) * e]);
  }
  return out;
}
const gauss = r => { let u = 0, v = 0; while (!u) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
function rngV(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

/* 图 1.1　π0 的一次推理：三路相机 + 指令 + 本体状态 → 50 步动作块 */
FIG.vlaFlow = (st, fig) => {
  const H = 50, D = 32, traj = demoTraj(H), r = rngV(3);
  // 归一化后的目标动作块（前 2 维是末端 x、y 的增量，第 7 维是夹爪，其余为填充的 0）
  const A = new Float32Array(H * D);
  for (let i = 0; i < H; i++) {
    const p = traj[i], q = traj[Math.max(0, i - 1)];
    A[i * D] = Math.max(-1, Math.min(1, (p[0] - q[0]) / .9)); A[i * D + 1] = Math.max(-1, Math.min(1, (p[1] - q[1]) / .9)); A[i * D + 2] = Math.sin(i / H * Math.PI) * .6;
    A[i * D + 6] = i < 22 ? 1 : -1; for (let j = 3; j < 6; j++) A[i * D + j] = Math.sin(i / 7 + j) * .15;
  }
  const E = Float32Array.from({ length: H * D }, () => gauss(r));
  const mix = t => A.map((a, i) => t * E[i] + (1 - t) * a);       // openpi：x_t = t·ε + (1−t)·A
  const tex = m => texURL(m, H, D, { scale: 1.6 });
  const cams = h('div', { class: 'vstack', style: { gap: '3px' } }, scene(92, { label: false }), h('div', { class: 'cflow', style: { gap: '3px' } }, scene(44, { label: false }), scene(44, { label: false })));
  const rowA = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0' } },
    h('div', { class: 'citem', 'data-f': '0' }, h('div', { class: 'cn' }, '3 路相机'), cams, h('div', { class: 'cnote' }, '各 224×224')),
    link('SigLIP', '400M · 14 像素切块', { kind: 'enc', stack: true }),
    cubeItem('图像 token', { w: 46, hgt: 66, d: 12, fill: '#c9d9ef', dims: { h: '768', w: '2048' } }, '3 × 256', { 'data-s': '1', 'data-f': '1' }),
    h('div', { class: 'citem', 'data-s': '1' }, h('div', { class: 'cn' }, '+ 指令'), h('span', { class: 'tok', style: { fontSize: '13px' } }, '把蓝杯放到杯垫上'), h('div', { class: 'cnote' }, '≤ 48 个 token')),
    at('1', null, link('PaliGemma', 'Gemma 2B · 18 层', { kind: 'llm', stack: true, attrs: { 'data-f': '1' } })),
    cubeItem('前缀 K/V 缓存', { w: 50, hgt: 66, d: 18, fill: '#d6e4d6', dims: { h: '816', d: '18 层' } }, '只算一次', { 'data-s': '1', 'data-f': '3' }));
  const rowB = h('div', { class: 'cflow', style: { flexWrap: 'nowrap', gap: '0', marginTop: '8px' } },
    h('div', { class: 'citem', 'data-s': '2', 'data-f': '2' }, h('div', { class: 'cn', html: '噪声 x<sub>1</sub> ~ N(0, I)' }), cube({ w: 44, hgt: 70, d: 10, tex: tex(E), dims: { h: '50', w: '32' } })),
    at('2', null, link('+ 时间 t', 'MLP 混入每一行', { kind: 'mlp' })),
    at('3', null, link('动作专家', '300M · 宽 1024', { kind: 'llm', stack: true, attrs: { 'data-f': '3' } })),
    h('div', { class: 'citem', 'data-s': '3', 'data-f': '3' }, h('div', { class: 'cn' }, '速度 v'), cube({ w: 44, hgt: 70, d: 10, tex: tex(E.map((e, i) => e - A[i])), dims: { h: '50', w: '32' } })),
    at('4', null, link('x ← x − 0.1·v', '× 10 步', { kind: 'op', attrs: { 'data-f': '4' } })),
    h('div', { class: 'citem', 'data-s': '4', 'data-f': '4' }, h('div', { class: 'cn', html: '动作块 x<sub>0</sub>' }), cube({ w: 44, hgt: 70, d: 10, tex: tex(A), dims: { h: '50', w: '32' } }), h('div', { class: 'cnote' }, '前 7 维有效 · 其余补零')),
    at('5', null, link('反归一化', '执行前 25 步', { kind: 'op' })),
    h('div', { class: 'citem', 'data-s': '5' }, h('div', { class: 'cn' }, '机械臂'), scene(96, { label: false, trajs: [{ p: traj.slice(0, 25), dots: .45 }, { p: traj.slice(24), dash: 1, a: .6 }], grip: traj[24] })));
  const ins = h('div', { class: 'insets' });
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '20px' } }, scene(260, { trajs: [] }),
    h('div', { class: 'vstack', style: { maxWidth: '520px', gap: '6px' } },
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' }, html: 'o<sub>t</sub> = ( 3 张图像, 指令, 本体状态 q<sub>t</sub> )' }),
      h('span', { class: 'note' }, '本体状态是关节角和夹爪开合等读数，各机器人维度不同，统一补零到 32 维。动作也一样：这里前 2 维是末端在桌面上的位移，第 7 维是夹爪，其余为 0。')))));
  ins.append(at('1-1', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, '前缀 = 768 个图像 token + 最多 48 个文字 token，送进 PaliGemma（就是一个 VLM，结构与主线第二部分相同）。前缀只读前缀，不读后面的动作，所以每层的 K、V 可以算一次后缓存。')));
  ins.append(at('2-2', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, '动作块从纯噪声开始：50 行（未来 50 个控制步）× 32 维。流匹配的时间 t 从 1（噪声）走到 0（动作），每一行都混入同一个 t 的嵌入。这里沿用 openpi 代码的约定。')));
  {
    const sl = h('input', { type: 'range', min: 0, max: 10, value: 10, style: { width: '240px' } }), lab = h('span', { class: 'num' }), pic = h('div');
    const upd = () => { const k = +sl.value, t = k / 10; lab.textContent = `t = ${fmt(t, 1)}（第 ${10 - k} 步之后）`; pic.innerHTML = ''; pic.append(cube({ w: 90, hgt: 120, d: 12, tex: tex(mix(t)), dims: { h: '50', w: '32' } })); };
    sl.addEventListener('input', upd); upd();
    ins.append(at('3-4', null, h('div', { class: 'calc', style: { gap: '24px' } }, h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '拖动看积分过程中的动作块'), sl, lab), pic,
      h('span', { class: 'note', style: { maxWidth: '460px' } }, '每一步：动作专家读前缀缓存和当前的 x，输出同形状的速度 v，再沿 −v 走 0.1。10 步后噪声变成平滑的动作块。这里假设网络已经学好，所以 v 正好等于 ε − A，中间状态是噪声和动作的线性混合。'))));
  }
  ins.append(at('5-5', null, h('div', { class: 'vstack', style: { gap: '6px' } },
    h('span', { class: 'big-eq', style: { fontSize: '13.5px' }, html: '训练时用分位数归一化：x̂ = 2(x − q<sub>1%</sub>)/(q<sub>99%</sub> − q<sub>1%</sub>) − 1　→　部署时反过来：x = (x̂ + 1)(q<sub>99%</sub> − q<sub>1%</sub>)/2 + q<sub>1%</sub>' }),
    h('span', { class: 'note', style: { maxWidth: '900px' } }, '只执行前一段（这里 25 步）就重新观测、重新推理：动作块让动作连贯，执行一部分再重规划保证反馈及时（第 2 章）。'))));
  st.append(h('div', { class: 'vstack', style: { gap: '4px' } }, rowA, rowB), ins);
};

/* 图 2.1　示范有两种走法：回归取平均会撞上障碍，生成式策略只选一种 */
FIG.bimodal = (st, fig) => {
  const r = rngV(11), N = 10, T = 30;
  const base = [[8, 20], [52, 20]];
  const mk = (side, j) => { const off = gauss(r) * 1.2, amp = 11 + gauss(r) * 1.5; return Array.from({ length: T }, (_, i) => { const u = i / (T - 1); return [base[0][0] + (base[1][0] - base[0][0]) * u, 20 + off * Math.sin(Math.PI * u) + side * amp * Math.sin(Math.PI * u)]; }); };
  const demos = Array.from({ length: N }, (_, j) => mk(j % 2 ? 1 : -1, j));
  const mean = Array.from({ length: T }, (_, i) => [demos.reduce((a, d) => a + d[i][0], 0) / N, demos.reduce((a, d) => a + d[i][1], 0) / N]);
  const sc = o => scene(300, Object.assign({ obstacle: true, cup: base[0], pad: base[1], grip: [base[0][0], 15], label: false }, o));
  const ins = h('div', { class: 'insets' });
  st.append(h('div', { class: 'calc', style: { gap: '22px', alignItems: 'flex-start' } },
    h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '10 条示范：一半从上面绕，一半从下面绕'), sc({ trajs: demos.map((d, j) => ({ p: d, c: j % 2 ? '#2b8a3e' : '#7a3fd6', a: .7, w: .4 })) })),
    at('1', null, h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '均方误差回归：学到条件均值'), sc({ trajs: [...demos.map(d => ({ p: d, c: '#bbb', a: .5, w: .3 })), { p: mean, c: '#d6336c', w: .8 }] }))),
    at('2', null, h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '生成式策略：每次采样落在一种走法上'), sc({ trajs: [...demos.map(d => ({ p: d, c: '#bbb', a: .5, w: .3 })), { p: demos[2], c: '#d6336c', w: .8 }, { p: demos[5], c: '#d6336c', w: .8, dash: 1 }] })))));
  st.append(ins);
  ins.append(at('1-1', null, h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `MSE 的最优解是 E[a | o]：中点处上下两类的平均 y = ${fmt(mean[T >> 1][1], 1)} cm，正好穿过障碍（y 从 13 到 27）`)));
  ins.append(at('2-2', null, h('span', { class: 'note', style: { maxWidth: '900px' } }, '扩散或流匹配学的是整个分布 p(a | o)，采样时先抽噪声，再一步步去噪，结果落在某一个峰上。动作块把一整段一起生成，同一块里不会出现前半段从上面绕、后半段从下面绕。')));
};

/* 图 2.2　动作块的执行：预测 H 步，执行 k 步，再重新看 */
FIG.chunkExec = (st, fig) => {
  const H = 8, CW = 34, steps = 16;
  const g = h('div', { style: { position: 'relative', height: '170px', width: (steps + 2) * CW + 'px', margin: '8px 0' } });
  const box = (row, c0, n, col, lab, s, exec) => {
    const e = h('div', { 'data-s': s, style: { position: 'absolute', left: c0 * CW + 70 + 'px', top: row * 34 + 'px', width: n * CW - 2 + 'px', height: '26px', display: 'flex' } });
    for (let i = 0; i < n; i++) e.append(h('div', { style: { flex: 1, margin: '0 1px', borderRadius: '2px', background: i < exec ? col : '#fff', border: `1.5px solid ${col}`, font: '11px var(--mono)', color: i < exec ? '#fff' : col, display: 'grid', placeItems: 'center' } }, `a${c0 + i}`));
    g.append(h('span', { 'data-s': s, class: 'lbl', style: { position: 'absolute', left: 0, top: row * 34 + 5 + 'px' } }, lab), e);
  };
  box(0, 0, H, '#5b84b1', '第 1 次推理', '0', 4);
  box(1, 4, H, '#2b8a3e', '第 2 次推理', '1', 4);
  box(2, 8, H, '#c26a12', '第 3 次推理', '1', 4);
  const axis = h('div', { style: { position: 'absolute', left: '70px', top: '112px', width: steps * CW + 'px', borderTop: '1.5px solid #9aa3ab' } });
  g.append(axis);
  for (let i = 0; i <= steps; i += 2) g.append(h('span', { class: 'num', style: { position: 'absolute', left: 70 + i * CW - 4 + 'px', top: '116px', fontSize: '11px', color: 'var(--dim)' } }, i));
  g.append(h('span', { class: 'note', style: { position: 'absolute', left: '70px', top: '134px' } }, '控制步（实心 = 实际执行，空心 = 预测了但被新一块替换）'));
  const ens = h('div', { 'data-s': '2', class: 'calc', style: { gap: '18px' } });
  {
    const m = .1, w = Array.from({ length: 4 }, (_, i) => Math.exp(-m * i)), z = w.reduce((a, b) => a + b);
    ens.append(h('span', { class: 'big-eq', style: { fontSize: '13.5px' }, html: `ACT 时间集成：同一时刻有 4 块都预测了它，按 w<sub>i</sub> = exp(−${m}·i) 加权，i = 0 是最早的那块` }),
      h('span', { class: 'num' }, w.map(x => fmt(x / z, 3)).join(' / ')));
  }
  st.append(g, ens);
};
