/* 图 11.2　连续动画：采样轨迹 → 判题给奖励 → 算优势 → 梯度回传 → 更新，一轮接一轮
   策略是一棵两步的小树（先判断动物，再回答叫声），每个分叉处一组 logits 就是参数 θ。
   初始概率为示意；采样（固定种子）、奖励、优势、梯度 A·(e_a − p) 与更新都是真实计算。 */
FIG.rlLoop = (st, fig) => {
  const S1 = ['是狗', '是猫', '看不清'], S2 = [['汪', '呜', '喵'], ['喵', '汪', '呜'], ['汪', '呜', '喵']];
  const P0 = { root: [.45, .2, .35], kids: [[.7, .25, .05], [.8, .1, .1], [.35, .35, .3]] };
  const G = 4, ETA = 2, MAXR = 30, TC = ['#4f7fd9', '#c26a12', '#7a3fd6', '#0f8a8a'], GOOD = '#2b8a3e', BAD = '#c0392b';
  const PH = [['sample', 800, '① 采样轨迹'], ['reward', 320, '② 判题给奖励'], ['adv', 320, '③ 算优势'], ['back', 760, '④ 梯度回传'], ['update', 420, '⑤ 更新参数'], ['gap', 160, '']];
  let Z, rnd, round, hist, traj, phase, t0, speed = 1, playing = false, raf = 0, prevP = null;
  const reset = () => { Z = { root: P0.root.map(Math.log), kids: P0.kids.map(k => k.map(Math.log)) }; rnd = RL.rng(11); round = 0; hist = [expR()]; traj = null; phase = -1; prevP = probs(); };
  const probs = () => ({ root: RL.sm(Z.root), kids: Z.kids.map(RL.sm) });
  function expR() { const p = probs(); return p.root.reduce((a, pr, c) => a + pr * p.kids[c][S2[c].indexOf('汪')], 0); }

  /* ---------- 树的几何 ---------- */
  const NS = 'http://www.w3.org/2000/svg', W = 560, H = 312, RX = 50, RY = 156, CX = 212, LX = 384, CY = [62, 156, 250], LO = [-29, 0, 29];
  const svg = document.createElementNS(NS, 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const el = (t, a, txt, par = svg) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; par.append(e); return e; };
  const bez = (x1, y1, x2, y2) => { const mx = (x1 + x2) / 2; return t => { const u = 1 - t; return [u * u * u * x1 + 3 * u * u * t * mx + 3 * u * t * t * mx + t * t * t * x2, u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y2]; }; };
  const dPath = (x1, y1, x2, y2) => { const mx = (x1 + x2) / 2; return `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`; };
  const E1 = CY.map(y => ({ a: [RX + 24, RY], b: [CX - 30, y] })), E2 = CY.map((y, c) => LO.map(o => ({ a: [CX + 30, y], b: [LX - 18, y + o] })));
  const gEdge = el('g', {}), gTraj = el('g', {}), gNode = el('g', {}), gDot = el('g', {});
  const e1 = E1.map(e => el('path', { d: dPath(...e.a, ...e.b), fill: 'none', stroke: '#cfc9bc', 'stroke-linecap': 'round' }, null, gEdge));
  const e2 = E2.map(r => r.map(e => el('path', { d: dPath(...e.a, ...e.b), fill: 'none', stroke: '#cfc9bc', 'stroke-linecap': 'round' }, null, gEdge)));
  const lab1 = E1.map(e => { const p = bez(...e.a, ...e.b)(.62); return el('text', { x: p[0], y: p[1] - 7, 'text-anchor': 'middle', 'font-size': 11, fill: '#5b6670', style: 'font-family:var(--mono)' }, '', gNode); });
  const lab2 = E2.map(r => r.map(e => { const p = bez(...e.a, ...e.b)(.8); return el('text', { x: p[0] - 2, y: p[1] - 4, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6670', style: 'font-family:var(--mono)' }, '', gNode); }));
  const mk1 = E1.map((e, i) => el('text', { x: E1[i].b[0] - 10, y: E1[i].b[1] - 14, 'font-size': 12, 'font-weight': 700, opacity: 0 }, '', gNode));
  const mk2 = E2.map(r => r.map(e => el('text', { x: e.b[0] - 12, y: e.b[1] + 4, 'text-anchor': 'end', 'font-size': 11, 'font-weight': 700, opacity: 0 }, '', gNode)));
  el('circle', { cx: RX, cy: RY, r: 24, fill: '#eef5ee', stroke: '#5f8f62', 'stroke-width': 1.5 }, null, gNode);
  { const t = el('text', { x: RX, y: RY + 3, 'text-anchor': 'middle', 'font-size': 15, 'font-weight': 700, fill: '#1c2228' }, 'π', gNode); el('tspan', { 'font-size': 10, dy: 4 }, 'θ', t); }
  el('text', { x: RX, y: RY + 40, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#7b8590' }, '第 1 步：判断', gNode);
  el('text', { x: CX, y: 18, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#7b8590' }, '第 2 步：回答', gNode);
  const n1 = CY.map((y, c) => { const g = el('g', {}, null, gNode); el('rect', { x: CX - 30, y: y - 13, width: 60, height: 26, rx: 6, fill: '#fff', stroke: '#8a96a3', 'stroke-width': 1.3 }, null, g); el('text', { x: CX, y: y + 4.5, 'text-anchor': 'middle', 'font-size': 12.5, 'font-weight': 600 }, S1[c], g); return g; });
  const n2 = CY.map((y, c) => LO.map((o, j) => { const g = el('g', {}, null, gNode), ok = S2[c][j] === '汪';
    el('rect', { x: LX - 18, y: y + o - 10, width: 36, height: 20, rx: 4, fill: ok ? '#eef6ee' : '#fff', stroke: '#8a96a3', 'stroke-width': 1.2 }, null, g);
    el('text', { x: LX, y: y + o + 4.5, 'text-anchor': 'middle', 'font-size': 12.5, 'font-weight': 600 }, S2[c][j], g);
    const r = el('text', { x: LX + 26, y: y + o + 4.5, 'font-size': 11, fill: ok ? GOOD : '#9aa3ab', style: 'font-family:var(--mono)' }, 'r=' + (ok ? 1 : 0), g); return { g, r }; }));
  el('text', { x: LX + 26, y: 18, 'font-size': 10.5, fill: '#7b8590' }, '判题器', gNode);
  const flash = el('text', { x: W / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: BAD, opacity: 0 }, '', gNode);
  const tPath = Array.from({ length: G }, () => el('path', { fill: 'none', 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0 }, null, gTraj));
  const dots = Array.from({ length: G }, (_, i) => el('circle', { r: 5.5, fill: TC[i], stroke: '#fff', 'stroke-width': 1.5, opacity: 0 }, null, gDot));

  /* ---------- 右侧：一组轨迹、损失、曲线 ---------- */
  const chips = h('div', { class: 'calc', style: { gap: '4px' } }, ...PH.slice(0, 5).map(p => h('span', { class: 'rlc' }, p[2])));
  const rnd$ = h('span', { class: 'lbl' }), tbl = h('div', { class: 'rlt' }), curve = h('div'), note = h('div', { class: 'note', style: { fontSize: '12.5px', lineHeight: '1.55', minHeight: '40px' } });
  const btn = h('button', { class: 'lab-btn go', onclick: () => playing ? pause() : play() }, '❚❚ 暂停');
  const ctl = h('div', { class: 'calc', style: { gap: '8px' } }, btn, h('button', { class: 'lab-btn', onclick: () => { pause(); reset(); draw(); } }, '重来'),
    seg(['慢', '中', '快'], i => { speed = [.5, 1, 2][i]; }, 1));
  const prompt = h('div', { class: 'vstack', style: { alignItems: 'center', gap: '4px', width: '104px', flex: 'none' } }, img('dog512', { style: { width: '72px', height: '72px', borderRadius: '4px' } }),
    h('span', { class: 'note', style: { fontSize: '12px', textAlign: 'center', lineHeight: '1.45' } }, '「图里动物的叫声是什么？先说是什么动物，再答叫声。」'), h('span', { class: 'note', style: { fontSize: '11.5px' } }, '答「汪」得 1 分'));
  st.append(h('div', { class: 'calc', style: { gap: '10px', marginBottom: '10px', justifyContent: 'space-between' } }, ctl, chips),
    h('div', { class: 'calc', style: { gap: '14px', alignItems: 'flex-start', flexWrap: 'nowrap' } }, prompt, svg,
      h('div', { class: 'vstack', style: { gap: '6px', width: '330px', flex: 'none' } }, rnd$, tbl,
        h('span', { class: 'big-eq', style: { fontSize: '12.5px' }, html: 'L = −<sup>1</sup>⁄<sub>G</sub> Σ<sub>i</sub> A<sub>i</sub> Σ<sub>t</sub> log π<sub>θ</sub>(a<sub>t</sub> | 前缀)' }), curve)), note);

  /* ---------- 一轮的计算 ---------- */
  function sampleRound() {
    const p = probs(), T = [];
    for (let i = 0; i < G; i++) { const c = RL.pick(p.root, rnd()), j = RL.pick(p.kids[c], rnd()), r = +(S2[c][j] === '汪'); T.push({ c, j, r, lp: Math.log(p.root[c]) + Math.log(p.kids[c][j]) }); }
    const mu = T.reduce((a, x) => a + x.r, 0) / G; T.forEach(x => { x.A = x.r - mu; });
    return { T, mu, p };
  }
  function applyGrad() {
    const p = traj.p, gR = Z.root.map(() => 0), gK = Z.kids.map(k => k.map(() => 0));
    traj.T.forEach(x => { p.root.forEach((q, k) => { gR[k] += x.A * (+(k === x.c) - q) / G; }); p.kids[x.c].forEach((q, k) => { gK[x.c][k] += x.A * (+(k === x.j) - q) / G; }); });
    prevP = probs(); Z.root = Z.root.map((z, k) => z + ETA * gR[k]); Z.kids = Z.kids.map((zz, c) => zz.map((z, k) => z + ETA * gK[c][k]));
    traj.after = probs();
  }

  /* ---------- 绘制 ---------- */
  const lerp = (a, b, t) => a + (b - a) * t, ease = t => t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
  function drawTree(P) {
    E1.forEach((_, c) => { e1[c].setAttribute('stroke-width', 1.2 + 11 * P.root[c]); lab1[c].textContent = pct(P.root[c], 0); });
    E2.forEach((r, c) => r.forEach((_, j) => { e2[c][j].setAttribute('stroke-width', 1 + 8 * P.kids[c][j]); lab2[c][j].textContent = pct(P.kids[c][j], 0); }));
  }
  const offs = i => (i - (G - 1) / 2) * 3.2;
  function trajPts(x, i) { const o = offs(i); return [bez(E1[x.c].a[0], E1[x.c].a[1] + o, E1[x.c].b[0], E1[x.c].b[1] + o), bez(E2[x.c][x.j].a[0], E2[x.c][x.j].a[1] + o, E2[x.c][x.j].b[0], E2[x.c][x.j].b[1] + o)]; }
  function setTable(stage) {
    const T = traj ? traj.T : [];
    tbl.innerHTML = '';
    tbl.append(h('span', { class: 'hd' }, ''), h('span', { class: 'hd' }, '轨迹'), h('span', { class: 'hd' }, 'log π'), h('span', { class: 'hd' }, 'r'), h('span', { class: 'hd' }, 'A = r − μ'));
    for (let i = 0; i < G; i++) { const x = T[i], col = x && stage >= 2 ? (x.A > 0 ? GOOD : x.A < 0 ? BAD : '#9aa3ab') : TC[i];
      tbl.append(h('i', { style: { width: '10px', height: '10px', borderRadius: '50%', background: col, alignSelf: 'center' } }),
        h('span', null, x && stage >= 0 ? `${S1[x.c]} → ${S2[x.c][x.j]}` : '…'), h('span', { class: 'num' }, x && stage >= 0 ? fmt(x.lp, 2) : ''),
        h('span', { class: 'num', style: { fontWeight: 700, color: x && x.r ? GOOD : '' } }, x && stage >= 1 ? x.r : ''),
        h('span', { class: 'num', style: { fontWeight: 700, color: x && stage >= 2 ? col : '' } }, x && stage >= 2 ? (x.A > 0 ? '+' : '') + fmt(x.A, 2) : '')); }
    if (traj && stage >= 2) tbl.append(h('span'), h('span', { class: 'note', style: { gridColumn: '2 / -1', fontSize: '11.5px' } }, `μ = 组内平均奖励 = ${fmt(traj.mu, 2)}`));
  }
  function setCurve() {
    curve.innerHTML = '';
    curve.append(h('span', { class: 'lbl' }, `期望奖励 E[r]：${pct(hist[hist.length - 1], 1)}`),
      cPlot({ w: 320, h: 120, xr: [0, MAXR], yr: [0, 1], yt: [0, .5, 1], ytf: v => Math.round(v * 100) + '%', xt: [0, 10, 20, 30], series: [{ y: hist, c: '#8a2b1f' }], hl: [[hist[0], '起点']] }));
  }
  const NOTE = ['按当前概率逐步抽样：先在第 1 步的三个分叉里抽一个，再在它下面的三个回答里抽一个。一条轨迹的 log π 是两步 log 概率之和。',
    '判题器只看最后的回答：「汪」得 1 分，其余 0 分。奖励只在轨迹走完时才有，中间那一步「是狗 / 看不清」本身不得分。',
    '优势 = 奖励 − 这组的平均奖励。比平均好的轨迹 A > 0（绿），差的 A < 0（红），同分的 A = 0 没有梯度。',
    '损失对每一步的 logits 求导：∂(−L)/∂z = A ·(e<sub>a</sub> − p)。同一条轨迹的 A 原样传给它的每一个 token：答对了，「是狗」「看不清」这一步也一起被加分。',
    '沿梯度走一步（学习率 2）：A > 0 的分支变粗、A < 0 的变细。没被抽到的分支 logits 不动，但同一分叉下概率之和为 1，它也会被挤小。'];
  function setPhase(k) { [...chips.children].forEach((c, i) => c.classList.toggle('on', i === k)); if (k >= 0 && k < 5) note.innerHTML = NOTE[k]; }
  function draw() { rnd$.textContent = `第 ${round} 轮` + (traj && phase >= 0 ? '' : '（准备）'); drawTree(prevP); setTable(-1); setCurve(); setPhase(-1); tPath.forEach(p => p.setAttribute('opacity', 0)); dots.forEach(d => d.setAttribute('opacity', 0)); flash.setAttribute('opacity', 0); [...mk1, ...mk2.flat()].forEach(m => m.setAttribute('opacity', 0)); n2.flat().forEach(n => n.g.setAttribute('opacity', 1)); }

  function startPhase(k, now) {
    phase = k; t0 = now; setPhase(k);
    const name = PH[k][0];
    if (name === 'sample') { traj = sampleRound(); round++; rnd$.textContent = `第 ${round} 轮`; traj.shown = 0; setTable(-1); tPath.forEach((p, i) => { const x = traj.T[i], o = offs(i);
        p.setAttribute('d', dPath(E1[x.c].a[0], E1[x.c].a[1] + o, E1[x.c].b[0], E1[x.c].b[1] + o) + ' ' + dPath(E2[x.c][x.j].a[0], E2[x.c][x.j].a[1] + o, E2[x.c][x.j].b[0], E2[x.c][x.j].b[1] + o).replace('M', 'L'));
        p.setAttribute('stroke', TC[i]); p.setAttribute('opacity', 0); }); flash.setAttribute('opacity', 0); [...mk1, ...mk2.flat()].forEach(m => m.setAttribute('opacity', 0)); }
    if (name === 'reward') setTable(1);
    if (name === 'adv') { setTable(2); traj.T.forEach((x, i) => tPath[i].setAttribute('stroke', x.A > 0 ? GOOD : x.A < 0 ? BAD : '#b5b5b5'));
      if (traj.T.every(x => x.A === 0)) { flash.textContent = `整组 ${traj.T[0].r ? '全对' : '全错'}：A 全为 0，这一轮没有梯度`; flash.setAttribute('fill', '#7b8590'); flash.setAttribute('opacity', 1); } }
    if (name === 'update') { applyGrad();
      const A = prevP, B = traj.after;
      E1.forEach((_, c) => { const d = B.root[c] - A.root[c]; mk1[c].textContent = Math.abs(d) > .004 ? (d > 0 ? '▲' : '▼') : ''; mk1[c].setAttribute('fill', d > 0 ? GOOD : BAD); });
      E2.forEach((r, c) => r.forEach((_, j) => { const d = B.kids[c][j] - A.kids[c][j]; mk2[c][j].textContent = Math.abs(d) > .004 ? (d > 0 ? '▲' : '▼') : ''; mk2[c][j].setAttribute('fill', d > 0 ? GOOD : BAD); })); }
    if (name === 'gap') { hist.push(expR()); setCurve(); prevP = traj.after; }
  }
  function frame(now) {
    if (!playing) return;
    if (phase < 0) startPhase(0, now);
    let t = (now - t0) * speed / PH[phase][1];
    if (t >= 1) { if (phase === PH.length - 1) { if (round >= MAXR) { pause(true); return; } startPhase(0, now); } else startPhase(phase + 1, now); t = 0; }
    const name = PH[phase][0];
    if (name === 'sample' && t > .97 && !traj.shown) { traj.shown = 1; setTable(0); }
    if (name === 'sample') traj.T.forEach((x, i) => { const tt = Math.max(0, Math.min(1, (t * 1.25 - i * .08))), [b1, b2] = trajPts(x, i), q = tt < .5 ? b1(ease(tt * 2)) : b2(ease(tt * 2 - 1));
      dots[i].setAttribute('cx', q[0]); dots[i].setAttribute('cy', q[1]); dots[i].setAttribute('fill', TC[i]); dots[i].setAttribute('opacity', 1);
      tPath[i].setAttribute('opacity', .7); tPath[i].setAttribute('stroke-dasharray', `${tt * 400} 999`); });
    if (name === 'reward') traj.T.forEach((x, i) => { const n = n2[x.c][x.j]; n.r.setAttribute('font-weight', 700); n.g.setAttribute('opacity', .55 + .45 * Math.abs(Math.sin(t * Math.PI * 2))); });
    if (name === 'adv') { n2.flat().forEach(n => { n.g.setAttribute('opacity', 1); n.r.setAttribute('font-weight', 400); }); traj.T.forEach((x, i) => dots[i].setAttribute('fill', x.A > 0 ? GOOD : x.A < 0 ? BAD : '#b5b5b5')); }
    if (name === 'back') traj.T.forEach((x, i) => { const [b1, b2] = trajPts(x, i), tt = Math.max(0, Math.min(1, t * 1.2 - i * .05)), q = tt < .5 ? b2(1 - ease(tt * 2)) : b1(1 - ease(tt * 2 - 1));
      dots[i].setAttribute('cx', q[0]); dots[i].setAttribute('cy', q[1]); dots[i].setAttribute('opacity', x.A === 0 ? .25 : 1); dots[i].setAttribute('r', 5.5 + 2 * Math.sin(tt * Math.PI)); });
    if (name === 'update') { const u = ease(t), A = prevP, B = traj.after, mix = { root: A.root.map((v, k) => lerp(v, B.root[k], u)), kids: A.kids.map((r, c) => r.map((v, k) => lerp(v, B.kids[c][k], u))) };
      drawTree(mix); [...mk1, ...mk2.flat()].forEach(m => m.setAttribute('opacity', Math.sin(u * Math.PI) * .9 + .1)); dots.forEach(d => d.setAttribute('opacity', 1 - u)); tPath.forEach(p => p.setAttribute('opacity', .7 * (1 - u))); }
    raf = requestAnimationFrame(frame);
  }
  function play() { if (round >= MAXR) { reset(); draw(); } playing = true; btn.textContent = '❚❚ 暂停'; if (phase >= 0) t0 = performance.now() - (t0pause || 0); raf = requestAnimationFrame(frame); }
  let t0pause = 0;
  function pause(done) { if (playing && phase >= 0) t0pause = performance.now() - t0; playing = false; cancelAnimationFrame(raf); btn.textContent = done ? '↻ 再来一遍' : '▶ 继续'; if (done) note.innerHTML = `训练 ${MAXR} 轮：期望奖励从 ${pct(hist[0], 1)} 升到 ${pct(hist[hist.length - 1], 1)}。「是狗」和「是狗 → 汪」两条分支一起变粗：奖励只在最后给，却通过同一个优势把功劳分给了路径上的每一步。`; }
  reset(); draw(); note.innerHTML = '图进入视野后自动开始：每一轮依次是采样、判题、算优势、梯度回传、更新。';
  new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !playing && round < MAXR && !st.dataset.userPaused) play(); else if (!e.isIntersecting && playing) pause(); }), { threshold: .35 }).observe(st);
  btn.addEventListener('click', () => { st.dataset.userPaused = playing ? '' : '1'; });
};
