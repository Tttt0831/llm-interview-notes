/* 图 18.1　上下文预算：每一轮都在往同一个窗口里塞东西 */
FIG.ctx = (st, fig) => {
  const WIN = 8000, SYS = 1600, IMG = 258, MEM = 300, ANS = 1200, TURN = 520, KEEP = 3, SUMM = 400;
  const C = { sys: '#9aa7b4', mem: '#b48ead', img: '#c26a12', sum: '#d9b26f', his: '#5b84b1', ans: '#e5e5e2', over: '#d6336c' };
  let turns = 4, compact = false;
  const sl = h('input', { type: 'range', min: 1, max: 14, value: turns, style: { width: '260px' } });
  const box = h('div');
  const legend = (c, t) => h('span', { style: { fontSize: '12.5px', whiteSpace: 'nowrap' } }, h('span', { class: 'sw', style: { background: c } }), t);
  function draw() {
    const old = compact ? Math.max(0, turns - KEEP) : 0, live = turns - old;
    const segs = [[SYS, C.sys], [MEM, C.mem], [IMG, C.img]];
    if (old) segs.push([SUMM, C.sum]);
    segs.push([live * TURN, C.his]);
    const used = segs.reduce((a, s) => a + s[0], 0), free = WIN - used;
    const over = free < ANS;
    segs.push([Math.max(0, Math.min(ANS, free)), C.ans]);
    const total = Math.max(WIN, used + ANS);
    box.innerHTML = '';
    box.append(h('div', { class: 'vstack', style: { gap: '8px' } },
      h('div', { class: 'calc', style: { flexWrap: 'nowrap', gap: '10px' } },
        cube({ w: Math.round(620 * WIN / total), hgt: 30, d: 14, tex: texVBands(segs, WIN), dims: { w: `窗口 ${WIN.toLocaleString()} token` } }),
        over ? h('span', { style: { color: C.over, font: '600 13px var(--sans)' } }, `超出 ${(used + ANS - WIN).toLocaleString()}`) : null),
      h('div', { class: 'calc', style: { gap: '14px' } }, legend(C.sys, `system + 工具定义 ${SYS}`), legend(C.mem, `长期记忆摘要 ${MEM}`), legend(C.img, `图像 ${IMG}`),
        old ? legend(C.sum, `前 ${old} 轮的摘要 ${SUMM}`) : null, legend(C.his, `最近 ${live} 轮对话 + 工具结果 ${(live * TURN).toLocaleString()}`), legend(C.ans, `留给回答 ${ANS}`)),
      h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `${WIN.toLocaleString()} − ${SYS} − ${MEM} − ${IMG}${old ? ' − ' + SUMM : ''} − ${(live * TURN).toLocaleString()} = ${free.toLocaleString()}　${over ? '< ' : '≥ '}${ANS}（回答预留）`)));
  }
  sl.addEventListener('input', () => { turns = +sl.value; draw(); });
  const sw = h('label', { style: { fontSize: '13px' } }, h('input', { type: 'checkbox', onchange: e => { compact = e.target.checked; draw(); } }), ' 压缩：只保留最近 3 轮原文');
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '对话轮数'), sl, sw), box);
  draw();
  return {
    step: k => {
      turns = [1, 9, 9, 9][k]; compact = k >= 2; sl.value = turns; sw.querySelector('input').checked = compact; draw();
    }
  };
};

/* 图 18.2　从固定流程到状态图：同一个宠物助手，逐步加分支、并行和人工确认 */
FIG.graph = (st, fig) => {
  const N = {};
  const node = (id, nm, sub, kind, cell, s, f) => { const e = net(nm, sub, { kind, attrs: { 'data-s': s, 'data-f': f } }); e.style.gridArea = cell; e.style.justifySelf = 'center'; N[id] = e; return e; };
  const g = h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(6, 1fr)', gridTemplateRows: 'repeat(3, 64px) 30px', alignItems: 'center', position: 'relative', margin: '6px 0 4px' } },
    node('in', '用户消息', '图 + 问题', 'op', '2 / 1', '0', null),
    node('und', '理解', 'LLM：要查什么', 'llm', '2 / 2', '0', null),
    node('s1', '检索：疫苗', 'search_kb', 'emb', '2 / 3', '0', '1'),
    node('s2', '检索：预约', 'search_kb', 'emb', '1 / 3', '2', '2'),
    node('chk', '证据够吗？', 'LLM 判断', 'op', '2 / 4', '1', '1'),
    node('ans', '回答', 'LLM，带引用', 'llm', '2 / 5', '0', null),
    node('ask', '等待用户确认', '中断 · 存检查点', 'code', '3 / 5', '3', '3'),
    node('book', 'book_visit', '写操作', 'rm', '3 / 6', '3', '3'),
    node('end', '结束', '', 'op', '2 / 6', '0', null));
  st.append(g);
  const W = (a, b, o) => fig.wire(N[a], N[b], o);
  W('in', 'und', { s: '0' }); W('und', 's1', { s: '0' }); W('s1', 'chk', { s: '1' }); W('chk', 'ans', { s: '1', label: '够' });
  W('s1', 'ans', { s: '0-0' }); W('ans', 'end', { s: '0' });
  W('chk', 'und', { s: '1', from: 'b', to: 'b', label: '不够：换个查询再搜', dash: true, color: '#d6336c', ly: 58 });
  W('und', 's2', { s: '2', to: 'l' }); W('s2', 'chk', { s: '2', from: 'r', to: 't' });
  W('ans', 'ask', { s: '3', from: 'b', to: 't', label: '要预约', lx: 34, ly: 6 }); W('ask', 'book', { s: '3' }); W('book', 'end', { s: '3', from: 't', to: 'b' });
  const ins = h('div', { class: 'insets' });
  const code = s => h('pre', { class: 'json' }, s);
  ins.append(at('0-0', null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } }, code('msg  = understand(user)\ndocs = search_kb(msg.query)\nreply = answer(msg, docs)'),
    h('span', { class: 'note', style: { maxWidth: '520px' } }, '路径固定的流程（workflow）：每一步做什么由代码写死，模型只负责每个节点里的内容。能用流程解决的，就不要让模型自己决定下一步：更快、更便宜、更好调试。'))));
  ins.append(at('1-1', null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } }, code('def route(state):\n    return "answer" if state.enough else "understand"\ngraph.add_conditional_edges("check", route)'),
    h('span', { class: 'note', style: { maxWidth: '520px' } }, '加一条回边：证据不够就回到「理解」换个查询再搜。从这里开始，下一步由模型的判断决定，就是 Agent 了。要给回边设上限（最多 3 次），否则可能一直循环。'))));
  ins.append(at('2-2', null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } }, code('class State(TypedDict):\n    docs: Annotated[list, operator.add]   # 两路结果合并'),
    h('span', { class: 'note', style: { maxWidth: '520px' } }, '「什么时候打」和「能不能约」互不依赖，可以并行检索。两条分支都写 docs，需要声明合并规则（reducer），否则后写的会覆盖先写的。'))));
  ins.append(at('3-3', null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start' } }, code('answer = interrupt({"draft": visit})   # 进程可以退出\n# 用户确认后：\ngraph.invoke(Command(resume="确认"), config={"thread_id": "t1"})'),
    h('span', { class: 'note', style: { maxWidth: '520px' } }, '写操作前暂停。状态（对话、证据、草稿）按 thread_id 存进检查点，进程可以退出；用户几小时后回复，从同一个检查点恢复，而不是从头再跑一遍。'))));
  st.append(ins);
};

/* 图 19.1　写操作：超时以后，怎样不多建一张预约单 */
FIG.idem = (st, fig) => {
  const lanes = ['用户', 'Agent 运行程序', '诊所预约服务', '数据库'];
  const g = h('div', { class: 'seqd' });
  lanes.forEach((l, i) => g.append(h('div', { class: 'lane', style: { gridColumn: i + 1 } }, h('b', null, l))));
  g.append(h('div', { style: { gridColumn: '1 / 5', gridRow: 1, height: '30px' } }));
  let r = 2;
  const msg = (a, b, text, s, o = {}) => {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const e = h('div', { class: 'msg' + (a > b ? ' back' : '') + (o.lost ? ' lost' : ''), 'data-s': s, 'data-f': o.f, style: { gridColumn: `${lo + 1} / ${hi + 2}`, gridRow: r } }, h('span', { html: text }));
    e.style.setProperty('--in', (50 / (hi - lo + 1)) + '%');
    g.append(e); r++; return e;
  };
  const note = (c, text, s, o = {}) => { g.append(h('div', { class: 'snote' + (o.bad ? ' bad' : o.ok ? ' ok' : ''), 'data-s': s, 'data-f': o.f, style: { gridColumn: o.span || c + 1, gridRow: r } }, h('span', { html: text }))); r++; };
  msg(0, 1, '好，帮我约周六上午', '0');
  msg(1, 0, '草稿：12-26 周六 上午 · 德牧幼犬 · 疫苗加强针，确认吗？', '0');
  msg(0, 1, '确认', '0', { f: '0' });
  note(1, '生成幂等键 <code>K8</code>，和草稿一起存进检查点', '1', { f: '1' });
  msg(1, 2, 'POST /visits　Idempotency-Key: K8', '1');
  note(3, '写入预约单 <b>T42</b>，记录 K8 → T42', '1', { ok: 1 });
  msg(2, 1, '201 Created　T42', '2', { lost: 1, f: '2' });
  note(1, '超时：状态 = <b>UNKNOWN</b>（不是失败）', '2', { bad: 1 });
  msg(1, 2, '重试　POST /visits　Idempotency-Key: K8', '3', { f: '3' });
  note(2, '查到 K8 已处理过，直接返回原结果', '3', { ok: 1 });
  msg(2, 1, '200　T42（同一张）', '3');
  note(3, '预约单仍然只有 1 张 ✓', '3', { ok: 1 });
  note(3, '<b>如果没有幂等键</b>：重试被当成一个新请求，又写入一张 T43，用户被约了两次 ✗', '4', { bad: 1, f: '4', span: '2 / 5' });
  for (const l of g.querySelectorAll('.lane')) l.style.gridRow = `1 / ${r}`;
  st.append(g);
};

/* 图 19.2　评测：pass@k 和 pass^k */
FIG.passk = (st, fig) => {
  let p = .8;
  const sl = h('input', { type: 'range', min: .5, max: .99, step: .01, value: p, style: { width: '220px' } }), pv = h('span', { class: 'num' });
  const box = h('div');
  function draw() {
    pv.textContent = 'p = ' + fmt(p, 2);
    const n = 8, a = Array.from({ length: n }, (_, i) => 1 - (1 - p) ** (i + 1)), b = Array.from({ length: n }, (_, i) => p ** (i + 1));
    box.innerHTML = '';
    box.append(h('div', { class: 'calc', style: { gap: '24px' } },
      lineChart({ n, w: 460, h: 190, xstep: 1, xf: i => i + 1, xlabel: '尝试次数 k', rr: 14, series: [
        { y: a, lo: 0, hi: 1, color: '#2b8a3e', ticks: [0, .5, 1], tf: v => pct(v, 0), label: 'pass@k：k 次里至少成功 1 次', lx: 7, ldy: 18 },
        { y: b, lo: 0, hi: 1, color: '#8a2b1f', axis: false, label: 'pass^k：k 次全部成功', lx: 7, ldy: -6 }] }),
      h('div', { class: 'vstack', style: { maxWidth: '380px', gap: '6px' } },
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `pass@3 = 1 − (1 − ${fmt(p, 2)})³ = ${pct(a[2])}`),
        h('span', { class: 'big-eq', style: { fontSize: '13.5px' } }, `pass^3 = ${fmt(p, 2)}³ = ${pct(b[2])}`),
        h('span', { class: 'note' }, '研究「能不能做到」看 pass@k；上线的 Agent 要每次都做对，看 pass^k（τ-bench 提出）。单次成功率 80% 的 Agent，连续服务 3 个用户都不出错的概率只有约一半。'))));
  }
  sl.addEventListener('input', () => { p = +sl.value; draw(); });
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '单次成功率'), sl, pv), box);
  draw();
};
