/* ===== 第 17、18 章补充：文本块怎么切、上下文换页 ===== */

/* 图 17.2　同一份两页的诊所手册，六种切法。
   相似度是本机 bge-small-zh-v1.5 的真实计算（extract/chunk_rag.py）；英文版正文保留中文原文，下面附译文。 */
FIG.chunk = (st, fig) => {
  const C = ND('chunk'), EN = (window.__SITE__ || {}).lang === 'en';
  const zh = o => o.t_zh || o.t;
  const ANS = C.queries.map(q => q.ans_zh || q.ans);
  const NAMES = { fixed: `固定长度 ${C.size}`, overlap: `固定 ${C.size} + 重叠 ${C.over}`, recursive: '递归分隔符', section: '按标题',
    section_path: '按标题 + 标题路径', semantic: '语义切分', small2big: '小块检索、大块返回' };
  const STEP = [null, 'fixed', 'overlap', 'recursive', 'section', 'section_path', 'semantic', 'small2big', 'table'];
  let qi = 0, k = 0;
  const box = h('div');
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '查询'),
    seg(C.queries.map(q => q.q), i => { qi = i; draw(); }),
    h('span', { class: 'note' }, '相似度：bge-small-zh-v1.5，查询前加检索指令；粉框是第 1 名')), box);

  // 文本里标出答案：完整出现画底色，只出现半截（被切开）画虚线
  function marked(s, ans) {
    const out = h('span');
    const show = t => t.replace(/\n+/g, ' ↵ ');
    const i = s.indexOf(ans);
    if (i >= 0) { out.append(show(s.slice(0, i)), h('mark', { class: 'ck-ans' }, ans), show(s.slice(i + ans.length))); return out; }
    for (let n = ans.length - 1; n >= 2; n--) {
      if (s.endsWith(ans.slice(0, n))) { out.append(show(s.slice(0, s.length - n)), h('mark', { class: 'ck-ans cut' }, ans.slice(0, n) + ' ✂')); return out; }
      if (s.startsWith(ans.slice(ans.length - n))) { out.append(h('mark', { class: 'ck-ans cut' }, '✂ ' + ans.slice(ans.length - n)), show(s.slice(n))); return out; }
    }
    out.append(show(s));
    return out;
  }
  const rankOf = (sims, i) => 1 + sims.filter(x => x > sims[i]).length;
  function card(c, i, sim, top, o = {}) {
    const t = zh(c), has = t.includes(ANS[qi]);
    return h('div', { class: 'ck-card' + (top ? ' win' : '') + (o.dim ? ' dim' : '') },
      h('div', { class: 'ck-hd' }, h('b', null, `#${i + 1}`), h('span', null, `${c.n} token`),
        sim != null ? h('span', { class: 'ck-bar' }, h('i', { style: { width: Math.max(2, (sim - .25) / .5 * 100) + '%' } })) : null,
        sim != null ? h('span', { class: 'num' }, fmt(sim, 3)) : null,
        o.rank ? h('span', { class: 'ck-rk' }, `第 ${o.rank} 名`) : null,
        has ? h('span', { class: 'ck-ok' }, '含完整答案') : null),
      h('div', { class: 'ck-t' }, o.pre ? h('span', { class: 'ck-pre' }, o.pre) : null, marked(t, ANS[qi])),
      EN && c.t_zh ? h('div', { class: 'ck-gl' }, c.t) : null);
  }
  function stats(key) {
    const S = C.strategies[key], sims = S.sim[qi], top = sims.indexOf(Math.max(...sims));
    const good = S.chunks.map((c, i) => zh(c).includes(ANS[qi]) ? i : -1).filter(i => i >= 0);
    const best = good.length ? good.reduce((a, i) => sims[i] > sims[a] ? i : a, good[0]) : -1;
    const avg = S.chunks.reduce((a, c) => a + c.n, 0) / S.chunks.length;
    return { S, sims, top, best, avg, hit: good.includes(top) };
  }
  function strategy(key) {
    const { S, sims, top, best, avg, hit } = stats(key);
    const sum = h('div', { class: 'ck-sum' + (hit ? ' ok' : ' no') },
      h('b', null, NAMES[key]), h('span', null, `共 ${S.chunks.length} 块 · 平均 ${fmt(avg, 0)} token`),
      h('span', null, `第 1 名：#${top + 1}（${fmt(sims[top], 3)}）`),
      h('span', null, best < 0 ? '没有一块含完整答案' : hit ? '第 1 名就含完整答案 ✓' : `含完整答案的 #${best + 1} 只排第 ${rankOf(sims, best)} 名 ✗`));
    const cards = h('div', { class: 'ck-cards' }, ...S.chunks.map((c, i) => card(c, i, sims[i], i === top, { pre: S.prefix ? S.prefix[i] : null, rank: i === top ? 1 : null })));
    return h('div', { class: 'vstack', style: { gap: '8px' } }, sum, cards);
  }
  function pages() {
    const P = C.pages.map(p => zh(p)), H = C.header;
    const pageEl = (txt, n) => {
      const lines = txt.split('\n');
      return h('div', { class: 'ck-page' }, ...lines.map((ln, j) => {
        const junk = ln === H || /^第 \d 页 \/ 共 2 页$/.test(ln);
        const brk = n === 0 && j === lines.length - 2, cont = n === 1 && j === 1;
        return h('div', { class: junk ? 'ck-junk' : '' }, brk || cont ? marked(ln, ANS[0]) : (ln || ' '));
      }));
    };
    const rc = C.raw_chunks, cut = rc.map((c, i) => /3 到\s*$|第 1 页|客户手册\n 4 周/.test(c.t) ? i : -1).filter(i => i >= 0);
    const junkify = t => {
      const out = h('span');
      t.split(/(安心宠物医院 · 客户手册|安心宠物医院 ·|客户手册|第 \d 页 \/ 共 2 页)/).forEach((p, j) => out.append(j % 2 ? h('s', { class: 'ck-junk' }, p) : marked(p, ANS[0])));
      return out;
    };
    const rules = [
      ['页眉页脚', '每一页同一位置重复出现的行（「安心宠物医院 · 客户手册」「第 n 页」）直接删掉，页码改记进元数据'],
      ['跨页段落', '上一页最后一行没有句末标点（。！？），就和下一页第一行接起来：「3 到」+「4 周」'],
      ['记录来源', '每一块带上 {页码: 1–2, 小节: 二、接种间隔}，回答时可以引用「手册第 1–2 页」'],
    ];
    return h('div', { class: 'vstack', style: { gap: '10px' } },
      h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '14px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, 'PDF 第 1 页（逐页抽取的原样文字）'), pageEl(P[0], 0)),
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '第 2 页'), pageEl(P[1], 1))),
      h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '14px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '6px', flex: '1 1 0', minWidth: 0 } },
          h('span', { class: 'lbl' }, `直接拼接后按 ${C.size} 字切：答案「3 到 4 周」不在任何一块里`),
          ...cut.map(i => h('div', { class: 'ck-card dim' }, h('div', { class: 'ck-hd' }, h('b', null, `#${i + 1}`), h('span', null, `共 ${rc.length} 块中的第 ${i + 1} 块`)),
            h('div', { class: 'ck-t' }, junkify(rc[i].t))))),
        h('div', { class: 'vstack', style: { gap: '6px', flex: '1 1 0', minWidth: 0 } },
          h('span', { class: 'lbl' }, '切块之前先清洗'),
          ...rules.map(([a, b]) => h('div', { class: 'ck-rule' }, h('b', null, a), h('span', null, b))),
          h('div', { class: 'ck-card win' }, h('div', { class: 'ck-t' }, marked(C.sents[2].t_zh || C.sents[2].t, ANS[0])),
            EN ? h('div', { class: 'ck-gl' }, C.sents[2].t) : null))));
  }
  function semantic() {
    const A = C.adj, thr = C.thr, S = C.sents;
    const secStart = S.map((s, i) => i > 0 && (s.sec_zh || s.sec) !== (S[i - 1].sec_zh || S[i - 1].sec));
    const bars = h('div', { class: 'ck-adj' }, ...A.map((v, i) => {
      const cutHere = v < thr;
      return h('div', { class: 'ck-ab' + (cutHere ? ' cut' : '') + (secStart[i + 1] ? ' sec' : ''), title: `句 ${i + 1} ↔ 句 ${i + 2}：${fmt(v, 3)}` },
        h('span', { class: 'num' }, fmt(v, 2)), h('i', { style: { height: Math.max(4, (v - .4) / .4 * 90) + 'px' } }),
        h('span', null, `${i + 1}|${i + 2}`), h('em', null, secStart[i + 1] ? '换节' : cutHere ? '切' : ''));
    }));
    return h('div', { class: 'vstack', style: { gap: '10px' } },
      h('div', { class: 'calc', style: { alignItems: 'flex-end', gap: '20px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, `相邻两句的余弦相似度（10 句话，阈值取第 35 百分位 = ${fmt(thr, 3)}）`), bars),
        h('div', { class: 'note', style: { maxWidth: '420px' } }, '红柱低于阈值，在这里切开；带「换节」的是原文的小节边界。三个小节边界（一|二、二|三、三|四）上相似度都很高，反而第四节内部「观察 30 分钟 | 不要洗澡 | 出现肿胀」被切成三块。')),
      strategy('semantic'));
  }
  function small2big() {
    const B = C.small2big, sims = B.sim[qi], top = sims.indexOf(Math.max(...sims)), par = B.parent[top];
    const order = sims.map((s, i) => i).sort((a, b) => sims[b] - sims[a]);
    const list = h('div', { class: 'vstack', style: { gap: '3px' } }, ...C.sents.map((s, i) => h('div', { class: 'ck-sent' + (i === top ? ' win' : '') },
      h('span', { class: 'num' }, fmt(sims[i], 3)), h('span', { class: 'ck-bar' }, h('i', { style: { width: Math.max(2, (sims[i] - .25) / .5 * 100) + '%' } })),
      h('span', { class: 'ck-st' }, marked(zh(s), ANS[qi])))));
    const sec = C.strategies.section.chunks[par];
    return h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '16px', flexWrap: 'nowrap' } },
      h('div', { class: 'vstack', style: { gap: '6px' } }, h('span', { class: 'lbl' }, '索引：10 个句子，编码时前面加上「标题 > 小节 >」'), list,
        h('span', { class: 'note', style: { maxWidth: '520px' } }, `第 1 名 ${fmt(sims[order[0]], 3)}，第 2 名 ${fmt(sims[order[1]], 3)}，只差 ${fmt(sims[order[0]] - sims[order[1]], 3)}。句子太短，向量里几乎只剩标题路径的信息，所以要配合重排（本章表格里的「重排」一行）。`)),
      car(),
      h('div', { class: 'vstack', style: { gap: '6px', maxWidth: '420px' } }, h('span', { class: 'lbl' }, '返回给模型：命中句子所在的整节'),
        card(sec, par, null, true), h('span', { class: 'note' }, '检索用小块，定位准；放进上下文用大块，前后条件齐全。父子关系在建库时记下。')));
  }
  function table() {
    const keys = ['fixed', 'overlap', 'recursive', 'section', 'section_path', 'semantic'];
    const hdr = h('tr', null, h('th', null, '切法'), h('th', null, '块数'), h('th', null, '平均 token'), ...C.queries.map(q => h('th', null, q.q)));
    const cellFor = (key, j) => { const save = qi; qi = j; const s = stats(key); qi = save; return h('td', { class: 'num', style: { color: s.hit ? '#2b8a3e' : '#c0392b' } }, `${s.hit ? '✓' : '✗'} ${fmt(s.sims[s.top], 3)}`); };
    const rows = keys.map(key => { const s = stats(key); return h('tr', null, h('td', null, NAMES[key]), h('td', { class: 'num' }, s.S.chunks.length), h('td', { class: 'num' }, fmt(s.avg, 0)), ...C.queries.map((_, j) => cellFor(key, j))); });
    const B = C.small2big, s2b = C.queries.map((_, j) => { const s = B.sim[j], t = s.indexOf(Math.max(...s)); return [zh(C.strategies.section.chunks[B.parent[t]]).includes(ANS[j]), s[t]]; });
    rows.push(h('tr', null, h('td', null, NAMES.small2big), h('td', { class: 'num' }, `${C.sents.length} → 5`), h('td', { class: 'num' }, '—'),
      ...s2b.map(([ok, v]) => h('td', { class: 'num', style: { color: ok ? '#2b8a3e' : '#c0392b' } }, `${ok ? '✓' : '✗'} ${fmt(v, 3)}`))));
    return h('div', { class: 'vstack', style: { gap: '8px' } }, h('table', { class: 't compact', style: { margin: 0 } }, hdr, ...rows),
      h('span', { class: 'note', style: { maxWidth: '900px' } }, '✓ 表示第 1 名含完整答案，数字是第 1 名的相似度。第一个查询最难：答案句「首针之后每隔 3 到 4 周加强一针」里没有「幼犬」「疫苗」「第二针」，它的意思靠小节标题撑着。'));
  }
  function draw() {
    box.innerHTML = '';
    const key = STEP[k];
    box.append(k === 0 ? pages() : key === 'semantic' ? semantic() : key === 'small2big' ? small2big() : key === 'table' ? table() : strategy(key));
  }
  draw();
  return { step: kk => { k = kk; draw(); } };
};

/* 图 18.2　上下文换页：窗口像内存，外部存储像磁盘。token 数为示意，与图 18.1 一致（窗口 8K） */
FIG.ctxPage = (st, fig) => {
  const WIN = 8000, HIGH = .8, LOW = .55, SYS = 1600, MEM = 300, IMG = 258, DLG = 180, TOOL = 340, STUB = 20, SUMM = 360, NOTE = 60;
  const COL = { sys: '#9aa7b4', mem: '#b48ead', img: '#c26a12', note: '#6a9f6e', sum: '#d9b26f', dlg: '#5b84b1', tool: '#8fb0d6', stub: '#e7c4cf', back: '#d6336c' };
  const box = h('div');
  st.append(box);
  // 每一步窗口里的块：[类型, 文字, token]
  function state(k) {
    const W = [['sys', 'system + 工具', SYS], ['mem', '记忆', MEM], ['img', '图像', IMG]], disk = { log: [], tools: [] };
    const turns = Array.from({ length: 9 }, (_, i) => i + 1);
    if (k === 0) turns.forEach(t => W.push(['dlg', `第 ${t} 轮`, DLG], ['tool', `r${t}`, TOOL]));
    if (k === 1) turns.forEach(t => { if (t <= 6) { W.push(['dlg', `第 ${t} 轮`, DLG], ['stub', `r${t}`, STUB]); disk.tools.push(`r${t}`); } else W.push(['dlg', `第 ${t} 轮`, DLG], ['tool', `r${t}`, TOOL]); });
    if (k >= 2) {
      W.push(['note', '笔记', NOTE]);
      W.push(['sum', '第 1–6 轮摘要 · 可取回 r1–r6', SUMM]);
      for (let t = 7; t <= 9; t++) W.push(['dlg', `第 ${t} 轮`, DLG], ['tool', `r${t}`, TOOL]);
      disk.tools = [1, 2, 3, 4, 5, 6].map(t => `r${t}`); disk.log = [1, 2, 3, 4, 5, 6].map(t => `第 ${t} 轮`);
      if (k >= 3) W.push(['dlg', '第 10 轮', DLG], ['back', 'r2 换回', TOOL]);
    }
    return { W, disk, used: W.reduce((a, b) => a + b[2], 0) };
  }
  function bar(S) {
    const PX = 960 / WIN, row = h('div', { class: 'pg-bar' });
    for (const [kd, t, n] of S.W) row.append(h('div', { class: 'pg-blk ' + kd, style: { width: n * PX + 'px', background: COL[kd] }, title: `${t}：${n} token` }, n * PX > 34 ? t : ''));
    const line = (f, txt, cls) => h('div', { class: 'pg-wm ' + cls, style: { left: f * WIN * PX + 'px' } }, h('span', null, txt));
    return h('div', { class: 'pg-wrap' }, row, line(HIGH, `高水位 ${Math.round(HIGH * 100)}%`, 'hi'), line(LOW, `低水位 ${Math.round(LOW * 100)}%`, 'lo'),
      h('div', { class: 'pg-end', style: { left: WIN * PX + 'px' } }, h('span', null, '8K')));
  }
  function disk(S, k) {
    const chip = (t, cls) => h('span', { class: 'pg-chip ' + (cls || '') }, t);
    return h('div', { class: 'pg-disk' },
      h('div', null, h('b', null, '工具结果仓库'), h('div', { class: 'pg-chips' }, ...(S.disk.tools.length ? S.disk.tools.map(t => chip(t + ' · 340', k >= 3 && t === 'r2' ? 'back' : '')) : [h('span', { class: 'note' }, '空')]))),
      h('div', null, h('b', null, '对话日志（全文，可搜索）'), h('div', { class: 'pg-chips' }, ...(S.disk.log.length ? S.disk.log.map(t => chip(t)) : [h('span', { class: 'note' }, '空')]))),
      h('div', null, h('b', null, '长期记忆库'), h('div', { class: 'pg-chips' }, chip('狗：德牧幼犬'), chip('上次第一针 12 月 1 日'), chip('偏好周六上午'))));
  }
  const code = s => h('pre', { class: 'json', style: { maxWidth: '520px' } }, s);
  const notes = [
    () => code(`第 9 轮结束：已用 ${(SYS + MEM + IMG + 9 * (DLG + TOOL)).toLocaleString()} token > 高水位 6,400
  稳定前缀  system + 工具 1,600 · 长期记忆 300 · 图像 258
  9 轮 × (对话 180 + 工具结果 340)
  再来一轮，留给回答的 1,200 就不够了`),
    () => code(`{"role": "tool", "id": "r3",
 "content": "[已移出] search_kb('预约规则') 的结果，340 token。
             需要原文时调用 recall(\\"r3\\")"}`),
    () => code(`笔记（钉住，不参与摘要）
  · 用户更正：预约改到周六，不是周日
  · 已确认：12 号店，不换店
第 1–6 轮摘要
  查了疫苗间隔（r2）和预约规则（r3），用户在比较两个周六……
  可取回：r1 search_kb · r2 search_kb · r3 search_kb · …`),
    () => code(`user   上次查到的，第三针最晚什么时候打？
call   recall(id="r2")            ← 摘要里留着 r2 的「页表项」
tool   {"id": "r2", "content": "幼犬核心疫苗……每隔 3 到 4 周……
        第三针应在 16 周龄以后完成……"}
reply  第三针要在 16 周龄以后……（引用 r2）`),
  ];
  const caps = [
    '超过高水位就开始换页，而不是等到真的放不下。先动最占地方、最容易重新拿到的内容。',
    '旧的工具结果换成 20 token 的存根，原文存进仓库。存根里的 id 就是「页表项」：模型知道它存在、知道怎么取回。',
    '第 1–6 轮的对话压成一段摘要，全文进日志。用户的决定和更正先提到「笔记」里钉住，不让摘要把它们抹掉。压到低水位以下才停。',
    '用户问到旧内容，模型按存根里的 id 调 recall，原文作为新的工具结果追加在末尾，而不是放回原来的位置：这样前缀不变，缓存还能命中。',
  ];
  // 第 5 步：40 轮里两种策略的占用和未命中缓存的 token（参数同上，浏览器里实时算）
  function sim(policy) {
    const FIX = SYS + MEM + IMG, N = 40, occ = [], miss = [], comp = [];
    let hist = [], summ = 0;
    const used = () => FIX + summ + hist.reduce((a, b) => a + b, 0);
    for (let t = 0; t < N; t++) {
      hist.push(DLG + TOOL);
      let changed = false;
      if (used() > HIGH * WIN) {
        changed = true; comp.push(t);
        if (policy === 'wm') { hist = hist.slice(-3); summ = SUMM; }
        else while (used() > HIGH * WIN) hist.shift();
      }
      occ.push(used());
      miss.push(changed ? used() - FIX : DLG + TOOL);
    }
    return { occ, miss, comp, tot: miss.reduce((a, b) => a + b, 0) };
  }
  function chart() {
    const A = sim('wm'), B = sim('slide');
    const p1 = cPlot({ w: 470, h: 190, xr: [0, 39], yr: [2000, 8000], yt: [2000, 4400, 6400, 8000], ytf: v => v.toLocaleString(), xt: [0, 10, 20, 30, 39], xtf: v => v + 1,
      hl: [[HIGH * WIN, '高水位'], [LOW * WIN, '低水位']], series: [{ y: A.occ, c: '#2b8a3e' }, { y: B.occ, c: '#c0392b', dash: '4 3' }] });
    const p2 = cPlot({ w: 470, h: 190, xr: [0, 39], yr: [0, 5000], yt: [0, 2500, 5000], ytf: v => v.toLocaleString(), xt: [0, 10, 20, 30, 39], xtf: v => v + 1,
      series: [{ y: B.miss, c: '#c0392b', dash: '4 3' }, { y: A.miss, c: '#2b8a3e' }] });
    const key = (c, dash, t) => h('span', { style: { fontSize: '12.5px', whiteSpace: 'nowrap', display: 'inline-flex', alignItems: 'center', gap: '6px' } },
      h('i', { style: { width: '22px', borderTop: `2px ${dash ? 'dashed' : 'solid'} ${c}` } }), t);
    return h('div', { class: 'vstack', style: { gap: '8px' } },
      h('div', { class: 'calc', style: { gap: '18px' } }, key('#2b8a3e', false, '水位线：超过 80% 时一次压到 55% 以下'), key('#c0392b', true, '每轮挤掉最旧一轮')),
      h('div', { class: 'calc', style: { gap: '22px', flexWrap: 'nowrap', alignItems: 'flex-start' } },
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '窗口占用（token）· 横轴是第几轮'), p1),
        h('div', { class: 'vstack' }, h('span', { class: 'lbl' }, '每轮需要重新预填、不能命中缓存的 token'), p2)),
      h('div', { class: 'big-eq', style: { fontSize: '13.5px' } },
        `40 轮合计未命中缓存：水位线 ${A.tot.toLocaleString()} · 每轮挤掉最旧一轮 ${B.tot.toLocaleString()}（${fmt(B.tot / A.tot, 1)} 倍）；前缀改动 ${A.comp.length} 次 vs ${B.comp.length} 次`),
      h('span', { class: 'note', style: { maxWidth: '960px' } }, '每轮新增 520 token。水位线策略超过 80% 时一次压到 55% 以下（保留最近 3 轮原文 + 360 token 摘要），之后几轮只追加、前缀不变；「每轮挤掉最旧一轮」窗口填满后每轮都删开头的一轮，第 1 个变化的位置紧跟在稳定前缀后面，整段历史都要重新预填，而且被挤掉的内容连摘要都没有。'));
  }
  function draw(k) {
    box.innerHTML = '';
    if (k === 4) { box.append(chart()); return; }
    const S = state(k), pctUsed = S.used / WIN;
    const legend = (c, t) => h('span', { style: { fontSize: '12.5px', whiteSpace: 'nowrap' } }, h('span', { class: 'sw', style: { background: c } }), t);
    box.append(h('div', { class: 'vstack', style: { gap: '10px' } },
      h('div', { class: 'calc', style: { gap: '10px' } }, h('span', { class: 'lbl' }, '上下文窗口（像内存）'),
        h('span', { class: 'num', style: { color: pctUsed > HIGH ? '#c0392b' : pctUsed > LOW ? '#9a6b00' : '#2b8a3e' } }, `已用 ${S.used.toLocaleString()} / ${WIN.toLocaleString()} = ${pct(pctUsed, 0)}`)),
      bar(S),
      h('div', { class: 'calc', style: { gap: '12px' } }, legend(COL.sys, '稳定前缀'), legend(COL.note, '笔记（钉住）'), legend(COL.sum, '摘要 + 页表'), legend(COL.dlg, '对话'),
        legend(COL.tool, '工具结果'), legend(COL.stub, '存根'), legend(COL.back, '换回的内容')),
      h('div', { class: 'calc', style: { alignItems: 'flex-start', gap: '18px', flexWrap: 'nowrap' } },
        h('div', { class: 'vstack', style: { gap: '4px' } }, h('span', { class: 'lbl' }, '外部存储（像磁盘）'), disk(S, k)),
        h('div', { class: 'vstack', style: { gap: '6px' } }, notes[k](), h('span', { class: 'note', style: { maxWidth: '520px' } }, caps[k])))));
  }
  draw(0);
  return { step: k => draw(k) };
};
