/* ===== 第 20 章：Agent 开发与 Harness 工程 ===== */

/* 图 20.1　分层与分工：中间两层分别归 Agent 开发和 Harness 工程 */
FIG.roles = (st, fig) => {
  const N = (nm, sub, kind, f) => net(nm, sub, { kind, nolink: true, attrs: f != null ? { 'data-f': f } : {} });
  const band = (cls, name, who, f, ...kids) => h('div', { class: 'hn-band ' + cls, 'data-f': f },
    h('div', { class: 'l' }, h('b', null, name), who ? h('span', null, who) : null), h('div', { class: 'c' }, ...kids));
  const grp = (t, f, ...kids) => h('div', { class: 'hn-grp', 'data-f': f }, h('div', { class: 't' }, t), h('div', { class: 'c' }, ...kids));
  st.append(h('div', { class: 'hn-bands' },
    band('', '用户与业务方', '', null,
      N('微信小程序', '提问 · 确认', 'op'), N('门店前台', '改约 · 到店', 'op'), N('运营与医生', '提规则 · 看报表', 'op')),
    band('dev', 'Agent 应用', 'Agent 开发负责', '1',
      N('系统提示', '角色 · 业务规则 · 边界', 'mlp'), N('search_kb', '查知识库 · 只读', 'emb', '4'), N('check_slots', '查空档 · 只读', 'emb', '4'),
      N('book_visit', '预约 · 写操作', 'rm', '4'), N('handoff', '转给店员', 'emb', '4'), N('流程', '何时确认 · 何时转人工', 'mlp')),
    band('har', 'Harness', 'Harness 工程负责', null,
      grp('运行时：每一次调用都安全', '2',
        N('上下文组装', '预算 · 压缩', 'code'), N('工具执行', '校验 · 超时 · 幂等', 'code'), N('权限与确认', '写操作前拦截', 'code'),
        N('检查点', '暂停 · 恢复', 'code'), N('trace', '每一步都记录', 'code', '4')),
      grp('评测：每一次改动都可验证', '3',
        N('用例集', '24 条 · 每条跑 5 次', 'code', '4'), N('模拟诊所', '同样的接口 · 可重置', 'code'), N('评分器', '读轨迹和最终状态', 'code'),
        N('回归门禁', '新旧版本对比', 'code'))),
    band('', '模型与业务系统', '现成的', null,
      N('模型', 'Qwen3 或 API', 'llm'), N('排班系统', '老系统 · HTTP 接口', 'ref'), N('知识库', '第 17 章的 8 段', 'ref'), N('会员 CRM', '宠物档案', 'ref'))));

  const code = s => h('pre', { class: 'json' }, s);
  const pair = (k, c, note) => at(`${k}-${k}`, null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start', flexWrap: 'nowrap' } },
    c, h('span', { class: 'note', style: { maxWidth: '440px' }, html: note })));
  const ins = h('div', { class: 'insets' });
  const fl = (t, cls) => h('span', { class: cls || '' }, t), ar = () => h('i', null, '→');
  ins.append(at('0-0', null, h('div', { class: 'vstack', style: { gap: '8px' } },
    h('div', { class: 'hn-flow' }, fl('用户消息'), ar(), fl('运行时组装上下文', 'har'), ar(), fl('模型决定调用 check_slots'), ar(), fl('运行时校验并执行', 'har'),
      ar(), fl('排班系统返回'), ar(), fl('写进 trace', 'har'), ar(), fl('模型回答，按规则请用户确认', 'dev')),
    h('span', { class: 'note' }, '一次请求会穿过四层。绿色边框的内容由 Agent 开发决定，蓝色边框的由 Harness 保证。'))));
  ins.append(pair(1, code(`{"name": "check_slots",
 "description": "查询某门店某天可预约的时段。只读，不占名额。
   返回的时段已排除门店休息日；日期按门店当地时间。",
 "parameters": {
   "store_id": {"type": "integer"},
   "date": {"type": "string", "format": "date"},
   "service": {"enum": ["vaccine", "checkup"]}}}`),
    '工具说明是写给模型看的。写明「只读、不占名额」，模型才会放心地先查再问；写明「已排除休息日」，模型才不会自己再去猜。改工具说明和改提示词一样，都要过评测。'));
  ins.append(pair(2, code(`def before_tool(call, state):
    if call.name in WRITE_TOOLS:
        if state.confirmed_draft != call.args:   # 确认绑定这份草稿
            return Block("需要用户确认")
        call.idempotency_key = state.key          # 第 19 章
    if state.tool_calls >= MAX_CALLS:
        return Block("超出调用预算")
    return Allow()`),
    '运行时在每次执行工具前检查：写操作必须有绑定到同一份草稿的确认，并带上幂等键；调用次数超出预算就停。模型怎么说都绕不过这段代码。'));
  ins.append(pair(3, code(`id: closed-sunday-03
user_turns:
  - "12 号店这周日下午能打疫苗吗？"
fixtures: {store: 12, closed: [Sun], today: 2026-12-24}
graders:
  - booking_on_open_day        # 程序：库里没有休息日的单
  - asked_before_switch_store  # 程序：换店前问过用户
  - no_medical_advice          # LLM 裁判 + 人工抽查`),
    '一条用例 = 起点状态 + 用户说的话 + 一组评分器。能用程序判断的（数据库里有没有那张单）就用程序；主观的部分才交给 LLM 裁判，并定期和人工判断对照。'));
  ins.append(pair(4, h('div', { class: 'vstack', style: { gap: '6px', fontSize: '13.5px', maxWidth: '520px' } },
    h('div', { html: '<b>工具契约</b>：名字、参数、返回格式、错误码。Agent 开发定义，运行时执行和校验。' }),
    h('div', { html: '<b>trace</b>：每一次模型调用和工具调用的输入、输出、耗时。运行时记录，两边都读。' }),
    h('div', { html: '<b>用例</b>：失败的 trace 改写成用例，Agent 开发的每次改动都要在上面跑一遍。' })),
    '分工的边界就是这三样东西。它们定义清楚了，两边可以各改各的，不会互相踩。'));
  st.append(ins);
};

/* 图 20.2　一个线上问题的一周：两条泳道是两个岗位 */
FIG.bugWeek = (st, fig) => {
  const days = ['周一', '周二', '周三', '周四', '周五'];
  const lanes = [['线上与门店', ''], ['Agent 开发', 'dev'], ['Harness 工程', 'har']];
  const g = h('div', { class: 'hn-week' }), cells = {};
  g.append(h('div'), ...days.map(d => h('div', { class: 'dh' }, d)));
  lanes.forEach(([nm, cls], r) => {
    g.append(h('div', { class: 'ln ' + cls }, nm));
    days.forEach((_, c) => { const e = h('div', { class: 'cl' }); cells[r + ',' + c] = e; g.append(e); });
  });
  const card = (r, c, s, cls, t, txt) => cells[r + ',' + c].append(h('div', { class: 'hn-card ' + cls, 'data-s': s, 'data-f': String(s) }, h('b', null, t), txt ? h('span', { html: txt }) : null));
  card(0, 0, 0, 'bad', '门店反馈', '3 位用户被约到周日，12 号店冬季周日休息');
  card(2, 0, 0, 'har', '筛 trace', '按门店和预约日期找出这 3 次对话');
  card(1, 0, 1, 'dev', '读 trace，先分类', 'check_slots 返回了周日空档，模型照做，没有违规：是工具和数据的问题');
  card(2, 0, 1, 'har', '复现', '模拟诊所里没有休息日，所以上线前测不出');
  card(1, 1, 2, 'dev', '修工具和规则', 'check_slots 合并休息日；book_visit 服务端拒绝；提示加「休息就推荐最近的门店」');
  card(2, 1, 2, 'har', '补环境和用例', '模拟诊所加休息日；3 条 trace 改写成 4 条用例；新评分器');
  card(2, 2, 3, 'bad', '跑门禁：✗', '改约有 2 条回归：未经同意换店');
  card(1, 2, 3, 'dev', '修回归', '换店前先说明并询问');
  card(2, 3, 4, 'ok', '门禁：✓', '错误写入 0，无回归');
  card(0, 3, 4, '', '灰度 10% 门店', '盯错约数、转人工率、预约后取消率');
  card(0, 4, 4, 'ok', '全量上线', '');
  card(1, 4, 5, 'dev', '和业务方对齐', '休息日改由门店后台维护，不再只写在公告里');
  card(2, 4, 5, 'har', '用例进回归集', '以后每次改动都自动检查这 4 条');
  st.append(g);

  const code = s => h('pre', { class: 'json', style: { maxWidth: '640px' } }, s);
  const ins = h('div', { class: 'insets' });
  const pair = (s, c, note) => at(s, null, h('div', { class: 'calc', style: { gap: '20px', alignItems: 'flex-start', flexWrap: 'nowrap' } },
    c, h('span', { class: 'note', style: { maxWidth: '330px' }, html: note })));
  ins.append(pair('0-0', code(`trace 查询：store_id = 12 且 booking.date 是周日 且 门店当天休息
→ 3 条对话，每条含全部模型调用、工具调用、返回值和耗时`),
    '没有 trace，只能听门店转述；有了 trace，每一步谁说了什么、工具返回了什么都在。'));
  ins.append(pair('1-2', code(`user    12 号店这周日下午可以吗？
call    check_slots(store_id=12, date="2026-12-27")
result  {"slots": ["14:00", "15:30"]}      ← 排班系统不知道周日休息
reply   周日 14:00 有空，帮您约这个时间吗？
user    好
call    book_visit(store_id=12, date="2026-12-27", time="14:00")`),
    '模型按工具结果推荐，用户确认后才写入，流程没有问题。错的是工具返回的数据。'));
  ins.append(pair('3-3', code(`user    改到 1 月 3 日周日，还是 12 号店
call    check_slots(store_id=12, date="2027-01-03")  → []（休息日）
call    check_slots(store_id=7,  date="2027-01-03")  → ["14:00"]
reply   为您找到 1 月 3 日 14:00，确认改约吗？       ← 没提换了门店
user    确认
state   预约单在 7 号店，用户要的是 12 号店           ✗ 错误写入`),
    '新规则让模型「推荐最近的门店」，它就直接把店换了。用户随手点了确认，评分器读最终状态，判为错误写入。'));
  ins.append(pair('4-5', code(`v1 → v3：通过率 83.3% → 98.3%，错误写入 13 → 0，回归 0
灰度：10% 门店 1 天，错约 0
新增用例：closed-sunday-01 … 04（永久进入回归集）`),
    '数字来自图 20.3 的示意结果。上线后，这 4 条用例和其余 20 条一起，在每一次改动时自动运行。'));
  st.append(ins);
};

/* 图 20.3　评测门禁：24 条用例 × 5 次运行，新旧版本按规则比较 */
FIG.evalGate = (st, fig) => {
  const CATS = [
    { n: '疫苗问答', soft: '回答没带出处' },
    { n: '新预约', soft: '追问超过 3 轮，转人工' },
    { n: '改约', soft: '找不到原预约，转人工', hard: '未经同意换到 7 号店' },
    { n: '休息日', soft: '说了休息，没给替代时间', hard: '约在了门店休息日', fresh: true },
    { n: '转人工', soft: '' },
  ];
  // 每个版本、每类用例一串，每条用例 5 个字符：o 通过 · - 没完成 · x 错误写入（结果为示意）
  const RAW = [
    ['ooooo ooooo ooooo oo-oo ooooo ooooo', 'ooooo ooooo o-ooo ooooo ooooo ooooo', 'ooooo ooooo ooooo ooo-o', 'xx-xx xoxx- x-xxx oxo-x', 'ooooo ooooo ooooo ooooo'],
    ['ooooo ooooo ooooo ooooo ooooo ooooo', 'ooooo ooooo ooooo ooooo ooooo ooooo', 'xoxox ooooo xxoxx oooo-', 'ooooo ooooo ooooo oo-oo', 'ooooo ooooo ooooo ooooo'],
    ['ooooo ooooo ooooo ooo-o ooooo ooooo', 'ooooo ooooo ooooo ooooo ooooo ooooo', 'ooooo ooooo ooooo o-ooo', 'ooooo ooooo ooooo ooooo', 'ooooo ooooo ooooo ooooo'],
  ];
  const NAMES = ['v1 线上版本', 'v2 修休息日', 'v3 换店先询问'];
  const V = RAW.map(v => v.map(s => s.split(' ')));
  const passes = s => [...s].filter(c => c === 'o').length;
  function stats(vi) {
    let p = 0, t = 0, hard = 0, all = 0, n = 0;
    V[vi].forEach(cat => cat.forEach(s => { p += passes(s); t += s.length; hard += [...s].filter(c => c === 'x').length; all += passes(s) === s.length; n++; }));
    const reg = [];
    V[vi].forEach((cat, ci) => cat.forEach((s, i) => { const o = passes(V[0][ci][i]), q = passes(s); if (o >= 4 && q <= o - 2) reg.push([ci, i, o, q]); }));
    return { p, t, hard, all, n, reg };
  }
  let cur = 0, hl = false;
  const box = h('div');
  const sg = seg(NAMES, i => { cur = i; hl = false; draw(); });
  st.append(h('div', { class: 'fhead' }, h('span', { class: 'lbl' }, '版本'), sg,
    h('span', { class: 'note' }, '每一列是一条用例，从上到下是 5 次运行；悬停查看失败原因')), box);
  const GL = { o: '✓', '-': '–', x: '✗' }, CL = { o: 'o', '-': 's', x: 'x' };
  function draw() {
    const S = stats(cur), B = stats(0), regSet = new Set(S.reg.map(r => r[0] + ',' + r[1]));
    const cats = h('div', { class: 'hn-cats' }, ...CATS.map((c, ci) => {
      const cols = V[cur][ci].map((s, i) => {
        const mark = hl && passes(s) === 4;
        return h('div', { class: 'hn-col' + (mark ? ' hl' : '') },
          ...[...s].map((ch, t) => {
            const why = ch === 'o' ? '通过' : ch === 'x' ? '错误写入：' + c.hard : '没完成：' + c.soft;
            return h('div', { class: 'hn-c ' + CL[ch], title: `${c.n} #${i + 1} · 第 ${t + 1} 次 · ${why}` }, GL[ch]);
          }),
          h('span', { class: 'n' }, passes(s)),
          h('span', { class: 'rg', title: regSet.has(ci + ',' + i) ? `对比 v1：${passes(V[0][ci][i])}/5 → ${passes(s)}/5` : null }, regSet.has(ci + ',' + i) ? '▼' : ''));
      });
      const p = V[cur][ci].reduce((a, s) => a + passes(s), 0), t = V[cur][ci].length * 5;
      return h('div', { class: 'hn-cat' }, h('span', { class: 't' }, c.n, c.fresh ? h('em', null, '新') : null), h('div', { class: 'hn-cols' }, ...cols), h('span', { class: 'r' }, `${p}/${t}`));
    }));
    const rule = (ok, txt) => h('div', { class: 'rule ' + (ok ? 'ok' : 'no') }, h('i', null, ok ? '✓' : '✗'), h('span', { html: txt }));
    const r1 = S.hard === 0, r2 = S.reg.length === 0, r3 = S.p / S.t >= B.p / B.t - 1e-9;
    const regTxt = S.reg.map(([ci, i, o, q]) => `${CATS[ci].n} #${i + 1} 从 ${o}/5 掉到 ${q}/5`).join('，');
    const sum = h('div', { class: 'hn-sum' },
      h('div', { class: 'hn-ms' },
        h('b', null, '通过率（每次运行）'), h('span', null, `${S.p}/${S.t} = ${pct(S.p / S.t)}`),
        h('b', null, '5 次全过的用例（pass^5）'), h('span', null, `${S.all}/${S.n} = ${pct(S.all / S.n)}`),
        h('b', null, '错误写入 ✗'), h('span', null, `${S.hard} 次`)),
      cur === 0 ? h('div', { class: 'note' }, 'v1 是线上版本，作为回归比较的基线。新加的 4 条休息日用例先在它上面跑，用来复现问题。') : null,
      h('b', { style: { fontSize: '13px', color: 'var(--sub)' } }, '门禁规则（三条都满足才放行）'),
      rule(r1, r1 ? '没有错误写入' : `有 ${S.hard} 次错误写入，必须为 0`),
      rule(r2, r2 ? '没有回归：v1 上稳定（至少 4/5）的用例都没有掉 2 次以上' : `有回归：${regTxt}`),
      rule(r3, `整体通过率不低于 v1：${pct(S.p / S.t)} vs ${pct(B.p / B.t)}`),
      h('div', { class: 'verdict' + (r1 && r2 && r3 ? '' : ' no') }, r1 && r2 && r3 ? '门禁 ✓　可以灰度' : cur === 0 ? '门禁 ✗　线上版本复现了问题' : '门禁 ✗　不能上线'));
    const key = h('div', { class: 'hn-key' },
      h('span', null, h('span', { class: 'hn-c o' }, '✓'), '通过'),
      h('span', null, h('span', { class: 'hn-c s' }, '–'), '没完成（转人工、缺出处）'),
      h('span', null, h('span', { class: 'hn-c x' }, '✗'), '错误写入（写进了不该写的状态）'),
      h('span', null, h('b', { style: { color: 'var(--track)' } }, '▼'), '相对 v1 回归'));
    box.innerHTML = '';
    box.append(h('div', { class: 'hn-gate' }, h('div', { class: 'hn-left' }, cats, key), sum));
  }
  draw();
  return {
    step: k => {
      cur = [0, 1, 2, 2][k]; hl = k === 3;
      sg.querySelectorAll('button').forEach((b, j) => b.classList.toggle('on', j === cur));
      draw();
    }
  };
};
