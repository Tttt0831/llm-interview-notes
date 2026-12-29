"""把 _src 下的样式、引擎、图解、章节和数据打包成可离线打开的 HTML。
主线分为 6 页，另有组件图鉴附录、VLA 和 VideoGen 两册，输出到仓库根目录：
  index.html（语言模型 + 封面）  vlm.html  rl.html  agent.html  improve.html  infra.html  components.html（附录：组件图鉴）  vla.html  videogen.html
站点配置（仓库地址、giscus 评论区、赞赏码）在 _src/site.json，留空则不显示对应部分。
英文版输出到仓库根目录下的 en/：正文取自 _src/en/ 下同名文件，图解脚本里的中文字符串按 _src/en/strings 的译文替换（见 i18n.py）。
版本号与更新记录在 _src/changelog.json：顶栏显示版本号，首页封面下方是更新看板。
用法：python 新版/_src/build.py [zh|en] [main|vla|videogen|llm|vlm|rl|agent|improve|infra|comp|lab ...]   不带参数时中英文全部生成
主线的章节文件按文件名首位数字分页（0x → 组件图鉴，1x → 第一部分 … 6x → 第六部分）；每页只嵌入它用到的数据。
"""
from pathlib import Path
import json, re, base64, sys, html as htmlmod
import i18n

SRC = Path(__file__).resolve().parent
ALL_IMG = '*'
MAIN = [  # key, 输出文件, 顶栏名, 页标题, 章节前缀, 数据文件, 图片
    dict(key='llm', out='index.html', nav='语言模型', name='Ⅰ 语言模型', prefix='1', data=['llm'], img=[]),
    dict(key='vlm', out='vlm.html', nav='视觉语言模型', name='Ⅱ 视觉语言模型', prefix='2', data=['llm', 'vlm', 'query'], img=ALL_IMG),
    dict(key='rl', out='rl.html', nav='强化学习', name='Ⅲ 强化学习后训练', prefix='3', data=['llm', 'vlm'], img=['cat512', 'dog512']),
    dict(key='agent', out='agent.html', nav='Agent', name='Ⅳ Agent', prefix='4', data=['rag', 'chunk'], img=['cat512', 'dog512']),
    dict(key='improve', out='improve.html', nav='改进算法', name='Ⅴ 关键改进算法', prefix='5', data=['llm'], img=[]),
    dict(key='infra', out='infra.html', nav='Infra', name='Ⅵ 训练与推理系统', prefix='6', data=[], img=[]),
    dict(key='comp', out='components.html', nav='组件图鉴', name='附录 组件图鉴', prefix='0', data=['llm', 'words'], img=['cat512']),
    dict(key='lab', out='lab.html', nav='试验台', name='试验台：动手搭一个模型', prefix='7', data=[], img=['cat512', 'dog512']),
]
BOOKS = {
    'vla': dict(out='vla.html', title='VLA 讲义 · 视觉-语言-动作模型', brand='<b>VLA</b> 讲义',
                nav='VLA', parts='books/vla', chapters='books/vla/chapters', figs=['figs/00_common.js', 'books/vla/figs/*.js'], data=[], img=[]),
    'videogen': dict(out='videogen.html', title='视频生成讲义 · VideoGen', brand='<b>视频生成</b>讲义',
                     nav='VideoGen', parts='books/videogen', chapters='books/videogen/chapters', figs=['figs/00_common.js', 'books/videogen/figs/*.js'], data=[], img=[]),
}
for i, p in enumerate(MAIN):
    BOOKS[p['key']] = dict(out=p['out'], title=f'大模型主线讲义 · {p["name"]}', brand='大模型<b>主线</b>讲义', nav=p['nav'], parts='book_main',
                           chapters='chapters', prefix=p['prefix'], figs=['figs/*.js'], data=p['data'], img=p['img'], cover=(i == 0))
NAV_ORDER = [p['key'] for p in MAIN] + ['vla', 'videogen']

EN_MAIN = {  # 顶栏名, 页标题
    'llm': ('LLM', 'Ⅰ Language Models'), 'vlm': ('VLM', 'Ⅱ Vision-Language Models'), 'rl': ('RL', 'Ⅲ RL Post-Training'),
    'agent': ('Agent', 'Ⅳ Agents'), 'improve': ('Improvements', 'Ⅴ Key Improvements'), 'infra': ('Infra', 'Ⅵ Training & Inference Systems'),
    'comp': ('Components', 'Appendix: Component Atlas'), 'lab': ('Lab', 'Lab: Build a Model by Hand'),
}
EN_BOOKS = {
    'vla': dict(title='VLA Notes · Vision-Language-Action Models', brand='<b>VLA</b> Notes', nav='VLA'),
    'videogen': dict(title='Video Generation Notes · VideoGen', brand='<b>VideoGen</b> Notes', nav='VideoGen'),
}
EN_TAGS = {'必会': 'Core', '了解': 'Optional', '起点': 'Start', '经典': 'Classic', '进阶': 'Advanced'}


def conf(key, lang):
    """某页在某种语言下的配置"""
    b = dict(BOOKS[key])
    if lang == 'en':
        if key in EN_MAIN:
            b['nav'], name = EN_MAIN[key]
            b['title'], b['brand'] = f'Illustrated LLM Notes · {name}', 'Illustrated <b>LLM</b> Notes'
        else:
            b.update(EN_BOOKS[key])
    return b


def main_name(i, lang):
    return EN_MAIN[MAIN[i]['key']][1] if lang == 'en' else MAIN[i]['name']


def read(p):
    return (SRC / p).read_text(encoding='utf-8')


SITE = json.loads(read('site.json'))


def support_html(lang):
    """每页末尾：赞赏码 + 反馈说明 + giscus 评论区（配置为空时不显示对应部分）"""
    en = lang == 'en'
    g = SITE.get('giscus') or {}
    has_g = all(g.get(k) for k in ('repo', 'repoId', 'category', 'categoryId'))
    fb = []
    if SITE.get('repo'):
        fb.append('click “Feedback” next to a chapter title to open an issue' if en else '点各章标题右侧的「反馈本章」提交 Issue')
    if has_g:
        fb.append('leave a comment below when reading online' if en else '在线阅读时在下方评论区留言')
    if en:
        fbtxt = f'<p>Found an error, or something not explained clearly? Please {", or ".join(fb)}.</p>' if fb else ''
        if SITE.get('repo'):
            fbtxt += f'<p>A ⭐ on <a href="{SITE["repo"]}" target="_blank" rel="noopener">GitHub</a> also helps others find it.</p>'
        fbtxt += f'<p>Need the CS foundations first? Try {cs_link(lang)} (in Chinese): programming, computer organization, operating systems, networking, PyTorch and engineering practice.</p>'
    else:
        fbtxt = f'<p>发现错误、哪里没讲清楚：{"，或".join(fb)}。</p>' if fb else ''
        fbtxt += f'<p>需要先补计算机基础？去 {cs_link(lang).replace(" ↗", "站 ↗")}：程序设计、组成原理、操作系统、网络、PyTorch 和工程实践。</p>'
    donate = ('../' if en else '') + SITE['donate'] if SITE.get('donate') else ''
    img = f'<img src="{donate}" alt="{"WeChat tip code" if en else "微信赞赏码"}" width="180" height="180" loading="lazy">' if donate else ''
    giscus = ('<div class="giscus-wrap"><template><script src="https://giscus.app/client.js" '
              f'data-repo="{g["repo"]}" data-repo-id="{g["repoId"]}" data-category="{g["category"]}" data-category-id="{g["categoryId"]}" '
              'data-mapping="pathname" data-strict="1" data-reactions-enabled="1" data-emit-metadata="0" data-input-position="top" '
              f'data-theme="light" data-lang="{"en" if en else "zh-CN"}" crossorigin="anonymous" async></script></template></div>') if has_g else ''
    head = ('<h3>Found it useful?</h3><p>These notes are open source and free. If they helped you prepare for an interview or finally understand a mechanism, '
            'you are welcome to leave a tip via WeChat (any amount) to support future updates.</p>') if en else \
           '<h3>觉得有用？</h3><p>这份讲义开源、免费。如果它帮你准备了面试，或者弄懂了某个机制，欢迎微信扫码赞赏，金额随意，用来支持后续的更新。</p>'
    return (f'<section class="support" id="support"><div class="support-box"><div class="support-text">'
            f'{head}{fbtxt}</div>{img}</div>{giscus}</section>')


CHANGELOG = json.loads(read('changelog.json'))


def version_badge(key, lang):
    v = CHANGELOG[0]
    href = '#updates' if key == 'llm' else 'index.html#updates'
    tip = f'Version {v["v"]} · updated {v["date"]} · see what is new' if lang == 'en' else f'版本 {v["v"]} · {v["date"]} 更新 · 查看更新看板'
    return f'<a class="ver" href="{href}" title="{tip}">v{v["v"]}</a>'


def board_html(lang):
    """首页封面下方的更新看板：当前版本、日期和最近几次更新"""
    en = lang == 'en'
    rows = []
    for i, e in enumerate(CHANGELOG):
        items = ''.join(f'<li>{x}</li>' for x in e[lang])
        rows.append(f'<li{" class=\"cur\"" if i == 0 else ""}><div class="bv"><b>v{e["v"]}</b><span>{e["date"]}</span></div><ul>{items}</ul></li>')
    shown, older = rows[:3], rows[3:]
    more = (f'<details class="board-more"><summary>{"Earlier versions" if en else "更早的版本"}（{len(older)}）</summary><ol class="board-list">{"".join(older)}</ol></details>'
            if older else '')
    if en:
        more = more.replace('（', ' (').replace('）', ')')
    v = CHANGELOG[0]
    link = (f'<a href="{SITE["repo"]}/commits/main" target="_blank" rel="noopener">{"All commits" if en else "全部提交记录"} ↗</a>'
            if SITE.get('repo') else '')
    return (f'<section class="board" id="updates"><div class="board-head"><span class="board-t">{"Updates" if en else "更新看板"}</span>'
            f'<span class="board-v">v{v["v"]}</span><span class="board-d">{"updated" if en else "更新于"} {v["date"]}</span>{link}</div>'
            f'<ol class="board-list">{"".join(shown)}</ol>{more}</section>')


def tr_data(o, m):
    """英文版：数据里的长文本（文档、说明）换成译文；token 本身保持中文"""
    if isinstance(o, str):
        return m.get(o, o)
    if isinstance(o, list):
        return [tr_data(x, m) for x in o]
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            out[k] = tr_data(v, m)
            if isinstance(v, str) and v in m:
                out[k + '_zh'] = v          # 原文留给需要在中文上计算的图（如 BM25）
        return out
    return o


def load_data(files, imgs, lang='zh'):
    data = {'t': {}, 'img': {}, 'n': {}}
    for name in files:
        d = json.loads(read(f'data/{name}.json'))
        for k in data:
            data[k].update(d.get(k, {}))
    for f in sorted((SRC / 'data' / 'img').glob('*')):
        if imgs == ALL_IMG or f.stem in imgs:
            mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp'}[f.suffix]
            data['img'][f.stem] = f'data:{mime};base64,' + base64.b64encode(f.read_bytes()).decode()
    if lang == 'en' and (SRC / 'en' / 'data.json').exists():
        data['n'] = tr_data(data['n'], json.loads(read('en/data.json')))
    return data


CS_URL = 'https://tttt0831.github.io/computer-science/'
CS_SERIES = [('01-计算机科学基础', '计算机科学基础', 'CS Foundations'), ('02-PyTorch入门到进阶', 'PyTorch 入门到进阶', 'PyTorch: Basics to Advanced'),
             ('03-工程实践', '工程实践', 'Engineering Practice')]


def cs_link(lang, cls=''):
    label = 'CS Self-Study ↗' if lang == 'en' else '计算机科学自学 ↗'
    tip = ('Sister site (in Chinese): programming, computer organization, OS, networking, PyTorch, engineering practice' if lang == 'en'
           else '姊妹站：程序设计、组成原理、操作系统、网络、PyTorch、工程实践')
    c = f' class="{cls}"' if cls else ''
    return f'<a{c} href="{CS_URL}" target="_blank" rel="noopener" title="{tip}">{label}</a>'


def cs_toc_card(lang):
    """目录栏底部的计算机科学自学站入口（每页都有）"""
    if lang == 'en':
        k, t, d = 'PREREQUISITES', 'CS Self-Study ↗', 'Computer organization, OS, networking · PyTorch from tensors to distributed · engineering practice (in Chinese)'
    else:
        k, t, d = '前置课程 · 姊妹站', '计算机科学自学 ↗', '组成原理、操作系统、网络 · PyTorch 从张量到分布式 · 工程实践'
    return f'<a class="sister" href="{CS_URL}" target="_blank" rel="noopener"><span class="k">{k}</span><b>{t}</b>{d}</a>'


def cs_banner(lang):
    """首页封面下方的计算机科学自学站横幅"""
    en = lang == 'en'
    chips = ''.join(f'<a href="{CS_URL}{d}/index.html" target="_blank" rel="noopener">{e if en else z}</a>' for d, z, e in CS_SERIES)
    if en:
        k, h, p, go = ('Prerequisites · sister site', '<a href="' + CS_URL + '" target="_blank" rel="noopener">CS Self-Study</a>: from one computer to a model in production',
                       'The background these notes assume is all there: programming, data structures, computer organization, operating systems, networking, databases; '
                       'PyTorch from tensors to distributed training and deployment; and the engineering practice of turning a model into a product. '
                       '19 courses · 73 chapters · 3 labs. The site is in Chinese.', 'Visit ↗')
    else:
        k, h, p, go = ('前置课程 · 姊妹站', '<a href="' + CS_URL + '" target="_blank" rel="noopener">计算机科学自学</a>：从一台计算机，到一个能上线的模型',
                       '读这份讲义需要的基础都在这里：程序设计、数据结构、组成原理、操作系统、网络、数据库；PyTorch 从张量一直做到分布式训练和推理部署；'
                       '再加上把模型做成产品的工程实践。19 门课 · 73 章 · 3 个试验台。', '去补基础 ↗')
    return (f'<div class="cs-banner"><div><span class="k">{k}</span><h3>{h}</h3><p>{p}</p><div class="chips">{chips}</div></div>'
            f'<a class="go" href="{CS_URL}" target="_blank" rel="noopener">{go}</a></div>')


def nav_html(cur, lang):
    out = []
    for k in NAV_ORDER:
        v = conf(k, lang)
        if k == 'vla':
            out.append('<span class="sep"></span>')
        out.append(f'<a{" class=\"on\"" if k == cur else ""} href="{"#top" if k == cur else v["out"]}">{v["nav"]}</a>')
    out.append('<span class="sep"></span>' + cs_link(lang, 'sis'))
    other = ('../' if lang == 'en' else 'en/') + BOOKS[cur]['out']
    label, hl, tip = ('中文', 'zh-CN', '切换到中文版') if lang == 'en' else ('EN', 'en', 'English version')
    out.append(f'<span class="sep"></span><a class="lang" href="{other}" hreflang="{hl}" title="{tip}" '
               'onclick="this.href=this.href.split(\'#\')[0]+location.hash">' + label + '</a>')
    return ''.join(out)


def src_file(rel, lang, missing):
    """英文版优先取 _src/en/ 下的同名文件，没有就退回中文并记下"""
    if lang == 'en':
        if (SRC / 'en' / rel).exists():
            return read(f'en/{rel}')
        missing.append(rel)
    return read(rel)


def build(key, lang='zh'):
    b = conf(key, lang)
    en = lang == 'en'
    missing, js_miss = [], {}
    page = read('page.html')
    if en:
        page = page.replace('<html lang="zh-CN">', '<html lang="en">').replace('aria-label="目录"', 'aria-label="Contents"')
    files = sorted((SRC / b['chapters']).glob('*.html'))
    if 'prefix' in b:
        files = [f for f in files if f.name.startswith(b['prefix'])]
    chapters = ''.join(src_file(f.relative_to(SRC).as_posix(), lang, missing) for f in files)
    if 'prefix' in b:                              # 主线各页末尾：上一部分 / 下一部分
        i = [p['key'] for p in MAIN].index(key)
        prv = f'<a href="{MAIN[i - 1]["out"]}">← {main_name(i - 1, lang)}</a>' if i else '<span></span>'
        nxt = f'<a href="{MAIN[i + 1]["out"]}">{main_name(i + 1, lang)} →</a>' if i + 1 < len(MAIN) else '<span></span>'
        chapters += f'<nav class="pager">{prv}{nxt}</nav>'
    figs = ''
    for pat in b['figs']:
        for f in sorted(SRC.glob(pat)):
            js = f.read_text(encoding='utf-8')
            if en:
                rel = f.relative_to(SRC).as_posix()
                js, n = i18n.translate(rel, js)
                if n:
                    js_miss[rel] = n
            figs += js
    engine = read('engine.js')
    if en:
        engine, n = i18n.translate('engine.js', engine)
        if n:
            js_miss['engine.js'] = n
    data = json.dumps(load_data(b['data'], b['img'], lang), ensure_ascii=False, separators=(',', ':'))
    def part(n):
        rel = f'{b["parts"]}/{n}.html'
        return src_file(rel, lang, missing) if (SRC / rel).exists() else ''
    cover = part('cover') if b.get('cover', True) else ''
    if key == 'llm':
        cover += cs_banner(lang) + board_html(lang)
    html = (page.replace('/*@style*/', read('style.css'))
                .replace('<!--@title-->', b['title']).replace('<!--@brand-->', b['brand']).replace('<!--@ver-->', version_badge(key, lang))
                .replace('<!--@nav-->', nav_html(key, lang))
                .replace('<!--@cover-->', cover).replace('<!--@legend-->', part('legend')).replace('<!--@sister-->', cs_toc_card(lang)).replace('<!--@footer-->', support_html(lang) + part('footer'))
                .replace('<!--@chapters-->', chapters)
                .replace('/*@data*/', 'window.__DATA__=' + data + ';window.__SITE__=' + json.dumps({'repo': SITE.get('repo', ''), 'lang': lang}) + ';')
                .replace('/*@engine*/', engine)
                .replace('/*@figs*/', figs))
    # 目录由章节标题自动生成
    toc = []
    for m in re.finditer(r'<(div class="partHead" id="([^"]+)" data-name="([^"]+)"|section class="ch" id="([^"]+)" data-toc="([^"]+)"(?: data-tag="([^"]*)")?)', chapters):
        if m.group(2):
            toc.append(f'<div class="part">{m.group(3)}</div>')
        else:
            n, t = m.group(5).split('|', 1)
            tag = m.group(6) or ''
            toc.append(f'<a href="#{m.group(4)}"><span class="n">{n}</span>{t}<span class="tag">{EN_TAGS.get(tag, tag) if en else tag}</span></a>')
    html = html.replace('<!--@toc-->', '\n'.join(toc))
    out = SRC.parent / ('en' if en else '') / b['out']
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding='utf-8')
    warn = ''
    if missing:
        warn += f'  缺英文正文 {len(missing)} 个文件'
    if js_miss:
        warn += f'  缺译字符串 {sum(js_miss.values())} 条'
    print(f'已生成 {out.relative_to(SRC.parent).as_posix()}  ({out.stat().st_size / 1024:.0f} KB){warn}')


if __name__ == '__main__':
    args = sys.argv[1:]
    langs = [a for a in args if a in ('zh', 'en')] or ['zh', 'en']
    keys = [a for a in args if a not in ('zh', 'en')] or NAV_ORDER
    for lang in langs:
        for k in keys:
            for kk in ([p['key'] for p in MAIN] if k == 'main' else [k]):
                build(kk, lang)
