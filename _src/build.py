"""把 _src 下的样式、引擎、图解、章节和数据打包成可离线打开的 HTML。
主线分为 6 页，另有组件图鉴附录、VLA 和 VideoGen 两册，输出到仓库根目录：
  index.html（语言模型 + 封面）  vlm.html  rl.html  agent.html  improve.html  infra.html  components.html（附录：组件图鉴）  vla.html  videogen.html
站点配置（仓库地址、giscus 评论区、赞赏码）在 _src/site.json，留空则不显示对应部分。
用法：python 新版/_src/build.py [main|vla|videogen|llm|vlm|rl|agent|improve|infra|comp ...]   不带参数时全部生成
主线的章节文件按文件名首位数字分页（0x → 组件图鉴，1x → 第一部分 … 6x → 第六部分）；每页只嵌入它用到的数据。
"""
from pathlib import Path
import json, re, base64, sys

SRC = Path(__file__).resolve().parent
ALL_IMG = '*'
MAIN = [  # key, 输出文件, 顶栏名, 页标题, 章节前缀, 数据文件, 图片
    dict(key='llm', out='index.html', nav='语言模型', name='Ⅰ 语言模型', prefix='1', data=['llm'], img=[]),
    dict(key='vlm', out='vlm.html', nav='视觉语言模型', name='Ⅱ 视觉语言模型', prefix='2', data=['llm', 'vlm', 'query'], img=ALL_IMG),
    dict(key='rl', out='rl.html', nav='强化学习', name='Ⅲ 强化学习后训练', prefix='3', data=['llm', 'vlm'], img=['cat512', 'dog512']),
    dict(key='agent', out='agent.html', nav='Agent', name='Ⅳ Agent', prefix='4', data=['rag'], img=['cat512', 'dog512']),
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


def read(p):
    return (SRC / p).read_text(encoding='utf-8')


SITE = json.loads(read('site.json'))


def support_html():
    """每页末尾：赞赏码 + 反馈说明 + giscus 评论区（配置为空时不显示对应部分）"""
    g = SITE.get('giscus') or {}
    has_g = all(g.get(k) for k in ('repo', 'repoId', 'category', 'categoryId'))
    fb = []
    if SITE.get('repo'):
        fb.append('点各章标题右侧的「反馈本章」提交 Issue')
    if has_g:
        fb.append('在线阅读时在下方评论区留言')
    fbtxt = f'<p>发现错误、哪里没讲清楚：{"，或".join(fb)}。</p>' if fb else ''
    img = f'<img src="{SITE["donate"]}" alt="微信赞赏码" width="180" height="180" loading="lazy">' if SITE.get('donate') else ''
    giscus = ('<div class="giscus-wrap"><template><script src="https://giscus.app/client.js" '
              f'data-repo="{g["repo"]}" data-repo-id="{g["repoId"]}" data-category="{g["category"]}" data-category-id="{g["categoryId"]}" '
              'data-mapping="pathname" data-strict="1" data-reactions-enabled="1" data-emit-metadata="0" data-input-position="top" '
              'data-theme="light" data-lang="zh-CN" crossorigin="anonymous" async></script></template></div>') if has_g else ''
    return (f'<section class="support" id="support"><div class="support-box"><div class="support-text">'
            f'<h3>觉得有用？</h3><p>这份讲义开源、免费。如果它帮你准备了面试，或者弄懂了某个机制，欢迎微信扫码赞赏，金额随意，用来支持后续的更新。</p>{fbtxt}'
            f'</div>{img}</div>{giscus}</section>')


def load_data(files, imgs):
    data = {'t': {}, 'img': {}, 'n': {}}
    for name in files:
        d = json.loads(read(f'data/{name}.json'))
        for k in data:
            data[k].update(d.get(k, {}))
    for f in sorted((SRC / 'data' / 'img').glob('*')):
        if imgs == ALL_IMG or f.stem in imgs:
            mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp'}[f.suffix]
            data['img'][f.stem] = f'data:{mime};base64,' + base64.b64encode(f.read_bytes()).decode()
    return data


def nav_html(cur):
    out = []
    for k in NAV_ORDER:
        v = BOOKS[k]
        if k == 'vla':
            out.append('<span class="sep"></span>')
        out.append(f'<a{" class=\"on\"" if k == cur else ""} href="{"#top" if k == cur else v["out"]}">{v["nav"]}</a>')
    return ''.join(out)


def build(key):
    b = BOOKS[key]
    page = read('page.html')
    files = sorted((SRC / b['chapters']).glob('*.html'))
    if 'prefix' in b:
        files = [f for f in files if f.name.startswith(b['prefix'])]
    chapters = ''.join(read(f.relative_to(SRC)) for f in files)
    if 'prefix' in b:                              # 主线各页末尾：上一部分 / 下一部分
        i = [p['key'] for p in MAIN].index(key)
        prv = f'<a href="{MAIN[i - 1]["out"]}">← {MAIN[i - 1]["name"]}</a>' if i else '<span></span>'
        nxt = f'<a href="{MAIN[i + 1]["out"]}">{MAIN[i + 1]["name"]} →</a>' if i + 1 < len(MAIN) else '<span></span>'
        chapters += f'<nav class="pager">{prv}{nxt}</nav>'
    figs = ''
    for pat in b['figs']:
        for f in sorted(SRC.glob(pat)):
            figs += f.read_text(encoding='utf-8')
    data = json.dumps(load_data(b['data'], b['img']), ensure_ascii=False, separators=(',', ':'))
    part = lambda n: read(f'{b["parts"]}/{n}.html') if (SRC / b['parts'] / f'{n}.html').exists() else ''
    cover = part('cover') if b.get('cover', True) else ''
    html = (page.replace('/*@style*/', read('style.css'))
                .replace('<!--@title-->', b['title']).replace('<!--@brand-->', b['brand']).replace('<!--@nav-->', nav_html(key))
                .replace('<!--@cover-->', cover).replace('<!--@legend-->', part('legend')).replace('<!--@footer-->', support_html() + part('footer'))
                .replace('<!--@chapters-->', chapters)
                .replace('/*@data*/', 'window.__DATA__=' + data + ';window.__SITE__=' + json.dumps({'repo': SITE.get('repo', '')}) + ';')
                .replace('/*@engine*/', read('engine.js'))
                .replace('/*@figs*/', figs))
    # 目录由章节标题自动生成
    toc = []
    for m in re.finditer(r'<(div class="partHead" id="([^"]+)" data-name="([^"]+)"|section class="ch" id="([^"]+)" data-toc="([^"]+)"(?: data-tag="([^"]*)")?)', chapters):
        if m.group(2):
            toc.append(f'<div class="part">{m.group(3)}</div>')
        else:
            n, t = m.group(5).split('|', 1)
            toc.append(f'<a href="#{m.group(4)}"><span class="n">{n}</span>{t}<span class="tag">{m.group(6) or ""}</span></a>')
    html = html.replace('<!--@toc-->', '\n'.join(toc))
    out = SRC.parent / b['out']
    out.write_text(html, encoding='utf-8')
    print(f'已生成 {out}  ({out.stat().st_size / 1024:.0f} KB)')


if __name__ == '__main__':
    keys = sys.argv[1:] or NAV_ORDER
    for k in keys:
        for kk in ([p['key'] for p in MAIN] if k == 'main' else [k]):
            build(kk)
