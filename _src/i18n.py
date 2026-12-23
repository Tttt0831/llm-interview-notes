"""英文版：把图解脚本里的中文字符串字面量替换成英文。中文源文件保持不动，英文页在构建时生成。
译文存放在 _src/en/strings/<名字>.json，每条 {哈希: {"zh": 原文, "en": 译文}}，哈希取自原文，原文一改就会显示为缺译。
用法：
  python _src/i18n.py todo [文件名片段...]   列出缺译的字面量（带行号和所在代码行）
  python _src/i18n.py add 文件.json           合并新译文：{"<名字>": {"<哈希>": "译文", ...}, ...}
  python _src/i18n.py stat                    各文件缺译数量
"""
import sys, re, json, hashlib
from pathlib import Path

SRC = Path(__file__).resolve().parent
STR_DIR = SRC / 'en' / 'strings'
NEED = re.compile(r'[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]')
JS_FILES = ['engine.js', 'figs/*.js', 'books/vla/figs/*.js', 'books/videogen/figs/*.js']
REGEX_PREV = set('(,=:[!&|?{};+-*%<>~^') | {''}


def literals(js):
    """顶层字符串字面量：[(起, 止, 引号, 内容)]，起止含引号。模板字符串整体算一个。"""
    out, i, n = [], 0, len(js)
    prev = ''                               # 上一个非空白字符，用来区分除号和正则

    def skip_string(i, q):
        i += 1
        while i < n:
            c = js[i]
            if c == '\\':
                i += 2
                continue
            if c == q:
                return i + 1
            if q == '`' and js.startswith('${', i):
                i = skip_code(i + 2, '}')
                continue
            i += 1
        raise ValueError('字符串没有结束')

    def skip_code(i, end):
        depth, p = 0, ''
        while i < n:
            c = js[i]
            if c in '\'"`':
                i = skip_string(i, c)
                p = 'x'
                continue
            if js.startswith('//', i):
                i = js.index('\n', i)
                continue
            if js.startswith('/*', i):
                i = js.index('*/', i) + 2
                continue
            if c == '{':
                depth += 1
            elif c == '}':
                if depth == 0 and end == '}':
                    return i + 1
                depth -= 1
            if not c.isspace():
                p = c
            i += 1
        return i

    while i < n:
        c = js[i]
        if c in '\'"`':
            j = skip_string(i, c)
            out.append((i, j, c, js[i + 1:j - 1]))
            i, prev = j, 'x'
            continue
        if js.startswith('//', i):
            k = js.find('\n', i)
            i = n if k < 0 else k
            continue
        if js.startswith('/*', i):
            i = js.index('*/', i) + 2
            continue
        if c == '/' and (prev in REGEX_PREV or re.search(r'\b(return|typeof|case)\s*$', js[max(0, i - 12):i])):
            j, cls = i + 1, False                     # 正则字面量
            while j < n:
                d = js[j]
                if d == '\\':
                    j += 2
                    continue
                if d == '[':
                    cls = True
                elif d == ']':
                    cls = False
                elif d == '/' and not cls:
                    break
                elif d == '\n':
                    break
                j += 1
            out.append((i, j + 1, '/', js[i + 1:j]))   # 正则也收录：网络名字靠它匹配组件
            i, prev = j + 1, 'x'
            continue
        if not c.isspace():
            prev = c
        i += 1
    return [x for x in out if NEED.search(x[3])]


def hid(s):
    return hashlib.sha1(s.encode('utf-8')).hexdigest()[:8]


def store_name(rel):
    p = Path(rel)
    if p.parts[0] == 'books':
        return f'{p.parts[1]}.{p.stem}'
    return p.stem if len(p.parts) == 1 else f'{p.parts[0]}.{p.stem}'


def load_store(name):
    f = STR_DIR / f'{name}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


def save_store(name, d, order):
    pos = {h: k for k, h in enumerate(order)}
    d = dict(sorted(d.items(), key=lambda kv: pos.get(kv[0], 1e9)))
    STR_DIR.mkdir(parents=True, exist_ok=True)
    (STR_DIR / f'{name}.json').write_text(json.dumps(d, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def skip_expr(s, i):
    """s[i:] 是模板字符串里 ${ 之后的代码，返回匹配的 } 之后的位置（代码里可以再嵌套字符串和模板）"""
    depth = 0
    while i < len(s):
        c = s[i]
        if c in '\'"':
            i += 1
            while i < len(s) and s[i] != c:
                i += 2 if s[i] == '\\' else 1
        elif c == '`':
            i += 1
            while i < len(s) and s[i] != '`':
                if s[i] == '\\':
                    i += 2
                    continue
                if s.startswith('${', i):
                    i = skip_expr(s, i + 2)
                    continue
                i += 1
        elif c == '{':
            depth += 1
        elif c == '}':
            if depth == 0:
                return i + 1
            depth -= 1
        i += 1
    return i


def escape(v, q):
    """译文里出现的引号自动转义；已转义的保持不变。模板里 ${…} 的代码原样保留。正则原样使用"""
    if q == '/':
        return v
    out, i = [], 0
    while i < len(v):
        c = v[i]
        if c == '\\' and i + 1 < len(v):
            out.append(v[i:i + 2])
            i += 2
            continue
        if q == '`' and v.startswith('${', i):
            j = skip_expr(v, i + 2)
            out.append(v[i:j])
            i = j
            continue
        if c == q and q != '`':
            out.append('\\' + c)
        elif c == '`' and q == '`':
            out.append('\\`')
        elif c == '\n' and q != '`':
            out.append('\\n')
        else:
            out.append(c)
        i += 1
    return ''.join(out)


def translate(rel, js):
    """返回 (英文源码, 缺译条数)。缺译的保留中文。"""
    st = load_store(store_name(rel))
    parts, last, miss = [], 0, 0
    for a, b, q, body in literals(js):
        e = st.get(hid(body))
        if e is None or e.get('en') is None:
            miss += 1
            continue
        parts += [js[last:a + 1], escape(e['en'], q)]
        last = b - 1
    parts.append(js[last:])
    return ''.join(parts), miss


def js_files(filt=()):
    fs = []
    for pat in JS_FILES:
        fs += sorted(SRC.glob(pat))
    rels = [f.relative_to(SRC).as_posix() for f in fs]
    return [r for r in rels if not filt or any(w in r for w in filt)]


def cmd_todo(filt):
    for rel in js_files(filt):
        js = (SRC / rel).read_text(encoding='utf-8')
        st = load_store(store_name(rel))
        lines = js.split('\n')
        seen, rows = set(), {}
        for a, b, q, body in literals(js):
            h = hid(body)
            if h in seen or (h in st and st[h].get('en') is not None):
                continue
            seen.add(h)
            ln = js.count('\n', 0, a)
            rows.setdefault(ln, []).append((h, body))
        if not rows:
            continue
        print(f'==== {store_name(rel)}  ({rel})  缺 {len(seen)}')
        for ln in sorted(rows):
            code = lines[ln].strip()
            print(f'L{ln + 1}: {code[:160]}{"…" if len(code) > 160 else ""}')
            for h, body in rows[ln]:
                print(f'  [{h}] {body}')


def cmd_add(path):
    add = json.loads(Path(path).read_text(encoding='utf-8'))
    for name, items in add.items():
        rel = next((r for r in js_files() if store_name(r) == name), None)
        if rel is None:
            print('未知文件', name)
            continue
        js = (SRC / rel).read_text(encoding='utf-8')
        lits = literals(js)
        zh = {hid(x[3]): x[3] for x in lits}
        st = load_store(name)
        bad = [h for h in items if h not in zh]
        for h, en in items.items():
            if h in zh:
                st[h] = {'zh': zh[h], 'en': en}
        save_store(name, st, [hid(x[3]) for x in lits])
        print(f'{name}: 合并 {len(items) - len(bad)} 条' + (f'，未知哈希 {bad}' if bad else ''))


def cmd_stat():
    tot = 0
    for rel in js_files():
        js = (SRC / rel).read_text(encoding='utf-8')
        _, miss = translate(rel, js)
        uniq = len({hid(x[3]) for x in literals(js)})
        st = load_store(store_name(rel))
        left = len({hid(x[3]) for x in literals(js)} - {h for h, e in st.items() if e.get('en') is not None})
        tot += left
        print(f'{store_name(rel):24s} 共 {uniq:4d}  缺 {left:4d}')
    print('合计缺译', tot)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] == 'stat':
        cmd_stat()
    elif a[0] == 'todo':
        cmd_todo(a[1:])
    elif a[0] == 'add':
        cmd_add(a[1])
