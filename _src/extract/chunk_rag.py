"""第 17 章「文本块怎么切」用的真实向量：同一份两页的诊所手册，按六种方式切块，用 bge-small-zh-v1.5 编码并对查询打分。
编码器复用 embed_rag.py 的纯 numpy 实现（CLS 池化 + L2 归一化）。输出 data/chunk.json。
用法：python _src/extract/chunk_rag.py"""
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_rag import load_st, encode, tokenize, SNAP, QI  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'data' / 'chunk.json'
HEADER, FOOT = '安心宠物医院 · 客户手册', '第 {} 页 / 共 2 页'
TITLE = '幼犬疫苗与预约须知'
SECTIONS = [
    ('一、核心疫苗', ['幼犬的核心疫苗包括犬瘟热、细小病毒和腺病毒三种，通常做成联苗一起接种。',
                '首针一般在 6 到 8 周龄接种，接种前需要体检，确认没有发烧和腹泻。']),
    ('二、接种间隔', ['首针之后每隔 3 到 4 周加强一针，一共三针。',
                '第三针应在 16 周龄以后完成，否则母源抗体可能干扰免疫效果。']),
    ('三、狂犬病疫苗', ['狂犬病疫苗单独接种，第一针在 12 周龄以后，一年后加强一次。']),
    ('四、接种后注意', ['接种后请在医院观察 30 分钟。', '当天不要洗澡，三天内避免剧烈运动。',
                 '如果出现面部肿胀、呕吐或精神萎靡，请立即联系医院。']),
    ('五、预约与取消', ['疫苗门诊周六上午开放，需要至少提前一天预约。', '取消请在预约时间前 2 小时操作。']),
]
BREAK_AT = '首针之后每隔 3 到'               # 第 1 页在这几个字之后结束：答案「3 到 4 周」被换页拆开
QUERIES = [('幼犬第二针疫苗什么时候打？', '3 到 4 周'), ('打完疫苗当天可以洗澡吗？', '当天不要洗澡'), ('周六能约打疫苗吗？', '周六上午开放')]
SIZE, OVER = 48, 12                        # 演示用的小块：真实文档常用 300–800 token


def clean_text():
    """清洗后的正文：标题行单独一行，段落之间空一行"""
    parts = [TITLE]
    for head, sents in SECTIONS:
        parts.append(head + '\n' + ''.join(sents))
    return '\n\n'.join(parts)


def raw_pages():
    """模拟 PDF 逐页抽取：每页有页眉页脚，第二节的一句话被换页截断"""
    body = clean_text()
    i = body.index(BREAK_AT) + len(BREAK_AT)
    p1, p2 = body[:i], body[i:]
    return [HEADER + '\n' + p1 + '\n' + FOOT.format(1), HEADER + '\n' + p2 + '\n' + FOOT.format(2)]


def naive_join(pages):
    return '\n'.join(pages)


def fixed(text, size, over=0):
    step, out, s = size - over, [], 0
    while s < len(text):
        out.append((s, min(len(text), s + size)))
        if s + size >= len(text):
            break
        s += step
    return out


def recursive(text, maxlen, seps=('\n\n', '\n', '。', '，')):
    """按分隔符的优先级递归切开，再把相邻的小片段合并到不超过 maxlen"""
    def split(a, b, k):
        if b - a <= maxlen or k == len(seps):
            return [(a, b)]
        sep, pieces, s = seps[k], [], a
        while True:
            j = text.find(sep, s, b)
            if j < 0:
                pieces.append((s, b)); break
            pieces.append((s, j + len(sep))); s = j + len(sep)
            if s >= b:
                break
        out = []
        for p in pieces:
            out += split(p[0], p[1], k + 1) if p[1] - p[0] > maxlen else [p]
        return out
    pieces, merged = split(0, len(text), 0), []
    for a, b in pieces:
        if merged and b - merged[-1][0] <= maxlen and '\n\n' not in text[merged[-1][1] - 2:merged[-1][1]]:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if text[a:b].strip()]


def strip_span(text, a, b):
    while a < b and text[a] in '\n ':
        a += 1
    while b > a and text[b - 1] in '\n ':
        b -= 1
    return a, b


def main():
    W = load_st(SNAP / 'model.safetensors')
    W = {k.removeprefix('bert.'): v for k, v in W.items()}
    enc = lambda t: encode(W, t)[0]
    body = clean_text()
    Q = [enc(QI + q) for q, _ in QUERIES]

    def score(chunks, prefix=None):
        """chunks: [(文本, 起, 止)]；返回每个块对每个查询的余弦相似度"""
        E = np.stack([enc((prefix[i] if prefix else '') + c[0]) for i, c in enumerate(chunks)])
        return [[round(float(x), 4) for x in E @ q] for q in Q]

    def pack(name, spans, prefix=None):
        cs = []
        for a, b in spans:
            a, b = strip_span(body, a, b)
            cs.append((body[a:b], a, b))
        sims = score(cs, prefix)
        res = {'k': name, 'chunks': [{'t': t, 'a': a, 'b': b, 'n': len(tokenize(t)) - 2} for t, a, b in cs], 'sim': sims}
        if prefix:
            res['prefix'] = prefix
        for qi, (q, ans) in enumerate(QUERIES):
            top = int(np.argmax(sims[qi]))
            print(f'{name:8s} {q[:8]} top={top} {sims[qi][top]:.3f} 完整={ans in cs[top][0]}  {cs[top][0][:30]!r}')
        return res

    out = {'title': TITLE, 'header': HEADER, 'body': body, 'queries': [{'q': q, 'ans': a} for q, a in QUERIES],
           'size': SIZE, 'over': OVER}

    # 1. 换页：页眉页脚混进句子中间
    pages = raw_pages()
    out['pages'] = [{'t': x} for x in pages]
    raw = naive_join(pages)
    out['raw'] = raw
    rs = fixed(raw, SIZE)
    out['raw_chunks'] = [{'t': raw[a:b], 'a': a, 'b': b} for a, b in rs]
    print('朴素抽取后固定切块，含答案的块：', [i for i, (a, b) in enumerate(rs) if '3 到 4 周' in raw[a:b]])

    # 2–3. 固定长度，有无重叠
    S = {}
    S['fixed'] = pack('固定长度', fixed(body, SIZE))
    S['overlap'] = pack('固定+重叠', fixed(body, SIZE, OVER))
    # 4. 递归分隔符
    S['recursive'] = pack('递归分隔符', recursive(body, 64))
    # 5. 按标题切 + 标题路径
    sec_spans, prefix = [], []
    for head, _ in SECTIONS:
        a = body.index(head); b = body.find('\n\n', a); b = len(body) if b < 0 else b
        sec_spans.append((a, b)); prefix.append(f'{TITLE} > ')
    S['section'] = pack('按标题', sec_spans)
    S['section_path'] = pack('标题路径', sec_spans, prefix)

    # 6. 语义切分：句子向量，相邻相似度低于阈值处断开
    sents = []
    for head, ss in SECTIONS:
        for s in ss:
            a = body.index(s); sents.append((a, a + len(s), head))
    SV = [enc(body[a:b]) for a, b, _ in sents]
    adj = [round(float(SV[i] @ SV[i + 1]), 4) for i in range(len(SV) - 1)]
    thr = float(np.percentile(adj, 35))
    cuts = [i + 1 for i, v in enumerate(adj) if v < thr]
    groups, s0 = [], 0
    for c in cuts + [len(sents)]:
        groups.append((sents[s0][0], sents[c - 1][1])); s0 = c
    S['semantic'] = pack('语义切分', groups)
    out['sents'] = [{'t': body[a:b], 'a': a, 'b': b, 'sec': hd} for a, b, hd in sents]
    out['adj'] = adj
    out['thr'] = round(thr, 4)

    # 7. 小块检索、大块返回：句子（带标题路径）打分，返回所在的整节
    SP = [enc(f'{TITLE} > {hd} > ' + body[a:b]) for a, b, hd in sents]
    sent_sims = [[round(float(v @ q), 4) for v in SP] for q in Q]
    out['small2big'] = {'sim': sent_sims, 'parent': [[i for i, (hd, _) in enumerate(SECTIONS) if hd == s[2]][0] for s in sents]}
    for qi, (q, ans) in enumerate(QUERIES):
        top = int(np.argmax(sent_sims[qi]))
        print(f'小块→大块 {q[:8]} 句 {top} {sent_sims[qi][top]:.3f} → 节 {out["small2big"]["parent"][top]}')
    out['strategies'] = S
    out['sections'] = [{'h': hd, 't': ''.join(ss)} for hd, ss in SECTIONS]
    OUT.write_text(json.dumps({'n': {'chunk': out}}, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print('写入', OUT, OUT.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
