"""第 17 章 RAG 用的真实向量：本机 BAAI/bge-small-zh-v1.5（BERT，4 层，512 维），纯 numpy 前向。
不依赖 torch：手动解析 safetensors，手写 WordPiece 分词。CLS 池化 + L2 归一化，与 sentence-transformers 配置一致。
输出 data/rag.json。用法：python 新版/_src/extract/embed_rag.py"""
import json, math, struct, unicodedata
from pathlib import Path
import numpy as np

SNAP = next((Path.home() / '.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots').iterdir())
OUT = Path(__file__).resolve().parents[1] / 'data' / 'rag.json'
QI = '为这个句子生成表示以用于检索相关文章：'      # bge-zh 官方建议的短查询指令

DOCS = [
    ('疫苗', '幼犬的核心疫苗一般从 6 到 8 周龄开始接种，之后每隔 2 到 4 周加强一次，直到 16 周龄或更晚。'),
    ('狂犬', '狂犬病疫苗通常在幼犬 12 到 16 周龄时接种第一针，之后按当地规定定期加强。'),
    ('品种', '德国牧羊犬是大型工作犬，精力旺盛，成年后每天需要较长时间的运动和训练。'),
    ('猫苗', '猫的核心疫苗包括猫瘟（猫泛白细胞减少症）、猫杯状病毒和猫疱疹病毒三种。'),
    ('驱虫', '幼犬从 2 周龄左右开始体内驱虫，此后按兽医建议定期重复。'),
    ('观察', '接种疫苗后应留意是否出现面部肿胀、呕吐等过敏反应，当天避免洗澡和剧烈运动。'),
    ('预约', '本院周六上午可预约疫苗接种，需至少提前一天预约；取消请在预约时间前 2 小时操作。'),
    ('喂养', '幼犬每天喂三到四次，六月龄以后可以逐渐减少到每天两次。'),
]
QUERIES = ['德国牧羊犬幼犬第二针疫苗什么时候打？', '小狗打针要隔多久', '周六上午可以预约打疫苗吗', '幼犬疫苗第二针间隔', '幼犬疫苗接种时间表']


def load_st(p):
    b = p.read_bytes(); n = struct.unpack('<Q', b[:8])[0]; hd = json.loads(b[8:8 + n]); base = 8 + n
    W = {}
    for k, v in hd.items():
        if k == '__metadata__': continue
        s, e = v['data_offsets']
        W[k] = np.frombuffer(b[base + s:base + e], dtype={'F32': np.float32, 'I64': np.int64}[v['dtype']]).reshape(v['shape'])
    return W


VOCAB = {t: i for i, t in enumerate((SNAP / 'vocab.txt').read_text(encoding='utf-8').split('\n')) if t}


def is_cjk(c):
    cp = ord(c)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def is_punc(c):
    cp = ord(c)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126: return True
    return unicodedata.category(c).startswith('P')


def basic(text):
    out, cur = [], ''
    for c in text:
        if c.isspace():
            if cur: out.append(cur); cur = ''
        elif is_cjk(c) or is_punc(c):
            if cur: out.append(cur); cur = ''
            out.append(c)
        else: cur += c
    if cur: out.append(cur)
    return out


def wordpiece(w):
    if w in VOCAB: return [w]
    toks, s = [], 0
    while s < len(w):
        e, sub = len(w), None
        while s < e:
            piece = ('##' if s else '') + w[s:e]
            if piece in VOCAB: sub = piece; break
            e -= 1
        if sub is None: return ['[UNK]']
        toks.append(sub); s = e
    return toks


def tokenize(text):
    return ['[CLS]'] + [p for w in basic(text) for p in wordpiece(w)] + ['[SEP]']


def ln(x, g, b, eps=1e-12):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


ERF = np.vectorize(math.erf)


def encode(W, text):
    toks = tokenize(text); ids = [VOCAB.get(t, VOCAB['[UNK]']) for t in toks]; L = len(ids)
    p = 'embeddings.'
    x = W[p + 'word_embeddings.weight'][ids] + W[p + 'position_embeddings.weight'][:L] + W[p + 'token_type_embeddings.weight'][0]
    x = ln(x, W[p + 'LayerNorm.weight'], W[p + 'LayerNorm.bias']).astype(np.float64)
    H, D = 8, 64
    for l in range(4):
        q = f'encoder.layer.{l}.'
        lin = lambda h, n: h @ W[q + n + '.weight'].T.astype(np.float64) + W[q + n + '.bias']
        Q = lin(x, 'attention.self.query').reshape(L, H, D).transpose(1, 0, 2)
        K = lin(x, 'attention.self.key').reshape(L, H, D).transpose(1, 0, 2)
        V = lin(x, 'attention.self.value').reshape(L, H, D).transpose(1, 0, 2)
        s = Q @ K.transpose(0, 2, 1) / math.sqrt(D); s -= s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
        z = (a @ V).transpose(1, 0, 2).reshape(L, H * D)
        x = ln(x + lin(z, 'attention.output.dense'), W[q + 'attention.output.LayerNorm.weight'], W[q + 'attention.output.LayerNorm.bias'])
        m = lin(x, 'intermediate.dense'); m = 0.5 * m * (1 + ERF(m / math.sqrt(2)))
        x = ln(x + lin(m, 'output.dense'), W[q + 'output.LayerNorm.weight'], W[q + 'output.LayerNorm.bias'])
    e = x[0]
    return e / np.linalg.norm(e), toks


def main():
    W = load_st(SNAP / 'model.safetensors')
    W = {k.removeprefix('bert.'): v for k, v in W.items()}
    D = [encode(W, t) for _, t in DOCS]
    Q = [encode(W, QI + q) for q in QUERIES]
    Qraw = [encode(W, q) for q in QUERIES]
    E = np.stack([d[0] for d in D])
    res = {'docs': [{'k': k, 't': t, 'ntok': len(D[i][1])} for i, (k, t) in enumerate(DOCS)], 'queries': []}
    for qi, q in enumerate(QUERIES):
        s = E @ Q[qi][0]; s2 = E @ Qraw[qi][0]
        res['queries'].append({'q': q, 'toks': Q[qi][1], 'sim': [round(float(x), 4) for x in s], 'sim_noinst': [round(float(x), 4) for x in s2],
                               'vec': [round(float(x), 4) for x in Q[qi][0]]})
        print(q, [f'{DOCS[i][0]}:{s[i]:.3f}' for i in np.argsort(-s)])
    res['dvec'] = [[round(float(x), 4) for x in d[0]] for d in D]
    res['dtoks'] = [d[1] for d in D]
    OUT.write_text(json.dumps({'n': {'rag': res}}, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print('写入', OUT, OUT.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
