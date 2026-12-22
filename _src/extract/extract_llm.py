"""第一部分（语言模型）用到的真实张量：『小猫/小狗的叫声是』的完整前向、训练损失和逐步生成。"""
import sys, math, time
sys.path.insert(0, __import__('os').path.dirname(__file__))
from qw import *

t0 = time.time()
model, proc, tok = load()
emb = model.model.language_model.embed_tokens
LAYER, HEAD = [int(a) for a in sys.argv[1:3]] if len(sys.argv) > 2 else (None, None)
SUBJ = {'cat': '猫', 'dog': '狗'}
ANS = {'cat': '喵', 'dog': '汪'}
T, N = {}, {}


def ids_of(s):
    return tok(s, return_tensors='pt').input_ids[0]


def run(s):
    ids = ids_of(s)
    pos = torch.arange(len(ids))[None].expand(3, -1)
    return ids, llm_forward(model, emb(ids).float(), pos, keep_layers=range(28))


res = {}
for v, s in [('cat', '一只小猫的叫声是“'), ('dog', '一只小狗的叫声是“')]:
    ids, o = run(s)
    toks = [tok.decode([int(x)]) for x in ids]
    subj = next(i for i, t in enumerate(toks) if SUBJ[v] in t)
    res[v] = (ids, toks, subj, o)
    print(v, toks, ids.tolist(), 'subject index', subj)

# 选一个能清楚看到『是』去读主语的头：在两种句子里都把较大权重放在主语上
if LAYER is None:
    best = []
    for l in range(28):
        for hd in range(16):
            sc = min(float(res[v][3]['attn'][l][hd, -1, res[v][2]]) for v in res)
            best.append((sc, l, hd))
    best.sort(reverse=True)
    print('candidate heads (min weight on subject over cat/dog):', [(round(a, 3), l, hd) for a, l, hd in best[:12]])
    _, LAYER, HEAD = best[0]
KV = HEAD // 2
print('using layer', LAYER, 'head', HEAD, 'kv head', KV)

ans_ids = {v: ids_of(ANS[v])[0].item() for v in ANS}
for v, (ids, toks, subj, o) in res.items():
    d = o['detail'][LAYER]
    n = len(ids)
    pre = f'llm.{v}.'
    T[pre + 'x'] = q8(o['hidden'][0])                       # 嵌入向量
    T[pre + 'hin'] = q8(d['x'])                              # 该层输入
    T[pre + 'xn'] = q8(d['xn'])
    T[pre + 'q'] = q8(d['qr'][:, HEAD]); T[pre + 'k'] = q8(d['kr'][:, KV]); T[pre + 'v'] = q8(d['v'][:, KV])
    T[pre + 'qn'] = q8(d['qn'][:, HEAD]); T[pre + 'kn'] = q8(d['kn'][:, KV])
    T[pre + 'z'] = q8(d['z'][:, HEAD])
    T[pre + 'prod'] = q8(d['qr'][-1, HEAD][None] * d['kr'][:, KV])   # q_是 ⊙ k_j，逐元素乘
    # 第二章：最后一个位置穿过这一层的全过程
    last = {k: q8(d[k][-1]) for k in ['x', 'xn', 'o', 'h1', 'xn2', 'g', 'u', 'act', 'd', 'h']}
    for k, val in last.items():
        T[pre + 'L.' + k] = val
    T[pre + 'L.zall'] = q8(d['z'][-1].reshape(-1))          # 16 个头输出拼起来 2048
    T[pre + 'L.qraw'] = q8(d['q_raw'][-1].reshape(-1))      # 16×128
    T[pre + 'L.kraw'] = q8(d['k_raw'][-1].reshape(-1))      # 8×128
    T[pre + 'L.vall'] = q8(d['v'][-1].reshape(-1))          # 8×128
    # 每层每头，最后一个位置的注意力分布 [28,16,n]
    T[pre + 'attnlast'] = q8(torch.stack([a[:, -1, :] for a in o['attn']]), scale=1.0)
    # 逻辑透镜：每层末尾直接接输出层，看『喵』什么时候出现
    lens = []
    for l, hdn in enumerate(o['hidden']):
        with f32(model.model.language_model.norm):
            hf = model.model.language_model.norm(hdn[-1:])[0]
        lg = lm_head_logits(model, hf)
        p = lg.softmax(-1)
        lens.append(dict(top=[dict(t=tok.decode([int(i)]), p=round(float(p[i]), 4)) for i in p.topk(3).indices],
                         pa=round(float(p[ans_ids[v]]), 5), norm=round(float(hdn[-1].norm()), 2)))
    sc = d['scores'][HEAD, -1].tolist()
    N[f'llm.{v}'] = dict(
        toks=toks, ids=ids.tolist(), subj=subj, n=n,
        sum=r(float((d['qr'][-1, HEAD] * d['kr'][:, KV]).sum(-1)[subj])),
        scores=r(sc), w=r(d['p'][HEAD, -1].tolist()), wfull=r(d['p'][HEAD].tolist()),
        top=topk(tok, o['logits'][-1], 10, extra=[ans_ids['dog' if v == 'cat' else 'cat']]),
        lens=lens, xhead=r(o['hidden'][0][:, :6].tolist(), 3),
        qnorm=r(d['qr'][:, HEAD].norm(dim=-1).tolist(), 2), knorm=r(d['kr'][:, KV].norm(dim=-1).tolist(), 2),
        qn_last=r(d['qn'][-1, HEAD].tolist(), 5), kn_subj=r(d['kn'][subj, KV].tolist(), 5),   # 图 2.3 用全精度，免得 int8 误差让分数对不上
        resid=r([float(d[k][-1].norm()) for k in ['x', 'o', 'h1', 'd', 'h']], 2),
    )
N['llm.meta'] = dict(layer=LAYER, head=HEAD, kv=KV, vocab=151936, d=2048, dh=128, layers=28, heads=16, kvheads=8, ffn=6144,
                     inv_freq=r(model.model.language_model.rotary_emb.inv_freq.tolist(), 8))

# ---------- 第三章：训练损失（teacher forcing） ----------
def seq_losses(s, mask_from=0):
    ids = ids_of(s)
    pos = torch.arange(len(ids))[None].expand(3, -1)
    o = llm_forward(model, emb(ids).float(), pos)
    lg = o['logits']
    rows = []
    for i in range(len(ids) - 1):
        p = lg[i].softmax(-1)
        y = int(ids[i + 1])
        rows.append(dict(inp=tok.decode([int(ids[i])]), y=tok.decode([y]), py=round(float(p[y]), 5),
                         loss=round(-math.log(max(float(p[y]), 1e-12)), 4),
                         top=[dict(t=tok.decode([int(j)]), p=round(float(p[j]), 4)) for j in p.topk(3).indices],
                         m=1 if i + 1 >= mask_from else 0))
    return dict(toks=[tok.decode([int(x)]) for x in ids], ids=ids.tolist(), rows=rows)

N['train.pre'] = seq_losses('一只小猫的叫声是“喵”。')
for s0 in ['小猫的叫声是', '一只小猫的叫声是“']:
    i0 = ids_of(s0); o0 = llm_forward(model, emb(i0).float(), torch.arange(len(i0))[None].expand(3, -1))
    N.setdefault('train.raw', {})[s0] = topk(tok, o0['logits'][-1], 6)
chat = '<|im_start|>user\n小猫的叫声是什么？用一个字回答。<|im_end|>\n<|im_start|>assistant\n喵<|im_end|>'
cids = ids_of(chat)
ctoks = [tok.decode([int(x)]) for x in cids]
astart = max(i for i, t in enumerate(ctoks) if t == 'assistant') + 2   # 'assistant' 和换行之后
N['train.sft'] = seq_losses(chat, mask_from=astart)
print('sft tokens', ctoks, 'answer from', astart)

# ---------- 第四章：逐步生成 ----------
gen = []
ids = ids_of('一只小猫的叫声是“')
for step in range(6):
    pos = torch.arange(len(ids))[None].expand(3, -1)
    o = llm_forward(model, emb(ids).float(), pos)
    lg = o['logits'][-1]
    p = lg.softmax(-1)
    nxt = int(p.argmax())
    gen.append(dict(ctx=len(ids), top=[dict(t=tok.decode([int(j)]), p=round(float(p[j]), 4)) for j in p.topk(5).indices], pick=tok.decode([nxt])))
    if step == 0:
        tv, ti = lg.topk(40)
        N['gen.logits'] = dict(t=[tok.decode([int(j)]) for j in ti], lg=r(tv.tolist(), 3))
    ids = torch.cat([ids, torch.tensor([nxt])])
N['gen.steps'] = gen
print('generated:', ''.join(g['pick'] for g in gen))

save('llm.json', dict(t=T, n=N))
print('done %.1fs' % (time.time() - t0))
