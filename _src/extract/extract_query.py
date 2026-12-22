"""第 8 章示意：用真实的 ViT 特征当键和值，用某个区域的平均特征当一条查询，演示一条查询怎样读完整张图。
（Qwen-VL 的 256 条查询是训练得到的参数，这里只演示计算方式。）
输入：extract_vlm.py 在 DUMPFEAT 目录存下的 feat_cat.pt（逐行扫描顺序的各层 ViT 特征）。
用第 11 层：它已经按部位分组；第 23 层的图块特征彼此太相似，三条查询的权重都几乎均匀（结果一并导出作对照）。
打分用余弦相似度除以温度 0.1：直接点积的数值在 ±30 左右，softmax 会退化成只选一个图块。"""
import sys, os, math, torch
sys.path.insert(0, os.path.dirname(__file__))
from qw import r, save

FE = os.path.join(os.environ.get('DUMPFEAT', os.path.dirname(__file__)), 'feat_cat.pt')
TAU = 0.1
feats = torch.load(FE)


def prep(x):
    F = x.float().reshape(1024, -1)
    F = (F - F.mean(-1, keepdim=True)) / F.std(-1, keepdim=True)      # 逐 token LayerNorm（无仿射）
    return F / F.norm(dim=-1, keepdim=True)


regions = [('眼睛', '查询取两只眼睛所在图块特征的平均。', [(r_, c) for r_ in range(14, 18) for c in range(9, 13)] + [(r_, c) for r_ in range(15, 19) for c in range(17, 22)]),
           ('鼻子', '查询取鼻子周围图块特征的平均。', [(r_, c) for r_ in range(21, 24) for c in range(13, 16)]),
           ('背景', '查询取右上角背景图块特征的平均。', [(r_, c) for r_ in range(0, 5) for c in range(26, 32)])]
F, F23 = prep(feats['b11']), prep(feats['b23'])
items = []
for name, desc, rc in regions:
    idx = torch.tensor([r_ * 32 + c for r_, c in rc])
    q = F[idx].mean(0); q = q / q.norm()
    w = (F @ q / TAU).softmax(-1)
    out = w @ F
    q23 = F23[idx].mean(0); q23 = q23 / q23.norm()
    w23 = (F23 @ q23 / TAU).softmax(-1)
    top5 = float(w.sort(descending=True).values[:52].sum())
    items.append(dict(name=name + '查询', desc=desc, q=r(q[::4].tolist(), 4), w=r(w.tolist(), 6), out=r(out[::4].tolist(), 4), top5=round(top5, 4),
                      inreg=round(float(w[idx].sum()), 4), region=idx.tolist(), top5_23=round(float(w23.sort(descending=True).values[:52].sum()), 4)))
    print(name, 'top5%% %.2f  in-region %.2f  (layer23 top5%% %.2f)' % (top5, items[-1]['inreg'], items[-1]['top5_23']))
save('query.json', dict(n={'query': dict(items=items, tau=TAU, layer=11)}))
