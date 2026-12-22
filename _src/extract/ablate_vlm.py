"""第九章：遮挡实验。把一部分视觉 token 换成 256 个视觉 token 的平均向量（DeepStack 特征同样处理），看答案概率怎么变。
依赖 extract_vlm.py 存的 _grad_{v}.pt 和 grad_vlm.py 写进 vlm.json 的 sal。结果并入 data/vlm.json。"""
import sys, os, json, time, gc, random
sys.path.insert(0, os.path.dirname(__file__))
from qw import *

t0 = time.time()
model, proc, tok = load()
del model.model.visual
gc.collect()
HERE = os.path.dirname(__file__)
GD = os.environ.get('GRADDIR', HERE)
P = os.path.join(HERE, '..', 'data', 'vlm.json')
D = json.load(open(P, encoding='utf-8'))
# 中心 8×8 的 64 个视觉 token：猫脸、狗脸都在这一块
CENTER = [r * 16 + c for r in range(4, 12) for c in range(4, 12)]

for v in ('cat', 'dog'):
    d = torch.load(os.path.join(GD, f'_grad_{v}.pt'))
    e0, imask, ans = d['e'].float(), d['imask'], d['ans']
    vpos = imask.nonzero()[:, 0]
    ds0 = [f.float() for f in d['ds']]
    n = D['n'][f'vlm.{v}']
    sal = torch.tensor(n['sal'])
    top10 = (-sal).topk(10).indices.tolist()

    def run(drop):
        """drop：要换成平均向量的视觉 token 编号（0–255）"""
        e, ds = e0.clone(), [f.clone() for f in ds0]
        if drop:
            idx = torch.tensor(sorted(drop))
            e[vpos[idx]] = e0[vpos].mean(0)
            for f in ds:
                f[idx] = f.mean(0)
        o = llm_forward(model, e, d['pos'], deepstack=ds, vis_mask=imask)
        p = o['logits'][-1].softmax(-1)
        return round(float(p[ans]), 4)

    res = [dict(k='base', name='原图', p=run([]))]
    res.append(dict(k='drop_top', name='去掉梯度最大的 10 个', p=run(top10), idx=top10))
    rs = [run(random.Random(s).sample(range(256), 10)) for s in range(3)]
    res.append(dict(k='drop_rand', name='随机去掉 10 个（3 次平均）', p=round(sum(rs) / 3, 4), each=rs))
    res.append(dict(k='keep_top', name='只保留梯度最大的 10 个', p=run([i for i in range(256) if i not in top10]), idx=top10))
    res.append(dict(k='keep_center', name='只保留中央 8×8（脸）', p=run([i for i in range(256) if i not in CENTER]), idx=CENTER))
    res.append(dict(k='drop_center', name='去掉中央 8×8（脸）', p=run(CENTER), idx=CENTER))
    n['ablate'] = res
    print(v, [(x['name'], x['p']) for x in res], 'time %.1fs' % (time.time() - t0))

save('vlm.json', D)
print('done %.1fs' % (time.time() - t0))
