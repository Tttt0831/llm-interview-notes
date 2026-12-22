"""第九章的『梯度 × 输入』显著图：答案 token 的损失对每个视觉 token 输入的敏感度。
先跑 extract_vlm.py（它把语言模型的输入存成 _grad_{cat,dog}.pt），再跑本脚本，结果并入 data/vlm.json。

内存只够放下 bf16 权重，而 bf16 的反向传播在这台 CPU 上极慢，所以逐层做：
先无梯度前向一遍，只存每层的输入；再从最后一层往回，每次把一层临时转成 fp32，
从存下的输入重算这一层并反向，把梯度传给上一层（即逐层的梯度检查点）。"""
import sys, os, json, time, gc, math
sys.path.insert(0, os.path.dirname(__file__))
from qw import *

t0 = time.time()
model, proc, tok = load()
del model.model.visual                      # 只需要语言模型
gc.collect()
lm = model.model.language_model
W = lm.embed_tokens.weight                  # 词表矩阵与输出头共享 [151936, 2048] bf16
HERE = os.path.dirname(__file__)
GD = os.environ.get('GRADDIR', HERE)
P = os.path.join(HERE, '..', 'data', 'vlm.json')
D = json.load(open(P, encoding='utf-8'))


def layer_fwd(layer, h, cos, sin, mask):
    """与 qw.llm_forward 相同的单层计算（可求导）"""
    a, L = layer.self_attn, h.shape[1]
    xn = layer.input_layernorm(h)
    qn = a.q_norm(a.q_proj(xn).view(1, L, 16, 128)).transpose(1, 2)
    kn = a.k_norm(a.k_proj(xn).view(1, L, 8, 128)).transpose(1, 2)
    v = a.v_proj(xn).view(1, L, 8, 128).transpose(1, 2)
    qr, kr = apply_rotary_pos_emb(qn, kn, cos, sin)
    p = (qr @ kr.repeat_interleave(2, dim=1).transpose(-1, -2) / math.sqrt(128) + mask).softmax(-1)
    z = p @ v.repeat_interleave(2, dim=1)
    h1 = h + a.o_proj(z.transpose(1, 2).reshape(1, L, 2048))
    xn2 = layer.post_attention_layernorm(h1)
    return h1 + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(xn2)) * layer.mlp.up_proj(xn2))


for v in ('cat', 'dog'):
    d = torch.load(os.path.join(GD, f'_grad_{v}.pt'))
    e, imask, ans = d['e'].float(), d['imask'], d['ans']
    L = e.shape[0]
    with f32(lm.rotary_emb):
        cos, sin = lm.rotary_emb(e[None], d['pos'][:, None, :])
    cos, sin = cos.float(), sin.float()
    mask = torch.full((L, L), float('-inf')).triu(1)
    # 1) 无梯度前向，存每层输入
    hs, h = [], e[None]
    with torch.no_grad():
        for i, layer in enumerate(lm.layers):
            hs.append(h)
            with f32(layer):
                h = layer_fwd(layer, h, cos, sin, mask)
            if i < len(d['ds']):                              # DeepStack：加到视觉位置（常数，不影响梯度传递）
                h = h.clone(); h[0, imask] += d['ds'][i].float()
    # 2) 输出头与损失：只对最后一个位置；按块算 logits，避免整张 fp32 词表
    hl = h.detach().requires_grad_(True)
    with f32(lm.norm):
        hf = lm.norm(hl)[0, -1]
    with torch.no_grad():
        logits = torch.cat([hf.detach() @ W[i:i + 16384].float().T for i in range(0, W.shape[0], 16384)])
        pr = logits.softmax(-1)
        loss = -torch.log(pr[ans])
        pr[ans] -= 1                                          # dloss/dlogits = p − onehot
        ghf = sum(pr[i:i + 16384] @ W[i:i + 16384].float() for i in range(0, W.shape[0], 16384))
    hf.backward(ghf)
    g = hl.grad
    # 3) 逐层往回
    for i in range(len(lm.layers) - 1, -1, -1):
        x = hs[i].detach().requires_grad_(True)
        with f32(lm.layers[i]):
            y = layer_fwd(lm.layers[i], x, cos, sin, mask)
            y.backward(g)
        g = x.grad
        hs[i] = None
    g = g[0]
    sal = (g * e)[imask].sum(-1)                              # 梯度 × 输入：负值 = 这个 token 让答案更可能
    gn = g[imask].norm(dim=-1)
    n = D['n'][f'vlm.{v}']
    n['sal'] = r(sal.tolist(), 6)
    n['gnorm'] = r(gn.tolist(), 6)
    n['loss'] = round(float(loss), 4)
    print(v, 'loss %.4f  p=%.4f' % (float(loss), math.exp(-float(loss))), 'sal min %.4f max %.4f' % (float(sal.min()), float(sal.max())),
          'time %.1fs' % (time.time() - t0))
    gc.collect()

save('vlm.json', D)
print('done %.1fs' % (time.time() - t0))
