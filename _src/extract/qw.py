"""Qwen3-VL-2B 的手动前向：逐层把权重临时转成 fp32 计算，并记录讲义需要的中间张量。
与 transformers 官方实现逐项对应（modeling_qwen3_vl.py），最后会和官方 logits 对照校验。
模型目录用环境变量 QWEN3VL 指定。"""
import os, json, base64, math, contextlib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

torch.set_num_threads(12)
MODEL = os.environ.get('QWEN3VL', 'Qwen/Qwen3-VL-2B-Instruct')   # 本地目录或 Hugging Face 模型名
_m = {}


def load():
    if not _m:
        model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='eager').eval()
        model.requires_grad_(False)          # 只对输入求梯度，参数全部冻结
        proc = AutoProcessor.from_pretrained(MODEL)
        _m.update(model=model, proc=proc, tok=proc.tokenizer)
    return _m['model'], _m['proc'], _m['tok']


@contextlib.contextmanager
def f32(mod):
    mod.float()
    try:
        yield
    finally:
        mod.to(torch.bfloat16)


def lm_head_logits(model, h):
    W = model.model.language_model.embed_tokens.weight  # tie_word_embeddings=True
    return h.float() @ W.float().T


@torch.no_grad()
def llm_forward(model, embeds, pos3, keep_layers=(), track=None, deepstack=None, vis_mask=None):
    """embeds [L,2048] fp32；pos3 [3,L] 的 M-RoPE 位置。
    返回每层注意力、每层隐状态，以及 keep_layers 中各层的 q/k/v 等细节。"""
    lm = model.model.language_model
    L = embeds.shape[0]
    h = embeds.float()[None]
    with f32(lm.rotary_emb):
        cos, sin = lm.rotary_emb(h, pos3[:, None, :])
    cos, sin = cos.float(), sin.float()
    mask = torch.full((L, L), float('-inf')).triu(1)
    out = dict(attn=[], hidden=[h[0].clone()], detail={})
    for i, layer in enumerate(lm.layers):
        with f32(layer):
            a = layer.self_attn
            x = h
            xn = layer.input_layernorm(x)
            q_raw = a.q_proj(xn).view(1, L, 16, 128)
            k_raw = a.k_proj(xn).view(1, L, 8, 128)
            v = a.v_proj(xn).view(1, L, 8, 128).transpose(1, 2)
            qn = a.q_norm(q_raw).transpose(1, 2)
            kn = a.k_norm(k_raw).transpose(1, 2)
            qr, kr = apply_rotary_pos_emb(qn, kn, cos, sin)
            kr_rep = kr.repeat_interleave(2, dim=1)          # GQA：每个 KV 头服务两个 Q 头
            v_rep = v.repeat_interleave(2, dim=1)
            scores = qr @ kr_rep.transpose(-1, -2) / math.sqrt(128)
            p = (scores + mask).softmax(-1)
            z = p @ v_rep                                       # [1,16,L,128]
            o = a.o_proj(z.transpose(1, 2).reshape(1, L, 2048))
            h1 = x + o
            xn2 = layer.post_attention_layernorm(h1)
            g = layer.mlp.gate_proj(xn2); u = layer.mlp.up_proj(xn2)
            act = F.silu(g) * u
            d = layer.mlp.down_proj(act)
            h = h1 + d
            if deepstack is not None and i < len(deepstack):
                h = h.clone(); h[0, vis_mask] = h[0, vis_mask] + deepstack[i].float()
            out['attn'].append(p[0].clone())
            out['hidden'].append(h[0].clone())
            if i in keep_layers:
                out['detail'][i] = dict(x=x[0], xn=xn[0], q_raw=q_raw[0], qn=qn[0].transpose(0, 1), qr=qr[0].transpose(0, 1),
                                        k_raw=k_raw[0], kn=kn[0].transpose(0, 1), kr=kr[0].transpose(0, 1), v=v[0].transpose(0, 1),
                                        scores=scores[0], p=p[0], z=z[0].transpose(0, 1), o=o[0], h1=h1[0], xn2=xn2[0],
                                        g=g[0], u=u[0], act=act[0], d=d[0], h=h[0])
    with f32(lm.norm):
        hf = lm.norm(h)[0]
    out['final'] = hf
    out['logits'] = lm_head_logits(model, hf)
    out['cos'], out['sin'] = cos[0], sin[0]
    return out


# ---------- 导出工具 ----------
def q8(x, scale=None):
    """int8 量化导出；sc 为反量化系数，ds 为建议的显示色阶（98.5 分位）"""
    a = x.detach().float().cpu().numpy().astype(np.float32)
    m = float(np.abs(a).max()) or 1.0
    ds = float(np.quantile(np.abs(a), .985)) or m
    c = float(np.median(np.abs(a))) or m / 127
    if scale is not None or m / c < 30:      # 数值范围不大：线性量化
        sc = m / 127.0
        b = np.clip(np.round(a / sc), -127, 127).astype(np.int8)
        return dict(sh=list(a.shape), sc=sc, ds=ds if scale is None else scale, b=base64.b64encode(b.tobytes()).decode())
    # 残差流里少数维度特别大：用 asinh 压缩，小数和大数都保留相对精度
    k = float(np.arcsinh(m / c))
    b = np.clip(np.round(np.arcsinh(a / c) / k * 127), -127, 127).astype(np.int8)
    return dict(sh=list(a.shape), c=c, k=k, ds=ds, b=base64.b64encode(b.tobytes()).decode())


def r(x, d=4):
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().tolist()
    if isinstance(x, list):
        return [r(v, d) for v in x]
    return round(float(x), d)


def topk(tok, logits, k=10, extra=()):
    p = logits.float().softmax(-1)
    v, i = p.topk(k)
    res = [dict(t=tok.decode([int(a)]), id=int(a), p=round(float(b), 5), lg=round(float(logits[a]), 3)) for a, b in zip(i, v)]
    for e in extra:
        res.append(dict(t=tok.decode([e]), id=e, p=round(float(p[e]), 6), lg=round(float(logits[e]), 3), extra=True))
    return res


def save(name, obj):
    p = os.path.join(os.path.dirname(__file__), '..', 'data', name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'))
    print('saved', p, os.path.getsize(p) // 1024, 'KB')
