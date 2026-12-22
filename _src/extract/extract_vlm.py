"""第二部分（视觉语言模型）用到的真实张量：一张猫（和一张狗）的照片穿过 Qwen3-VL-2B 的完整数据流。
用法：python extract_vlm.py "<提示词，含 {IMG}>"   默认：{IMG}的叫声是"""
import sys, os, io, time
sys.path.insert(0, os.path.dirname(__file__))
from qw import *
from PIL import Image

t0 = time.time()
model, proc, tok = load()
emb = model.model.language_model.embed_tokens
vis = model.model.visual.float()
HERE = os.path.dirname(__file__)
IMGDIR = os.path.join(HERE, '..', 'img')
OUTIMG = os.path.join(HERE, '..', 'data', 'img')
os.makedirs(OUTIMG, exist_ok=True)
PROMPT = sys.argv[1] if len(sys.argv) > 1 else '<|im_start|>user\n{IMG}图中动物的叫声是什么？用一个字回答。<|im_end|>\n<|im_start|>assistant\n'
ANS = {'cat': '喵', 'dog': '汪'}
TRACK_RC = (15, 11)          # 跟踪的图块：第 15 行第 11 列，落在猫的左眼上
T, N = {}, {}


def patch_index(r, c, gw=32):
    """处理器把每个 2×2 合并组的 4 个图块连续存放：先按合并组行优先，再组内行优先"""
    gr, mr, gc, mc = r // 2, r % 2, c // 2, c % 2
    tokj = gr * (gw // 2) + gc
    return tokj * 4 + mr * 2 + mc, tokj


def raster(x, gh=32, gw=32):
    """[1024,d]（合并组顺序）→ [32,32,d]（图像位置）"""
    d = x.shape[-1]
    return x.reshape(gh // 2, gw // 2, 2, 2, d).permute(0, 2, 1, 3, 4).reshape(gh, gw, d)


def pca_rgb(x, gh, gw, name, up=8):
    """把每个位置的高维特征用前三个主成分映射成 RGB：颜色接近 = 特征接近"""
    a = x.float()
    # ViT 深层有少数范数极大的离群 token 和少数数值极大的通道，直接做 PCA 只会画出它们。
    # 所以：逐 token LayerNorm；离群 token 不参与拟合；每个通道先标准化
    nrm = a.norm(dim=-1)
    inl = nrm < nrm.median() * 3
    a = (a - a.mean(-1, keepdim=True)) / (a.std(-1, keepdim=True) + 1e-6)   # 和 merger 一样先逐 token 做 LayerNorm
    a = (a - a[inl].mean(0)) / (a[inl].std(0) + 1e-6)
    U, S, V = torch.pca_lowrank(a[inl], q=3, center=False)
    p = a @ V[:, :3]
    lo, hi = p[inl].quantile(.02, dim=0), p[inl].quantile(.98, dim=0)
    p = ((p - lo) / (hi - lo)).clamp(0, 1)
    im = (p.reshape(gh, gw, 3).numpy() * 255).astype('uint8')
    Image.fromarray(im).resize((gw * up, gh * up), Image.NEAREST).save(os.path.join(OUTIMG, name + '.png'))
    return [round(float(s), 2) for s in (S[:3] ** 2 / (a[inl] ** 2).sum())] + [int((~inl).sum())]


def heat_png(m, name, w=None, h=None, scale=None, cmap='div'):
    a = m.float()
    s = scale or float(a.abs().flatten().quantile(.985)) or 1.0
    t = (a / s).clamp(-1, 1).numpy()
    import numpy as np
    stops = np.array([[33,102,172],[103,169,207],[209,229,240],[247,247,247],[253,219,199],[239,138,98],[178,24,43]], float)
    u = (t + 1) / 2 * (len(stops) - 1)
    i = np.clip(np.floor(u).astype(int), 0, len(stops) - 2)
    f = (u - i)[..., None]
    rgb = (stops[i] * (1 - f) + stops[i + 1] * f).astype('uint8')
    im = Image.fromarray(rgb)
    if w:
        im = im.resize((w, h), Image.NEAREST)
    im.save(os.path.join(OUTIMG, name + '.png'))
    return s


def capture(module, store, key):
    return module.register_forward_hook(lambda m, i, o: store.__setitem__(key, (o[0] if isinstance(o, tuple) else o).detach()))


def run(v):
    im = Image.open(os.path.join(IMGDIR, v + '512.png')).convert('RGB')
    im.save(os.path.join(OUTIMG, v + '512.jpg'), quality=88)
    prompt = PROMPT.replace('{IMG}', '<|vision_start|><|image_pad|><|vision_end|>')
    inp = proc(text=[prompt], images=[im], return_tensors='pt',
               images_kwargs=dict(size={'shortest_edge': 512 * 512, 'longest_edge': 512 * 512}))
    ids = inp.input_ids[0]
    grid = inp.image_grid_thw[0].tolist()
    gh, gw = grid[1], grid[2]
    pv = inp.pixel_values.float()
    st = {}
    hooks = [capture(vis.patch_embed, st, 'pe'), capture(vis.merger.norm, st, 'mnorm'), capture(vis.merger.linear_fc1, st, 'fc1'),
             capture(vis.merger.act_fn, st, 'gelu'), capture(vis.merger.linear_fc2, st, 'fc2')]
    for b in range(24):
        hooks.append(capture(vis.blocks[b], st, f'b{b}'))
    pidx, tokj = patch_index(*TRACK_RC, gw)
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    def attn_row(m, args, kwargs, out, b):
        # 官方模块只返回输出；这里按同样的公式重算被跟踪图块那一行的注意力权重
        x = args[0]
        n = x.shape[0]
        q, k, _ = m.qkv(x).reshape(n, 3, m.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = kwargs['position_embeddings']
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        sc = torch.einsum('hd,nhd->hn', q[pidx], k) * m.scaling
        st[f'a{b}'] = sc.softmax(-1).detach()          # [heads, 1024]
    for b in (5, 11, 23):
        hooks.append(vis.blocks[b].attn.register_forward_hook(lambda m, a, kw, o, b=b: attn_row(m, a, kw, o, b), with_kwargs=True))
    with torch.no_grad():
        vo = vis(pv, grid_thw=inp.image_grid_thw)
    for hk in hooks:
        hk.remove()
    pre = f'vlm.{v}.'
    pe0 = st['pe']                                    # 线性切块嵌入（未加位置）
    x0 = st['b0'] - 0                                 # 仅作占位
    # 位置编码 = 进入第 0 块前的输入 − 切块嵌入；用钩子不易取，直接按官方公式重算
    idx, wts = __import__('transformers').models.qwen3_vl.modeling_qwen3_vl.get_vision_interpolation_indices_and_weights(
        inp.image_grid_thw, num_grid_per_side=vis.num_grid_per_side, mode='bilinear', align_corners=True, spatial_merge_size=2, kwargs={})
    with torch.no_grad():
        posE = (vis.pos_embed(idx) * wts[:, :, None]).sum(1).float()
    T[pre + 'pv'] = q8(pv[pidx]); T[pre + 'pe'] = q8(pe0[pidx]); T[pre + 'pos'] = q8(posE[pidx]); T[pre + 'pe+pos'] = q8(pe0[pidx] + posE[pidx])
    T[pre + 'vit'] = q8(torch.stack([st[f'b{b}'][pidx] for b in (0, 5, 11, 17, 23)]))
    grp = slice(tokj * 4, tokj * 4 + 4)
    T[pre + 'g.in'] = q8(st['b23'][grp]); T[pre + 'g.ln'] = q8(st['mnorm'][grp])
    T[pre + 'g.fc1'] = q8(st['fc1'][tokj]); T[pre + 'g.gelu'] = q8(st['gelu'][tokj]); T[pre + 'g.out'] = q8(st['fc2'][tokj])
    T[pre + 'ds'] = q8(torch.stack([f[tokj] for f in vo.deepstack_features]))
    # 热力图缩略图：真实矩阵按行列等距抽样，不做平均
    sc = {}
    def lnt(x):                                   # 逐 token LayerNorm 再逐通道标准化，免得少数巨大通道把其余数值压成白色
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        return (x - x.mean(0)) / (x.std(0) + 1e-6)
    sc['pe'] = heat_png(lnt(pe0 + posE)[::4, ::4], v + '_pe_thumb')
    sc['vit'] = heat_png(lnt(st['b23'])[::4, ::4], v + '_vit_thumb')
    sc['out'] = heat_png(st['fc2'][:, ::8], v + '_out_thumb')
    # 像素矩阵 [1024,1536]：每行是一个图块展平；按通道着色
    import numpy as np
    raw = ((pv * 0.5 + 0.5).clamp(0, 1) * 255).numpy()            # 还原到 0–255
    sub = raw[::4].reshape(256, 3, 2, 16, 16)[:, :, 0]               # 每 4 行取 1，只取第 1 帧
    chan = np.zeros((256, 768, 3), 'uint8')
    for c in range(3):
        chan[:, c * 256:(c + 1) * 256, c] = sub[:, c].reshape(256, 256)
    Image.fromarray(chan).resize((384, 256), Image.BILINEAR).save(os.path.join(OUTIMG, v + '_pix_thumb.png'))
    # 主成分着色图：ViT 前后同一张图的特征分布
    ev = {}
    for name, x in [('pe', pe0 + posE), ('b5', st['b5']), ('b11', st['b11']), ('b23', st['b23'])]:
        ev[name] = pca_rgb(raster(x, gh, gw).reshape(gh * gw, -1), gh, gw, f'{v}_pca_{name}')
    mo = st['fc2'].reshape(gh // 2, gw // 2, -1).reshape(-1, 2048)
    ev['merged'] = pca_rgb(mo, gh // 2, gw // 2, f'{v}_pca_merged', up=16)
    if os.environ.get('DUMPFEAT'):                    # 调可视化参数用：存下原始特征
        torch.save({'pe': raster(pe0 + posE, gh, gw).half(), 'b5': raster(st['b5'], gh, gw).half(), 'b11': raster(st['b11'], gh, gw).half(),
                    'b23': raster(st['b23'], gh, gw).half(), 'merged': mo.half()}, os.path.join(os.environ['DUMPFEAT'], f'feat_{v}.pt'))
    # ViT 自注意力：跟踪的图块在第 5/11/23 块里看向哪里（16 头平均）
    vattn = {}
    for b in (5, 11, 23):
        a = st[f'a{b}'].mean(0)                          # [1024]，16 头平均
        vattn[b] = r(raster(a[:, None], gh, gw)[..., 0].reshape(-1).tolist(), 5)
    # ---------- 进入语言模型 ----------
    e = emb(ids).float()
    imask = ids == 151655
    pad_row = e[imask][0].clone()
    e_text = e.clone()
    e[imask] = vo.pooler_output.float()
    pos, _ = model.model.get_rope_index(inp.input_ids, inp.mm_token_type_ids, inp.image_grid_thw)
    pos = pos[:, 0]
    o = llm_forward(model, e, pos, deepstack=vo.deepstack_features, vis_mask=imask, keep_layers=())
    L = len(ids)
    vpos = imask.nonzero()[:, 0]
    attn_vis = torch.stack([a[:, -1, vpos] for a in o['attn']])          # [28,16,256]
    attn_txt = torch.stack([a[:, -1, ~imask] for a in o['attn']])        # [28,16,m]
    T[pre + 'attnvis'] = q8(attn_vis, scale=1.0)
    T[pre + 'attntxt'] = q8(attn_txt, scale=1.0)
    T[pre + 'padrow'] = q8(pad_row)
    T[pre + 'txtemb'] = q8(e_text[~imask])
    T[pre + 'tok'] = q8(vo.pooler_output[tokj].float())
    ans = tok(ANS[v]).input_ids[0]
    other = tok(ANS['dog' if v == 'cat' else 'cat']).input_ids[0]
    lens = []
    for hdn in o['hidden']:
        with f32(model.model.language_model.norm):
            hf = model.model.language_model.norm(hdn[-1:])[0]
        p = lm_head_logits(model, hf).softmax(-1)
        lens.append(dict(top=[dict(t=tok.decode([int(i)]), p=round(float(p[i]), 4)) for i in p.topk(3).indices], pa=round(float(p[ans]), 5)))
    # 官方前向对照
    with torch.no_grad():
        inp2 = {k: (vv.float() if k == 'pixel_values' else vv) for k, vv in inp.items()}
        ref = model(**inp2).logits[0, -1].float()          # 官方实现（语言部分 bf16）
    diff = float((ref - o['logits'][-1]).abs().max())
    toks = [tok.decode([int(x)]) for x in ids]
    N[f'vlm.{v}'] = dict(
        grid=grid, L=L, track=dict(r=TRACK_RC[0], c=TRACK_RC[1], pidx=pidx, tok=tokj, seqpos=int(vpos[tokj])),
        toks=[t if t != '<|image_pad|>' else None for t in toks], ids=ids.tolist(), vstart=int(vpos[0]), vend=int(vpos[-1]),
        pos=pos.tolist(), top=topk(tok, o['logits'][-1], 10, extra=[other]), lens=lens, ev=ev, vattn=vattn, diff=round(diff, 4),
        scales=dict((k, round(val, 4)) for k, val in sc.items()), pvshape=list(pv.shape),
        dsnorm=[round(float(f[tokj].norm()), 2) for f in vo.deepstack_features], tokvnorm=round(float(vo.pooler_output[tokj].norm()), 2),
        padnorm=round(float(pad_row.norm()), 3), txtnorm=r(e_text[~imask].norm(dim=-1).tolist(), 3),
    )
    print(v, 'grid', grid, 'L', L, 'pv', tuple(pv.shape), 'diff vs official %.4f' % diff)
    print('  top', [(d['t'], d['p']) for d in N[f'vlm.{v}']['top'][:6]])
    # ---------- 梯度（第九章）放到 grad_vlm.py 里单独算，这里只存它要的输入 ----------
    torch.save(dict(e=e.to(torch.bfloat16), pos=pos, imask=imask, ans=ans,
                    ds=[f.to(torch.bfloat16) for f in vo.deepstack_features]),
               os.path.join(os.environ.get('GRADDIR', HERE), f'_grad_{v}.pt'))
    del o, st
    import gc; gc.collect()
    print('  time %.1fs' % (time.time() - t0))

for v in ('cat', 'dog'):
    run(v)
N['vlm.meta'] = dict(prompt=PROMPT, patch=16, merge=2, temporal=2, vit_d=1024, vit_layers=24, vit_heads=16, ds_layers=[5, 11, 17],
                     llm_d=2048, image_pad=151655, vision_start=151652, vision_end=151653)
save('vlm.json', dict(t=T, n=N))
print('done %.1fs' % (time.time() - t0))
