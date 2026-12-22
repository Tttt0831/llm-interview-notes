"""附录「组件图鉴」词嵌入一节用的真实向量：本机 BAAI/bge-small-zh-v1.5，复用 embed_rag.py 的纯 numpy 前向。
每个词单独编码（不加检索指令），CLS 池化 + L2 归一化。输出 data/words.json：
  t['words.vec']：[N, 512] 的 int8 量化向量，供浏览器里交互做类比；
  n['words']：词表、精确计算的类比结果、近邻与二维投影。
用法：python 新版/_src/extract/embed_words.py"""
import json, base64
from pathlib import Path
import numpy as np
import embed_rag as E

OUT = Path(__file__).resolve().parents[1] / 'data' / 'words.json'
WORDS = ('国王 女王 王子 公主 男人 女人 男孩 女孩 父亲 母亲 儿子 女儿 丈夫 妻子 哥哥 姐姐 弟弟 妹妹 爷爷 奶奶 叔叔 阿姨 '
         '演员 女演员 先生 女士 北京 中国 东京 日本 巴黎 法国 伦敦 英国 柏林 德国 首尔 韩国 猫 狗 小猫 小狗 喵 汪 牛 小牛 羊 小羊 鸡 小鸡 '
         '走 走了 跑 跑了 吃 吃了 大 更大 小 更小 好 更好 冷 热 白天 黑夜 春天 夏天 医生 护士 老师 学生').split()
TESTS = [('国王', '男人', '女人', '女王'), ('父亲', '男人', '女人', '母亲'), ('儿子', '男孩', '女孩', '女儿'), ('演员', '男人', '女人', '女演员'),
         ('北京', '中国', '日本', '东京'), ('小猫', '猫', '狗', '小狗'), ('小牛', '牛', '羊', '小羊'), ('走了', '走', '跑', '跑了'), ('更大', '大', '小', '更小'),
         ('王子', '男孩', '女孩', '公主'), ('哥哥', '弟弟', '妹妹', '姐姐'), ('巴黎', '法国', '德国', '柏林'), ('伦敦', '英国', '韩国', '首尔'), ('喵', '猫', '狗', '汪')]
PAIRS = [('国王', '女王'), ('男人', '女人'), ('父亲', '母亲'), ('儿子', '女儿'), ('男孩', '女孩'), ('丈夫', '妻子'), ('爷爷', '奶奶'), ('演员', '女演员')]
NEIGH = ['猫', '国王', '北京', '跑', '医生']


def main():
    W = E.load_st(E.SNAP / 'model.safetensors')
    M = np.stack([E.encode(W, w)[0] for w in WORDS])          # [N, 512]，每行模长 1
    idx = {w: i for i, w in enumerate(WORDS)}

    def analogy(a, b, c):
        q = M[idx[a]] - M[idx[b]] + M[idx[c]]; q /= np.linalg.norm(q)
        s = M @ q
        return [[WORDS[i], round(float(s[i]), 3)] for i in np.argsort(-s) if WORDS[i] not in (a, b, c)][:5]

    tests = [dict(a=a, b=b, c=c, t=t, res=analogy(a, b, c)) for a, b, c, t in TESTS]
    neigh = {w: [[WORDS[i], round(float(M[idx[w]] @ M[i]), 3)] for i in np.argsort(-(M @ M[idx[w]])) if WORDS[i] != w][:5] for w in NEIGH}
    # 二维投影：在「男-女」配对的词上做 PCA，看「变性别」的方向是否一致
    P = np.stack([M[idx[w]] for p in PAIRS for w in p]); mu = P.mean(0)
    _, _, Vt = np.linalg.svd(P - mu, full_matrices=False)
    xy = ((P - mu) @ Vt[:2].T).round(4).tolist()
    pca = [dict(m=m, f=f, pm=xy[2 * k], pf=xy[2 * k + 1]) for k, (m, f) in enumerate(PAIRS)]
    # 各向异性：随便两个词的平均余弦
    S = M @ M.T; n = len(WORDS); mean_cos = float((S.sum() - n) / (n * n - n))
    sc = float(np.abs(M).max() / 127)
    q8 = np.clip(np.round(M / sc), -127, 127).astype(np.int8)
    data = {'t': {'words.vec': {'sh': list(M.shape), 'sc': sc, 'b': base64.b64encode(q8.tobytes()).decode()}},
            'n': {'words': dict(list=WORDS, tests=tests, neigh=neigh, pca=pca, mean_cos=round(mean_cos, 3), model='BAAI/bge-small-zh-v1.5')}}
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    ok = sum(t['res'][0][0] == t['t'] for t in tests)
    print('写入', OUT, OUT.stat().st_size // 1024, 'KB；类比第一名命中', ok, '/', len(tests), '；平均余弦', round(mean_cos, 3))


if __name__ == '__main__':
    main()
