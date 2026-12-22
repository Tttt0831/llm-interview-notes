/* 图 7.4　视频生成的训练曲线：正常与常见异常（曲线按典型形态合成，只作示意） */
FIG.vgDiag = (st, fig) => {
  const N = 200, f = fn => CG.f(N, fn), nz = (s, seed, k) => CG.noise(N, s, seed, k), A = CG.add;
  const C = (y, c, label, o = {}) => Object.assign({ y, c, label }, o);
  const loss = A(f(t => .108 + .014 * Math.exp(-t / 40)), nz(.006, 1, .2)), hi = A(f(t => .165 + .03 * Math.exp(-t / 60)), nz(.004, 2, .6));
  const fvd = A(f(t => 230 + 380 * Math.exp(-t / 50)), nz(10, 3, .6)), dyn = A(f(() => .62), nz(.02, 4, .6));
  const P = [{ t: '训练 loss（全部 σ 平均 / 只看高 σ）', lo: 0, hi: .25, ticks: [0, .1, .2] }, { t: '验证集 FVD（越低越好）', lo: 0, hi: 700, ticks: [0, 300, 600] }, { t: '生成样本的动态程度', lo: 0, hi: 1, ticks: [0, .5, 1] }];
  const set = (l, h2, v, d) => ({ 0: [C(l, '#4f7fd9', '全部'), C(h2, '#c26a12', '高 σ', { ldy: -6 })], 1: [C(v, '#7a3fd6')], 2: [C(d, '#2b8a3e')] });
  const after = (c, w) => t => t > c ? 1 - Math.exp(-(t - c) / w) : 0;
  const nanAt = 128, blow = f(t => t >= 120 ? .02 * Math.exp((t - 120) / 2.2) : 0);
  return diagFig(st, fig, { N, panels: P, xtf: v => v ? Math.round(v * 100 / 1000) + 'k' : '0',
    cases: [
      { curves: set(loss, hi, fvd, dyn),
        sym: '总 loss 抖动、看上去几乎不降；只看高噪声等级的 loss 能看到缓慢下降；FVD 稳定下降，动态程度保持稳定。',
        cause: '每一步随机抽噪声等级 σ：高 σ 的预测天然难、误差大，低 σ 的很容易，总 loss 被这种随机性主导，进步只有几个百分点（第 3 章）。所以不能只看总 loss 判断训练好坏。',
        fix: '按 σ 分桶记录 loss（高 σ 段的下降最能反映构图和运动）；定期用固定种子和提示生成样本，看 FVD、VBench 与动态程度；保留一组固定的验证提示做人工对比。' },
      { curves: set(A(loss, -.004), A(hi, .01), A(f(t => 300 + 300 * Math.exp(-t / 50)), nz(10, 5, .6)), A(f(t => .62 - .42 * (1 - Math.exp(-t / 70))), nz(.02, 6, .6))),
        sym: 'loss 和 FVD 都正常，但生成的视频动得越来越少。',
        cause: '训练数据里静态或慢镜头占比高；运动主要在高 σ 段学到，时间偏移 shift 太小、高噪声段训练不足；CFG 系数过大也会让画面变「僵」（第 5 章）。',
        fix: '按光流或运动强度筛选、重采样训练数据；增大训练与推理的 shift；提示里写明运动；监控动态程度。' },
      { vl: [[120, '切到 720p']],
        curves: { 0: [C(CG.cut(A(loss, blow), nanAt), '#c0392b'), C(CG.cut(A(hi, blow), nanAt), '#c26a12')], 1: [C(CG.cut(fvd, 120), '#7a3fd6')], 2: [C(CG.cut(dyn, 120), '#2b8a3e')] },
        marks: { 0: [[nanAt, .24, 'NaN', '#c0392b']] },
        sym: '提高分辨率或帧数（序列变长）进入下一阶段后，loss 出现尖峰并很快变成 NaN。',
        cause: 'token 数成倍增加，注意力 logits 变大、softmax 溢出（没有 QK-Norm 时更明显）；时间采样与 shift 没有随分辨率调整；学习率沿用了小分辨率阶段的值。',
        fix: '加 QK-Norm 或对 logits 截断；阶段切换时降学习率并短暂 warmup；按分辨率调整 shift（第 3 章）；检查注意力累加的精度。' },
      { curves: set(A(f(t => .095 + .025 * Math.exp(-t / 30) - .03 * t / N), nz(.004, 7, .2)), A(f(t => .15 + .04 * Math.exp(-t / 40) - .03 * t / N), nz(.003, 8, .6)),
          A(f(t => 260 + 200 * Math.exp(-t / 25) + (t > 70 ? 1.3 * (t - 70) : 0)), nz(8, 9, .6)), dyn),
        sym: '小数据集微调（例如 LoRA）：训练 loss 持续下降、低于正常水平，验证 FVD 先降后升，生成的视频和训练集里的片段几乎一样。',
        cause: '数据太少、步数太多，模型直接记住了训练样本，对新提示的泛化变差。',
        fix: '按留出提示的样本质量早停；减少步数、降低 LoRA 的秩或学习率；增加数据多样性；检查生成结果与训练集的相似度。' },
    ] });
};
