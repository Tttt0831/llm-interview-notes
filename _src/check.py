"""用本机 Edge 打开成品页，逐图逐步截图，并收集控制台错误。
用法：python 新版/_src/check.py [@main|@llm|@vlm|@rl|@agent|@improve|@infra|@comp|@lab|@vla|@videogen] [图名前缀...]
默认 @main：依次检查主线 6 页和组件图鉴附录。截图存到 新版/_src/shots/（VLA、VideoGen 在各自的子目录）"""
import sys, asyncio
from pathlib import Path
from playwright.async_api import async_playwright

SRC = Path(__file__).resolve().parent
MAIN = ['llm', 'vlm', 'rl', 'agent', 'improve', 'infra', 'comp', 'lab']
OUTS = {'llm': 'index.html', 'vlm': 'vlm.html', 'rl': 'rl.html', 'agent': 'agent.html',
        'improve': 'improve.html', 'infra': 'infra.html', 'comp': 'components.html', 'lab': 'lab.html', 'vla': 'vla.html', 'videogen': 'videogen.html'}
args = sys.argv[1:]
book = args.pop(0)[1:] if args and args[0].startswith('@') else 'main'
pages = MAIN if book == 'main' else [book]
want = args


async def run_page(b, key):
    out = SRC / 'shots' / ('' if key in MAIN else key)
    out.mkdir(exist_ok=True, parents=True)
    pg = await b.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
    errs = []
    pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    await pg.goto((SRC.parent / OUTS[key]).as_uri())
    await pg.wait_for_timeout(800)
    figs = await pg.query_selector_all('figure.anim')
    for f in figs:
        name = await f.get_attribute('data-fig')
        if want and not any(name.startswith(w) for w in want):
            continue
        n = await f.evaluate('e => e._fig ? e._fig.n : 0')
        for k in range(n):
            await f.evaluate(f'e => e._fig.go({k})')
            await pg.wait_for_timeout(900)
            await f.scroll_into_view_if_needed()
            await f.screenshot(path=str(out / f'{name}_{k}.png'))
        # 溢出检查：图内元素是否超出舞台
        ov = await f.evaluate('''e => { const s = e.querySelector('.stage'); return s.scrollWidth - s.clientWidth; }''')
        print(f'{name}: {n} 步, 横向溢出 {ov}px')
    await pg.evaluate('window.scrollTo(0, 0)')
    await pg.screenshot(path=str(out / f'_top_{key}.png'))
    print(f'[{OUTS[key]}] 控制台错误:', errs or '无')
    await pg.close()


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='msedge')
        for key in pages:
            await run_page(b, key)
        await b.close()

asyncio.run(main())
