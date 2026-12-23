"""Exercise the actual offline artifact, including mobile, with Python Playwright."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--url", default=(root / "IsingLab.html").as_uri())
ap.add_argument("--preview", type=Path, default=root / "artifacts/tmp/ui")
args = ap.parse_args()
folder = args.preview
folder.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as pw:
    cached = sorted(
        (Path.home() / "Library/Caches/ms-playwright").glob(
            "chromium_headless_shell-*/*/chrome-headless-shell"
        )
    )
    browser = pw.chromium.launch(headless=True, executable_path=str(cached[-1]) if cached else None)
    for w, h in [(1440, 1000), (390, 844), (1024, 768), (768, 1024), (320, 640)]:
        page = browser.new_page(
            viewport=dict(width=w, height=h), device_scale_factor=1, reduced_motion="reduce"
        )
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.set_default_timeout(4000)
        page.goto(args.url, wait_until="networkidle")
        print("viewport", w, errors, flush=True)
        page.locator("#field").wait_for()
        if errors:
            raise AssertionError(errors)

        def shot(name):
            page.screenshot(
                path=str(folder / f"{name}_{w}.png"), full_page=False, animations="disabled"
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), (name, w)

        def evaluate(q):
            return page.evaluate(q)

        shot("cover")
        assert page.locator("#fieldPause").get_attribute("aria-pressed") == "false"
        assert evaluate("field.canvas.width>0 && field.canvas.height>0")
        if w == 1440:
            frame_before = evaluate("field.t")
            page.click("#fieldPause")
            page.wait_for_function("(t)=>field.t>t", arg=frame_before)
            page.click("#fieldPause")
            box = page.locator("#field").bounding_box()
            mx = box["x"] + box["width"] * 0.64
            my = box["y"] + box["height"] * 0.54
            page.mouse.move(mx, my)
            page.mouse.down()
            page.mouse.move(mx + 85, my - 40, steps=5)
            page.mouse.up()
            assert evaluate("Math.abs(field.angle)>.1")
            page.locator("#field").press("Home")
            assert evaluate("field.angle===0")
            page.locator("#coverT").fill("1.71")
            page.wait_for_function("Math.abs(world.T-1.71)<1e-5")
            page.locator("#coverT").fill("2.27")
        page.click(".enter")
        page.wait_for_function("section==='spin'&&location.hash==='#spin'")
        shot("lattice")
        if w == 1440:
            # Export the same graphs for an independent Python forward pass.
            cases = evaluate("""()=>{
                const result=[];
                for(const [d,L,T,p] of [[2,4,2.269,0],[2,16,2.22,.05],[2,32,2.5,.3],[3,6,3.6,.1],[4,4,6.68,0]]){
                  const g=new SpinWorld(L,d,T,p);
                  result.push({d,L,T,src:g.source,edges:g.edges.filter((e,i)=>g.active[i]),bp:g.bp(false,64),
                    nbp:g.bp(true,12),scalar:d===2?g.scaleNet():null});
                }
                return result;
            }""")
            (folder / "browser_cases.json").write_text(json.dumps(cases))
            page.click("#pause")
            page.wait_for_function("world.count>70")
            page.click("#pause")
            before = evaluate("world.count")
            page.wait_for_timeout(280)
            assert evaluate("world.count") == before
            page.click("#guideBtn")
            assert page.locator("#guide").is_visible()
            page.keyboard.press("Escape")
            page.click("#warm")
            assert evaluate("world.T>3")
            page.click("#critical")
            page.click("#cold")
            page.click("#reset")
            page.click("#left", position={"x": 82, "y": 98})
            assert evaluate("world.source!==136")
            page.click("[data-mode=mean]")
            page.click("[data-tool=cut]")
            edges = evaluate("world.from.length")
            page.click("#right", position={"x": 87, "y": 105})
            assert abs(evaluate("world.from.length") - edges) == 2
            count = evaluate("world.count")
            page.click("#more")
            page.wait_for_function("!document.getElementById('more').disabled")
            assert evaluate("world.count") == count + 512
            with page.expect_download() as d:
                page.click("#export")
            d.value.save_as(folder / "cut.csv")
            page.click("#right", position={"x": 87, "y": 105})
            assert evaluate("world.from.length") == edges
            page.click("#shuffle")
            page.click("[data-tool=pin]")
            page.select_option("#size", "32")
            assert evaluate("world.n===1024")
            page.click("[data-dim='3']")
            page.select_option("#slice", "2")
            with page.expect_download() as d:
                page.click("#export")
            d.value.save_as(folder / "cube.csv")
            assert evaluate("sliceBase()===128")
            page.click("#pinSlice")
            page.click("[data-dim='4']")
            page.select_option("#solver", "bp")
            assert evaluate("world.d===4&&world.n===256&&prediction.every(Number.isFinite)")
            page.click("#reset")
            assert evaluate("world.d===2&&world.L===16")
        page.click('nav a[href="#bridge"]')
        page.wait_for_function("section==='bridge'")
        initial = float(page.inner_text("#legTotal"))
        assert initial > 0
        page.click("#negative")
        assert float(page.inner_text("#legTotal")) == -initial
        page.click("#toggleBridge")
        assert float(page.inner_text("#legTotal")) == 0
        page.click("#toggleBridge")
        assert float(page.inner_text("#legTotal")) == -initial
        if w == 1440:
            exact = evaluate("exactFour(2.,9)")
            (folder / "exact_four.json").write_text(json.dumps(exact))
        shot("bridge")
        page.select_option("#bridgeL", "16")
        assert float(page.inner_text("#legTotal")) < 0
        page.click('nav a[href="#network"]')
        page.wait_for_function("section==='network'")
        assert page.inner_text("#quality") == "—"
        page.click("#reveal")
        assert page.inner_text("#quality") != "—"
        shot("graph")
        page.select_option("#netM", "50")
        page.select_option("#netAlgo", "fixed")
        page.locator("#netTemp").press("Home")
        assert page.inner_text("#netTempText") == "0.8"
        page.click('nav a[href="#archive"]')
        page.wait_for_function("section==='archive'")
        page.select_option("#observable", "4")
        shot("archive")
        assert page.locator("#voteTable tr").count() == 7
        page.select_option("#dimStudy", "4")
        page.click('nav a[href="#spin"]')
        page.wait_for_function("section==='spin'")
        page.click(".brand")
        page.wait_for_function("section==='cover'&&scrollY<3")
        page.close()
    browser.close()
if errors:
    raise AssertionError(errors)
print("Browser checks passed")
