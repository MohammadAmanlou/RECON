"""Playwright E2E; default real engines, --fixture explicitly for UI contract only."""
import argparse, json, os, shutil, threading
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from playwright.sync_api import sync_playwright, expect
from server import make_server, Research

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--bridge',action='store_true',help='Use local HTTP proxy only in network-restricted browser sandboxes');p.add_argument('--screenshots',type=Path);args=p.parse_args()
    if args.fixture:
        from ui_fixture import Fixture
        research=Fixture()
    else:research=Research()
    server=make_server(research,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
    if args.screenshots:args.screenshots.mkdir(parents=True,exist_ok=True)
    try:
        with sync_playwright() as pw:
            exe=os.environ.get('CHROMIUM_PATH') or shutil.which('chromium');kwargs={'headless':True,'args':['--no-sandbox']};
            if exe:kwargs['executable_path']=exe
            browser=pw.chromium.launch(**kwargs);browser_base='https://knight-workbench.invalid' if args.bridge else base;page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);errors=[];external=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:external.append(r.url) if not r.url.startswith(browser_base) and not r.url.startswith('blob:') else None)
            def bridge_fetch(path,options):
                options=options or {};body=options.get('body');headers=options.get('headers',{})
                req=Request(base+path,data=body.encode('utf-8') if body is not None else None,headers=headers,method=options.get('method','GET'))
                try:
                    with urlopen(req,timeout=30) as resp:return {'status':resp.status,'body':resp.read().decode('utf-8')}
                except HTTPError as e:return {'status':e.code,'body':e.read().decode('utf-8')}
            if args.bridge:
                # Restricted test environment only. No browser navigation, real HTTP via Python.
                page.expose_function('bridgeFetch',bridge_fetch)
                html=urlopen(base,timeout=10).read().decode('utf-8')
                html=html.replace('<script>','<script>window.fetch=async(path,options)=>{const r=await window.bridgeFetch(path,options||{});return new Response(r.body,{status:r.status,headers:{"Content-Type":"application/json"}})};</script><script>',1)
                page.set_content(html,wait_until='domcontentloaded')
            else:page.goto(base,wait_until='domcontentloaded')
            expect(page.locator('#stepCount')).to_have_text('0 / 8');expect(page.locator('#next')).to_be_enabled(timeout=30000);expect(page.locator('#model option')).to_have_count(14);expect(page.locator('#graphSvg')).to_be_visible();page.locator('#next').click();expect(page.locator('#stepCount')).to_have_text('1 / 8');page.locator('#finish').click();expect(page.locator('#stepCount')).to_have_text('8 / 8');expect(page.locator('#next')).to_be_disabled();
            if args.screenshots:page.screenshot(path=str(args.screenshots/'assessment.png'),full_page=True)
            with page.expect_download() as info:page.locator('#exportSession').click()
            data=json.loads(Path(info.value.path()).read_text());assert len(data['history'])==8
            page.locator('#model').select_option('mirt_correlated_risk');page.locator('#start').click();expect(page.locator('#stepCount')).to_have_text('0 / 8');page.locator('#finish').click();expect(page.locator('#stepCount')).to_have_text('8 / 8');
            page.locator('#mode').select_option('manual');page.locator('#start').click();expect(page.locator('#stepCount')).to_have_text('0 / 8');expect(page.locator('#truth')).to_contain_text('true mastery is unknown');page.locator('[data-answer="A"]').click();expect(page.locator('#stepCount')).to_have_text('1 / 8');expect(page.locator('#next')).to_be_disabled()
            with page.expect_download() as info:page.locator('#exportSession').click()
            assert 'simulation' not in json.loads(Path(info.value.path()).read_text())
            page.locator('[data-tab="comparison"]').click();page.locator('#compareRun').click();expect(page.locator('#comparisonOut tbody tr')).to_have_count(14,timeout=30000)
            with page.expect_download() as info:page.locator('#compareExport').click()
            assert len(json.loads(Path(info.value.path()).read_text())['rows'])==14
            page.locator('[data-tab="evidence"]').click();expect(page.locator('#evidenceOut tbody tr')).to_have_count(11);page.locator('#evidenceSet').select_option('newton');expect(page.locator('#evidenceOut tbody tr')).to_have_count(9);page.locator('#evidenceSet').select_option('v3');
            if args.screenshots:page.screenshot(path=str(args.screenshots/'evidence.png'),full_page=True)
            page.locator('[data-tab="scale"]').click();page.locator('#scaleRun').click();expect(page.locator('#scaleLive tbody tr').last).to_be_visible(timeout=30000)
            page.locator('[data-tab="extract"]').click();page.locator('#extractRun').click();expect(page.locator('#decision0')).to_be_visible();page.locator('#decision0').select_option('approve');page.locator('#compile').click();expect(page.locator('#status')).to_have_class('status error');page.locator('#reviewer').fill('Browser test only');page.locator('#why0').fill('Explicit approval solely for integration testing');page.locator('#compile').click();expect(page.locator('#compiled')).to_contain_text('eigenvalues');
            with page.expect_download() as info:page.locator('#graphExport').click()
            assert json.loads(Path(info.value.path()).read_text())['parents']
            page.locator('[data-tab="assessment"]').click();page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1');assert not errors,errors;assert not external,external
            print(f'PASS Chromium {browser.version} | {"UI fixture only" if args.fixture else "real research engines"} | {"HTTP bridge" if args.bridge else "direct localhost"} | assessment, manual, comparison, evidence, scaling, extraction, three exports, mobile layout, no page errors or external requests')
            browser.close()
    finally:server.shutdown();server.server_close();thread.join()
if __name__=='__main__':main()
