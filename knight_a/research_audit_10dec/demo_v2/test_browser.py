"""Run actual Chromium tests and cross-check JS against the Python replay comparator."""
import json,sys
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/'multiskill'),str(D.parent)]
import compare as c
import replay_audit as r
fit=json.loads((D.parent/'multiskill/results/fit_manifest.json').read_text())['fit']
bank=json.loads((D/'bank.json').read_text())
assert [tuple(int(s[1:])-1 for s in q[4]) for q in bank]==r.tags
assert [q[5] for q in bank]==r.F.tolist()
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
 print('Chromium',browser.version)
 page=browser.new_page(viewport={'width':1366,'height':1000},accept_downloads=True)
 errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
 net=[];page.on('request',lambda req: net.append(req.url) if req.url.startswith(('http:','https:')) else None)
 page.set_content((D/'demo.html').read_text());page.locator('#step').wait_for();assert 'QUESTION 1' in page.locator('#step').inner_text()
 # Test every candidate's predictive probability, IG and chosen score against Python for three different response patterns.
 maxerr=0.;steps=0;cells=0
 for method,(model,policy) in c.ARMS.items():
  fam,kind=c.MODELS[model]; l=c.likelihood(kind,fit[model]);p0=r.prior(fam,fit[model]);h=r.entropy(l)
  for pattern in ([True]*8,[False]*8,[True,False]*4):
   page.evaluate('(m)=>window.testSession=makeSession(m)',method)
   p=p0.copy();eligible=np.ones(len(r.F),bool)
   for answer in pattern:
    js=page.evaluate('()=>({p:testSession.posterior(),m:testSession.marg(),c:testSession.candidates(),q:testSession.next()})')
    m=p@r.S;pred=p@l;ig=r.entropy(pred)-p@h;score=(r.Q@(m*(1-m))/r.Q.sum(1)) if policy=='static' else ig
    for a,b in [(js['p'],p),(js['m'],m)]:maxerr=max(maxerr,float(np.max(np.abs(np.array(a)-b))));cells+=len(b)
    assert [v['j'] for v in js['c']]==np.flatnonzero(eligible).tolist()
    for v in js['c']:
     j=v['j'];maxerr=max(maxerr,abs(v['pred']-pred[j]),abs(v['ig']-ig[j]),abs(v['score']-score[j]));cells+=3
    j=js['q']['j'];assert score[j]>=max(score[eligible])-1e-13
    p*=l[:,j] if answer else 1-l[:,j];p/=p.sum();eligible &= r.F!=r.F[j]
    page.evaluate('(y)=>testSession.observe(y)',answer);steps+=1
   end=page.evaluate('()=>({p:testSession.posterior(),next:testSession.next(),h:testSession.history})');maxerr=max(maxerr,float(np.max(np.abs(np.array(end['p'])-p))));assert end['next'] is None and len({e['family'] for e in end['h']})==8
 assert maxerr<1e-12,(maxerr,cells)
 print(f'PASS Python/JS candidate scores, posterior, marginals: {steps} steps, {cells} scalar comparisons, max absolute error {maxerr:.3g}')
 # Exercise every simulated and manual UI pipeline, comparisons and reset.
 for method in c.ARMS:
  page.select_option('#policy',method);page.select_option('#mode','simulation');page.click('#start')
  page.click('#compare');assert page.locator('#compareresults tr').count()==4 and page.locator('#comparechart svg').count()==1
  for i in range(8):
   assert page.locator('#step').inner_text()==f'QUESTION {i+1} / 8';page.click('#reveal')
  assert page.locator('#step').inner_text()=='SESSION COMPLETE';assert 'Planted profile' in page.locator('#result').inner_text();assert page.locator('#trace tr').count()==8
  with page.expect_download() as di:page.click('#export')
  export=json.loads(Path(di.value.path()).read_text());assert len(export['history'])==8 and len(export['trajectory'])==9 and export['complete'] and export['policy']==method and 'simulation' in export
  page.select_option('#mode','manual');page.click('#start');assert page.locator('#compare').is_disabled();assert page.locator('#comparison').is_hidden()
  page.locator('#answers button').first.click();assert 'Hidden' in page.locator('#trace').inner_text()
  with page.expect_download() as di:page.click('#export')
  partial=json.loads(Path(di.value.path()).read_text());assert not partial['complete'] and 'correct' not in partial['history'][0] and 'simulation' not in partial
  for _ in range(7):page.locator('#answers button').first.click()
  assert 'No ground truth' in page.locator('#result').inner_text();assert 'Hamming' not in page.locator('#result').inner_text()
 print('PASS 8 complete browser sessions: 4 simulated + 4 manual; compare, reset, export, feedback and budget checks')
 page.select_option('#mode','simulation');page.select_option('#policy','pairwise_compensatory_ig');page.click('#start');page.click('#reveal');page.click('#reveal');page.click('#compare');page.screenshot(path=str(D/'demo_desktop.png'),full_page=True)
 page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(D/'demo_mobile.png'),full_page=True)
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1');assert not errors,errors;assert not net,net
 print('PASS mobile viewport, no horizontal document overflow, no JS exceptions, zero HTTP requests')
 browser.close()
