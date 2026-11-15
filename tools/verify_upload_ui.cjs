const path = require('path');
const fs = require('fs');
const assert = require('assert');
const { chromium } = require(path.join(process.argv[2], 'playwright'));

(async () => {
  const root = path.resolve(__dirname, '..');
  const out = path.join(root, 'results', 'upload_service');
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 1000 } });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto('http://127.0.0.1:8765/');
    await page.screenshot({path:path.join(out,'upload_desktop.png'), fullPage:true});
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(out,'upload_mobile.png'),fullPage:true});
    await page.setViewportSize({width:1366,height:1000});
    let id=process.argv[3];
    if(id){await page.goto('http://127.0.0.1:8765/?review='+id);}else{
      await page.locator('#video-file').setInputFiles(path.join(root,'results/user_trials/20261106_005649/source.mp4'));
      const responsePromise = page.waitForResponse(r=>r.url().includes('/api/reviews?')&&r.request().method()==='POST');
      await page.getByRole('button',{name:'Review video',exact:true}).click();
      const response = await responsePromise;
      assert.equal(response.status(),202);
      await page.waitForURL('**/?review=*');
      id=new URL(page.url()).searchParams.get('review');
    }
    console.log('UPLOADED_JOB',id);
    let status;
    for(let attempt=0;attempt<120;attempt++){
      await new Promise(resolve=>setTimeout(resolve,5000));
      status=await (await page.request.get('http://127.0.0.1:8765/api/reviews/'+id)).json();
      if(attempt%3===0)console.log('STATUS',status.stage,status.progress);
      if(['completed','failed'].includes(status.status))break;
    }
    assert.equal(status.status,'completed',status.error||'Review did not complete');
    await page.locator('#result').waitFor({state:'visible',timeout:10000});
    await page.waitForFunction(()=>document.querySelector('#review-video').readyState>=2,{},{timeout:30000});
    const video = await page.locator('#review-video').evaluate(async el=>{await el.play();return {width:el.videoWidth,height:el.videoHeight,duration:el.duration};});
    await page.waitForTimeout(1200);
    assert(await page.locator('#review-video').evaluate(el=>el.currentTime>0));
    await page.locator('#review-video').evaluate(el=>el.pause());
    await page.screenshot({path:path.join(out,'review_desktop.png'),fullPage:true});
    await page.getByRole('tab',{name:'Set events'}).click();
    assert(await page.locator('#event-list li').count()>0);
    await page.getByRole('tab',{name:'Review notes'}).click();
    assert(await page.locator('#warning-list li').count()>0);
    await page.getByRole('tab',{name:'Repetitions'}).click();
    if(status.report.reps.length){await page.locator('#reps-body button').first().click();await page.waitForTimeout(400);await page.locator('#review-video').evaluate(el=>el.pause());}
    let audio=null;
    assert.equal(await page.locator('audio').count(),0);
    assert(await page.locator('#coach-script').innerText());
    assert(await page.locator('#assessment-status').isVisible());
    if(status.report.reps.length){
      await page.getByRole('button',{name:'Inspect',exact:true}).last().click();
      assert((await page.locator('#rep-detail-title').innerText()).includes('Cycle '+status.report.reps.length));
      assert(await page.locator('#rep-detail').isVisible());
      assert(await page.locator('#rep-observation').innerText());
      await page.locator('#review-video').evaluate(el=>el.pause());
      const exported=await (await page.request.get('http://127.0.0.1:8765/api/reviews/'+id+'/files/report')).json();
      assert.deepEqual(exported.reps,status.report.reps);
    }
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(out,'review_mobile.png'),fullPage:true});
    await page.getByRole('button',{name:'New review',exact:true}).click();
    assert.equal(await page.locator('#video-file').inputValue(),'');
    assert(await page.locator('#upload-view').isVisible());
    assert.deepEqual(errors,[]);
    const result={id,video,audio,cycles:status.report.completed_cycles,page_errors:errors,desktop_and_mobile:true};
    fs.writeFileSync(path.join(out,'browser_verification.json'),JSON.stringify(result,null,2));
    console.log('VERIFIED',JSON.stringify(result));
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
