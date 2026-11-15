(() => {
'use strict';
const $ = id => document.getElementById(id);
let selectedFile = null, currentId = null, pollTimer = null, localUrl = null, version = 0;
let selectionVersion = 0, fileReader = null, lastChosenFile = null;
let history = [];
try { history = JSON.parse(localStorage.getItem('motion-review-history') || '[]').filter(x => /^[a-f0-9]{32}$/.test(x.id)).slice(0, 12); } catch {}
const stageNames = {queued:'Waiting to start',preparing_video:'Preparing your video',loading_models:'Loading movement models',tracking_movement:'Tracking the athlete',analysing_repetitions:'Analysing repetitions',rendering_review:'Rendering your review',preparing_coach_summary:'Preparing the coach summary',completed:'Review ready',failed:'Review could not be completed',interrupted:'Review interrupted',timeout:'Processing timed out'};
stageNames.preparing_report='Preparing the report';
stageNames.comparing_reference='Comparing with the reference';
const references = new Map();
async function loadReferences() {
  try {
    const response = await fetch('/api/references'), data = await response.json();
    for (const item of (response.ok && data.references) || []) references.set(item.id, item);
  } catch {}
  showReferences();
}
const captureTips={pullup:'Single athlete. Stationary camera. Full body and bar visible.',pushup:'Single athlete. Stationary camera from the side. Start and finish with straight arms.',squat:'Single athlete, feet visible. Film from the side (depth, lean) or the front (knees). Start and finish standing.'};
function showReferences() {
  // Only references recorded for the chosen exercise can be compared.
  const exercise = $('exercise').value;
  $('reference').replaceChildren();
  const none = document.createElement('option'); none.value = ''; none.textContent = 'None · timing and measurements only'; $('reference').append(none);
  $('reference').value = '';
  $('capture-tip').textContent = captureTips[exercise] || captureTips.pullup;
  let shown = 0;
  {
    for (const item of references.values()) {
      if (item.context.exercise !== exercise) continue;
      shown++;
      const option = document.createElement('option'), c = item.context;
      option.value = item.id;
      option.textContent = (item.mode==='approved_reference'?'Reviewed · ':'Unreviewed · ')+item.title+' · '+c.view.replace('_',' ')+' view, '+c.side+(c.view==='back'||c.view==='front' ? ' arm' : ' side, facing '+c.facing);
      $('reference').append(option);
    }
  }
  $('reference-note').textContent = shown
    ? 'Choose one only if your video was filmed from the same camera position (side, back or front) and shows the same arm. This is your declaration; the view is not verified. Unreviewed clips are not known to show correct form.'
    : 'No reference clip is registered on this device for this exercise.';
}
$('exercise').addEventListener('change', showReferences);
function notice(text) { $('notice').textContent = text; $('notice').hidden = !text; }
function saveHistory() { try { localStorage.setItem('motion-review-history', JSON.stringify(history)); } catch {} renderHistory(); }
function renderHistory() {
  $('history').replaceChildren();
  if (!history.length) { const p=document.createElement('p');p.className='muted small';p.textContent='No reviews yet';$('history').append(p);return; }
  for (const item of history) { const b=document.createElement('button');b.type='button';b.className='history-item'+(item.id===currentId?' active':'');b.textContent=item.name;const s=document.createElement('span');s.textContent=item.status||'Review';b.append(s);b.addEventListener('click',()=>openReview(item.id));$('history').append(b); }
}
function resetSelection() {
  selectionVersion++; selectedFile=null; lastChosenFile=null;
  if(fileReader){fileReader.abort();fileReader=null;}
  $('submit-review').disabled=true;
  $('source-preview').pause();$('source-preview').removeAttribute('src');$('source-preview').load();
  $('source-preview').hidden=true;$('preview-note').hidden=true;
  if(localUrl){URL.revokeObjectURL(localUrl);localUrl=null;}
}
function newReview() { version++; clearTimeout(pollTimer); currentId=null; resetSelection(); window.history.replaceState(null,'','/'); $('review-video').pause();$('video-file').value='';$('file-title').textContent='Choose a workout video';$('file-detail').textContent='MP4 or MOV · 128 MB maximum · 2 minutes maximum';$('file-status').textContent='No video selected';$('upload-view').hidden=false;$('review-view').hidden=true;notice('');renderHistory(); }
function chooseFile(file) {
  // Some pickers emit input and change for the same selection.
  if(file && file===lastChosenFile)return;
  resetSelection();notice('');lastChosenFile=file||null;
  $('file-title').textContent=file ? file.name : 'Choose a workout video';
  $('file-detail').textContent=file ? (file.size/1024/1024).toFixed(1)+' MB' : 'MP4 or MOV · 128 MB maximum · 2 minutes maximum';
  $('file-status').textContent=file ? 'Checking file access...' : 'No video selected';
  if(!file){notice('No file reached the page. Choose a video saved on this computer, or try Edge or Chrome.');return;}
  function reject(message){lastChosenFile=null;$('video-file').value='';$('file-status').textContent='Video not ready';notice(message);}
  if(!/\.(mp4|mov)$/i.test(file.name)||file.size>128*1024*1024||file.size===0){
    reject('Choose a non-empty MP4 or MOV video up to 128 MB.');return;
  }
  const token=selectionVersion, reader=new FileReader();fileReader=reader;
  const timer=setTimeout(()=>{
    reader.abort();
    if(token===selectionVersion){fileReader=null;reject('Reading the file timed out. Save a local copy from your phone or cloud storage and select it again.');}
  },15000);
  reader.onloadend=()=>clearTimeout(timer);
  reader.onerror=()=>{
    if(token===selectionVersion){fileReader=null;reject('This file could not be read. Save a local copy on this computer and select it again.');}
  };
  reader.onload=()=>{
    if(token!==selectionVersion)return;
    fileReader=null;selectedFile=file;$('submit-review').disabled=false;
    $('file-status').textContent='Video selected';
    // Preview support is separate from upload support (for example HEVC clips).
    try{localUrl=URL.createObjectURL(file);$('source-preview').src=localUrl;$('source-preview').hidden=false;}
    catch{$('preview-note').hidden=false;}
  };
  try{reader.readAsArrayBuffer(file.slice(0,64));}
  catch{clearTimeout(timer);reader.onerror();}
}
for(const eventName of ['input','change'])$('video-file').addEventListener(eventName,event=>chooseFile(event.target.files[0]));
$('video-file').addEventListener('cancel',()=>{
  if(!lastChosenFile)notice('No video was selected. If you chose a phone or cloud file, save it locally first or try Edge or Chrome.');
});
$('source-preview').addEventListener('error',()=>{if(localUrl){$('source-preview').hidden=true;$('preview-note').hidden=false;}});
$('source-preview').addEventListener('loadedmetadata',()=>{
  const preview=$('source-preview');
  if(localUrl&&preview.currentSrc===localUrl&&preview.duration>120.25){
    selectedFile=null;$('submit-review').disabled=true;$('file-status').textContent='Video too long';notice('Use a video no longer than 2 minutes.');
  }
});
for(const name of ['dragover','dragleave','drop'])$('dropzone').addEventListener(name,event=>{
  event.preventDefault();$('dropzone').classList.toggle('dragging',name==='dragover');
  if(name==='drop'){
    // Do not assign FileList: not every embedded browser supports that setter.
    $('video-file').value='';chooseFile(event.dataTransfer.files[0]);
  }
});
$('new-review').addEventListener('click',newReview);
$('upload-form').addEventListener('submit',event=>{
  event.preventDefault(); if(!selectedFile){notice('Choose a video first.');return;}
  const file=selectedFile; version++;const token=version;clearTimeout(pollTimer);notice('');currentId=null;
  $('source-preview').pause();$('upload-view').hidden=true;$('review-view').hidden=false;$('result').hidden=true;$('processing').hidden=false;
  $('delete-review').disabled=true;$('new-review').disabled=true;$('review-name').textContent=file.name;$('stage-name').textContent='Uploading video';$('progress').value=0;$('progress-label').textContent='0%';
  let url='/api/reviews?exercise='+encodeURIComponent($('exercise').value)+'&rotation='+encodeURIComponent($('rotation').value);
  const chosen=references.get($('reference').value);
  if(chosen)url+='&reference='+encodeURIComponent(chosen.id)+['variant','view','side','facing'].map(key=>'&'+key+'='+encodeURIComponent(chosen.context[key])).join('');
  const xhr=new XMLHttpRequest();xhr.open('POST',url);xhr.setRequestHeader('Content-Type',file.type||'application/octet-stream');xhr.setRequestHeader('X-Filename',encodeURIComponent(file.name));
  xhr.upload.onprogress=e=>{if(token===version&&e.lengthComputable){const n=Math.round(e.loaded/e.total*100);$('progress').value=n;$('progress-label').textContent=n+'%';}};
  const uploadFailed=message=>{if(token!==version)return;notice(message);$('stage-name').textContent='Upload failed';$('new-review').disabled=false;};
  xhr.timeout=120000;
  xhr.onerror=()=>uploadFailed('Upload failed. Check that the local server is running and the video is saved on this computer.');
  xhr.ontimeout=()=>uploadFailed('Upload timed out. Check the local server and try a local copy of the video.');
  xhr.onabort=()=>uploadFailed('Upload cancelled. Start a new review to try again.');
  xhr.onload=()=>{$('new-review').disabled=false;let response;try{response=JSON.parse(xhr.responseText);}catch{response={detail:'Unexpected server response.'};}if(xhr.status!==202){if(token===version){notice(response.detail||'Upload failed.');$('stage-name').textContent='Upload failed';}return;}history.unshift({id:response.id,name:file.name,status:'processing'});history=history.slice(0,12);saveHistory();if(token===version)openReview(response.id);};
  try{xhr.send(file);}catch{uploadFailed('The browser could not read or send this video. Save a local copy and try again.');}
});
async function openReview(id) {
  version++;const token=version;currentId=id;clearTimeout(pollTimer);notice('');$('source-preview').pause();$('review-video').pause();
  window.history.replaceState(null,'','/?review='+id);
  $('upload-view').hidden=true;$('review-view').hidden=false;$('result').hidden=true;$('processing').hidden=false;$('stage-name').textContent='Loading review';$('delete-review').disabled=true;renderHistory();
  async function poll(){
    try{const response=await fetch('/api/reviews/'+id);const data=await response.json();if(token!==version)return;if(!response.ok)throw new Error(data.detail||'Could not load review');
      $('review-name').textContent=data.filename;$('stage-name').textContent=stageNames[data.stage]||data.stage;$('progress').value=data.progress||0;$('progress-label').textContent=(data.progress||0)+'%';
      const item=history.find(x=>x.id===id);if(!item){history.unshift({id,name:data.filename,status:data.status});history=history.slice(0,12);saveHistory();}else if(item.status!==data.status){item.status=data.status;saveHistory();}
      $('delete-review').disabled=!['completed','failed','cancelled'].includes(data.status);
      if(data.status==='completed'){showResult(data.report,id);return;}
      if(data.status==='failed'||data.status==='cancelled'){notice(data.error||'Review stopped.');return;}
      pollTimer=setTimeout(poll,1400);
    }catch(error){if(token===version){notice(error.message);$('stage-name').textContent='Review unavailable';}}
  }await poll();
}
const seconds=x=>Number(x).toFixed(2)+' s';
function seek(time){const v=$('review-video');v.currentTime=time;v.play().catch(()=>{});}
function showRepDetail(rep){
  $('rep-detail').hidden=false;
  $('rep-detail-title').textContent='Cycle '+rep.number+' / Set '+rep.set_id;
  const assessment=rep.assessment, elbow=assessment?.elbow, tempo=assessment?.tempo;
  $('rep-observation').textContent=assessment?.observation || 'Per-cycle measurements are unavailable for this review.';
  $('rep-angle').textContent=elbow?.status==='not_applicable' ? 'Not measured for squats' : elbow?.status==='measured'
    ? elbow.p05_deg.toFixed(1)+' - '+elbow.p95_deg.toFixed(1)+' deg ('+elbow.side+' arm)'
    : 'Not measurable';
  $('rep-visibility').textContent=elbow?.coverage_fraction!=null
    ? (elbow.coverage_fraction*100).toFixed(1)+'% ('+elbow.side+' arm)' : 'Unavailable';
  $('rep-tempo').textContent=tempo?.status==='compared'
    ? (tempo.delta_percent>=0?'+':'')+tempo.delta_percent.toFixed(1)+'% / '+seconds(tempo.median_sec)+' median'
    : 'At least 3 cycles in the same set required';
  const reasons={insufficient_samples:'Too few samples to measure the elbow.',discontinuous_tracking:'Tracking is discontinuous or changes identity.',insufficient_phase_visibility:'One or more movement phases have insufficient arm visibility.',missing_boundary_or_samples:'Cycle boundaries or enough distinct samples are not visible.',missing_or_misaligned_pose:'Aligned pose data is unavailable.',invalid_boundaries:'Movement boundaries are not usable.'};
  const movement=assessment?.movement, measured=movement?.status==='measured', torso=x=>x.toFixed(2)+' torso';
  const bodyLine=movement?.kind==='pushup_body_line', deg=x=>x.toFixed(0)+' deg';
  $('rep-pull-label').textContent=bodyLine?'Body line, straightest (180 = straight)':'Pull height (shoulders toward hands)';
  $('rep-top-label').textContent=bodyLine?'Body line, most bent':'Shoulders below hands · top / hang';
  $('rep-sway-label').textContent=bodyLine?'Body line change in the cycle':'Hip sway (image plane)';
  $('rep-arms-label').textContent=bodyLine?'Knee angle (median)':'Elbow at top · left / right';
  const movementReasons={insufficient_samples:'Too few samples',discontinuous_tracking:'Tracking is discontinuous',insufficient_visibility:'Shoulders, hips or hands not visible enough',degenerate_torso:'Torso not measurable',missing_or_misaligned_pose:'Pose data unavailable',see_form_check:'Not measured for squats'};
  const unavailable=movement ? (movementReasons[movement.reason]||'Not measurable') : 'Not measured in this review';
  if(bodyLine){
    $('rep-pull').textContent=measured ? deg(movement.body_line_max_deg)+' ('+movement.side+' side)' : unavailable;
    $('rep-top').textContent=measured ? deg(movement.body_line_min_deg) : '—';
    $('rep-sway').textContent=measured ? deg(movement.body_line_span_deg) : '—';
    $('rep-arms').textContent=measured&&movement.knee_median_deg!=null ? deg(movement.knee_median_deg) : '—';
  } else {
  $('rep-pull').textContent=measured ? torso(movement.pull_height) : unavailable;
  $('rep-top').textContent=measured ? torso(movement.shoulder_to_hands_top)+' / '+torso(movement.shoulder_to_hands_hang) : '—';
  $('rep-sway').textContent=measured ? torso(movement.hip_sway) : '—';
  const arms=measured&&movement.arms, arm=side=>arms[side] ? arms[side].top_deg.toFixed(0)+' deg' : 'not visible';
  $('rep-arms').textContent=arms ? arm('left')+' / '+arm('right')+(movement.top_elbow_difference_deg!=null ? ' (difference '+Math.abs(movement.top_elbow_difference_deg).toFixed(0)+' deg)' : '') : '—';
  }
  const reference=rep.reference_assessment;
  $('rep-reason').textContent=elbow?.reason ? (reasons[elbow.reason]||'Measurement unavailable.') : 'Observed angle span: '+(elbow?.span_deg?.toFixed(1)||'--')+' deg.'+(reference?'':' No approved reference comparison.');
  showReference(reference);
  showRepForm(rep.form_check);
}
const checkNames={depth:'Depth (lowest elbow angle)',lockout:'Lockout (highest elbow angle)',hip_sag:'Hips below the shoulder-ankle line',hip_pike:'Hips above the shoulder-ankle line'};
// Squats measure the knee and the torso; same check keys, different joints.
const squatCheckNames={depth:'Depth (lowest knee angle)',lockout:'Standing up (highest knee angle)',forward_lean:'Forward lean (torso from vertical)',knee_valgus:'Knee tracking (inside the hip-ankle line)'};
function formatCheckValue(c){
  if(c.value==null)return 'not measurable';
  // A negative offset means the hip never crossed to that side of the line.
  if(c.unit!=='degrees'&&c.value<=0)return 'hip never '+(c.check==='hip_pike'?'above':'below')+' the line (limit '+(100*c.correct_limit).toFixed(1)+'%)';
  const unit=c.unit==='hip_width'?'% of hip width':'% of body length';
  return c.unit==='degrees' ? c.value.toFixed(0)+' deg (limit '+c.correct_limit.toFixed(0)+')' : (100*c.value).toFixed(1)+unit+' (limit '+(100*c.correct_limit).toFixed(1)+'%)';
}
function showRepForm(verdict){
  $('rep-form').hidden=!verdict;
  if(!verdict)return;
  $('rep-form-title').textContent=verdict.issues.length ? 'Form check: outside the correct range' : (verdict.status==='not_assessed' ? 'Form check: joints not visible enough' : 'Form check: within the correct range');
  $('rep-form-checks').replaceChildren();
  for(const c of verdict.checks){
    const li=document.createElement('li'), name=document.createElement('strong'), text=document.createElement('span');
    li.className=c.status==='outside_correct_range' ? 'form-bad' : (c.status==='within_correct_range' ? 'form-ok' : '');
    name.textContent=(c.status==='outside_correct_range'?'✕ ':c.status==='within_correct_range'?'✓ ':'· ')+(currentExercise==='squat'?squatCheckNames:checkNames)[c.check];
    text.textContent=c.message || (c.status==='within_correct_range' ? formatCheckValue(c) : c.status==='no_reference_data' ? 'no reference data' : 'not measurable (joints hidden)');
    li.append(name,text);$('rep-form-checks').append(li);
  }
}
function showFormSummary(form){
  const issues=$('quality-issues'), evidence=$('quality-evidence');
  issues.replaceChildren();issues.hidden=true;evidence.hidden=true;
  $('quality-note').className='quality-note';
  if(!form){$('quality-title').textContent='Form quality: not assessed';$('quality-detail').textContent='Movement timing does not establish correct technique or injury risk.';return;}
  if(form.status!=='assessed'){
    $('quality-title').textContent='Form check: not available';
    $('quality-detail').textContent=form.message||'Form was not judged for this review.';
    return;
  }
  const bad=form.reps_assessed-form.reps_within;
  $('quality-note').className='quality-note '+(bad?'quality-issues-found':'quality-ok');
  $('quality-title').textContent='Form check: '+form.reps_within+' of '+form.reps_assessed+' reps within the correct-form range';
  $('quality-detail').textContent=bad ? 'Reps outside the range, by issue:' : 'No rep was outside the correct-form range on any check for this camera view.';
  for(const [issue,count] of Object.entries(form.issue_counts||{})){
    const li=document.createElement('li');li.textContent=count+' × '+(((form.issue_labels||{})[issue]||issue));issues.append(li);
  }
  issues.hidden=!issues.children.length;
  const e=form.evaluation, r=form.reference;
  if(e&&r){
    evidence.textContent='Compared with '+r.reps+' correct-form reps from '+r.subjects+' people (public dataset, '+(form.view||'side')+' view). In a leave-one-person-out test it flagged '
      +e.confusion.bad_flagged+' of '+(e.confusion.bad_flagged+e.confusion.bad_passed)+' bad-form clips and passed '
      +e.confusion.good_passed+' of '+(e.confusion.good_passed+e.confusion.good_flagged)+' good-form clips'+(e.undecided?' ('+e.undecided+' refused for unstable tracking)':'')+'. A 2D estimate on a small test set, not a coach or a medical assessment.';
    evidence.hidden=false;
  }
}
let currentExercise='pullup';
let phaseNames={departure:'Ascent',turn:'Top interval',return:'Descent'};
const phaseReasons={insufficient_phase_samples:'Too few samples in this phase.',alignment_size_limit:'Phase too long to align.',discontinuous_phase:'Tracking is discontinuous in this phase.',insufficient_visibility_or_band:'Joints not visible enough to align.',no_feasible_path:'No reliable alignment found.',excessive_temporal_warp:'Timing differs too much from the reference to compare.'};
function showReference(reference){
  $('rep-reference').hidden=!reference;
  if(!reference)return;
  const reviewed=reference.mode==='approved_reference_deviation';
  $('rep-reference-title').textContent=reference.status==='compared' ? (reviewed?'Difference from the reviewed reference':'Diagnostic · difference from an unreviewed clip')
    : (reference.phases.length ? 'Reference comparison: partial' : 'Reference comparison unavailable for this cycle');
  $('rep-reference-note').textContent='Mean signed 2D angle difference (yours minus reference) after phase-wise time alignment. The camera view is declared, not verified. '
    +(reviewed?'Compared with one reviewed cycle. Not a form score.':'The reference clip is unreviewed: a difference is not an error, and a match is not correct form.');
  $('rep-reference-body').replaceChildren();
  let banded=false;
  for(const phase of reference.phases){
    const row=document.createElement('tr'), cells=[[phaseNames[phase.phase]||phase.phase,'']];
    if(phase.status==='matched')for(const name of ['elbow_deg','shoulder_deg','hip_deg']){
      const metric=phase.metrics[name];
      if(metric?.status!=='measured'){cells.push(['Not visible enough','']);continue;}
      let text=(metric.signed_mean>=0?'+':'')+metric.signed_mean.toFixed(1)+' deg';
      // Colour and word together: never colour alone.
      if(metric.spread_ratio!=null){text+=' · '+metric.spread_ratio.toFixed(1)+'× · '+bandWords[metric.band];banded=true;}
      cells.push([text,bandClasses[metric.band]||'']);
    } else cells.push([phaseReasons[phase.status]||'Not compared.',''],['—',''],['—','']);
    cells.push([seconds(phase.user_duration_sec)+' / '+seconds(phase.reference_duration_sec),'']);
    for(const [text,name] of cells){const cell=document.createElement('td');cell.textContent=text;cell.className=name;row.append(cell);}
    $('rep-reference-body').append(row);
  }
  if(banded)$('rep-reference-note').textContent+=' “×” is the mean difference divided by the spread between the reference clip’s own cycles: under 1× is within that spread, 2× or more is far outside it. These are engineering labels, not calibrated tolerances.';
}
const bandWords={within_reference_spread:'within',outside_reference_spread:'outside',far_outside_reference_spread:'far outside',not_assessed:'spread n/a'};
const bandClasses={within_reference_spread:'band-within',outside_reference_spread:'band-outside',far_outside_reference_spread:'band-far'};
function referenceStatus(report){
  const details=report.reference_details;
  if(!details||details.status==='not_selected')return 'Reference comparison: none selected.';
  if(details.status==='unavailable')return 'Reference comparison unavailable. '+details.message;
  return (details.mode==='diagnostic_unrated'?'Diagnostic · compared':'Compared')+' with “'+details.title+'”: '+details.compared_cycles+' of '+report.reps.length+' cycles. '+details.message
    +(details.spread?.status==='measured' ? ' Spread measured from '+details.spread.cycles_used+' reference cycles.' : ' Spread not available: the reference has fewer than three comparable cycles.');
}
function showResult(report,id){
  const labels=report.phase_labels||['Ascent','Top interval','Descent'];
  phaseNames={departure:labels[0],turn:labels[1],return:labels[2]};
  for(let i=0;i<3;i++)$('phase-'+(i+1)).textContent=labels[i];
  $('review-eyebrow').textContent=({pushup:'PUSH-UP',squat:'SQUAT'}[report.exercise]||'PULL-UP')+' REVIEW';
  currentExercise=report.exercise;
  $('processing').hidden=true;$('result').hidden=false;const base='/api/reviews/'+id+'/files/';
  $('review-video').src=base+'video';$('review-video').poster=base+'poster';$('download-video').href=base+'video';$('download-report').href=base+'report';
  $('cycle-count').textContent=report.completed_cycles+(report.tracking_quality?.status==='unreliable'?' (unreliable)':'');$('average-cycle').textContent=report.average_cycle_sec===null?'—':seconds(report.average_cycle_sec);$('coverage').textContent=(report.visible_arm_coverage*100).toFixed(1)+'%';
  $('coach-script').textContent=report.summary || (report.completed_cycles
    ? report.completed_cycles+' complete movement cycles detected. Average duration: '+seconds(report.average_cycle_sec)+'. Timing measured; form quality not yet assessed.'
    : 'No complete movement cycle confirmed. This does not mean no repetitions were performed. A clearer recording is needed for review.');
  $('assessment-status').textContent=report.assessment_status==='movement_measured' ? 'Movement measured' : (report.completed_cycles ? 'Timing assessed' : 'Insufficient evidence');
  $('reference-status').textContent=referenceStatus(report);
  const form=report.form_check;
  showFormSummary(form);
  $('media-note').textContent=form?.status==='assessed'
    ? 'Green / red joints = inside / outside the correct-form range ('+(form.view==='front'?'both knees, front view':form.side+' side, side view')+')'
    : report.reference_details?.joint_bands?.status==='drawn_on_review_video'
    ? 'Joint colours = distance from the reference spread ('+report.reference_details.joint_bands.side+' side) ≠ form quality'
    : 'Phase colours ≠ form quality';
  $('reps-body').replaceChildren();$('no-reps').hidden=!!report.reps.length;$('rep-detail').hidden=true;
  for(const rep of report.reps){
    const row=document.createElement('tr');
    for(const value of [rep.number,rep.start_sec,rep.departure_sec??rep.ascent_sec,rep.turn_sec??rep.top_interval_sec,rep.return_sec??rep.descent_sec,rep.duration_sec]){
      const cell=document.createElement('td');
      if(row.children.length===1){const button=document.createElement('button');button.type='button';button.textContent=seconds(value);button.title='Play cycle '+rep.number;button.addEventListener('click',()=>{showRepDetail(rep);seek(value);});cell.append(button);}
      else cell.textContent=typeof value==='number'&&row.children.length>1?seconds(value):value;
      row.append(cell);
    }
    const formCell=document.createElement('td'), verdict=rep.form_check;
    if(verdict){
      formCell.textContent=verdict.issues.length ? '✕ '+verdict.issue_labels.join(', ') : (verdict.status==='not_assessed' ? 'Not measurable' : '✓ Correct range');
      formCell.className=verdict.issues.length ? 'form-bad' : (verdict.status==='not_assessed' ? '' : 'form-ok');
    } else formCell.textContent='—';
    row.append(formCell);
    const cell=document.createElement('td'), button=document.createElement('button');
    button.type='button';button.textContent='Inspect';button.title='Inspect cycle '+rep.number;
    button.addEventListener('click',()=>{showRepDetail(rep);seek(rep.start_sec);});cell.append(button);row.append(cell);$('reps-body').append(row);
  }
  if(report.reps.length)showRepDetail(report.reps[0]);
  $('event-list').replaceChildren();for(const event of report.set_events){const li=document.createElement('li');const label=document.createElement('span');label.textContent=event.kind.replaceAll('_',' ')+' · Set '+event.set_id;const b=document.createElement('button');b.textContent=seconds(event.seconds);b.addEventListener('click',()=>seek(event.seconds));li.append(label,b);$('event-list').append(li);}if(!report.set_events.length){const li=document.createElement('li');li.textContent='No set boundary confirmed.';$('event-list').append(li);}
  $('warning-list').replaceChildren();for(const warning of [...report.warnings,report.privacy]){const li=document.createElement('li');li.textContent=warning;$('warning-list').append(li);}
  $('uncounted').textContent=report.uncounted_segments.length+' uncounted transition segments. These are not a count of invalid repetitions.';
}
for(const button of document.querySelectorAll('[data-tab]'))button.addEventListener('click',()=>{for(const tab of document.querySelectorAll('[data-tab]')){const active=tab===button;tab.setAttribute('aria-selected',String(active));$(tab.getAttribute('aria-controls')).hidden=!active;}});
$('delete-review').addEventListener('click',async()=>{if(!currentId||!confirm('Delete this review and its uploaded video from this device?'))return;const id=currentId;try{const response=await fetch('/api/reviews/'+id,{method:'DELETE'});if(!response.ok){const data=await response.json();throw new Error(data.detail);}history=history.filter(x=>x.id!==id);saveHistory();newReview();}catch(error){notice(error.message);}});
renderHistory();
loadReferences();
$('boot-note').hidden=true;
const initialId=new URLSearchParams(location.search).get('review');
if(initialId&&/^[a-f0-9]{32}$/.test(initialId))openReview(initialId);
})();
