import React,{useState} from 'react';
import {ChevronDown,ListChecks,ScanFace,Flame,SlidersHorizontal,Film} from 'lucide-react';
import VideoTimeline from './VideoTimeline.jsx';

function Faces({job}){
  const result=job.result,subjects=result.subjects || (result.faces||[]).map(f=>({...f,kind:'human'}));
  return <div className="detail-face-layout"><div className="annotated-image"><img src={`/api/analyses/${job.id}/preview`} alt="Analyzed image with detected facial features"/><svg viewBox={`0 0 ${result.width} ${result.height}`} aria-label="Detected human facial landmarks and supported cat face regions">{subjects.map((subject,index)=><g key={index}><rect x={subject.box[0]} y={subject.box[1]} width={subject.box[2]} height={subject.box[3]} rx="3" fill="none" stroke={subject.kind==='cat'?'#e7b86b':'#71efbb'} strokeWidth={Math.max(2,result.width/300)}/>{Object.entries(subject.landmarks||{}).map(([name,[x,y]])=><circle key={name} cx={x} cy={y} r={Math.max(2.5,result.width/180)} fill="#71efbb" stroke="#163c35" strokeWidth="1"><title>{name.replaceAll('_',' ')}</title></circle>)}</g>)}</svg></div><div className="feature-summary"><span className="eyebrow">FACIAL DETECTION</span><h3>{subjects.length?`${subjects.length} face region${subjects.length===1?'':'s'} detected`:'No supported facial features found'}</h3><p>{subjects.length?'Human markers locate the eyes, nose and mouth corners. Detection describes visible anatomy; it does not establish whether a face is genuine.':'No facial markers were added. The whole-image check still runs even when no usable face is found.'}</p><div className="feature-list">{subjects.map((subject,index)=><div key={index}><span className={`subject-dot ${subject.kind}`}/><div><strong>{subject.kind==='cat'?'Cat':'Human'} face {index+1}</strong><small>{Object.keys(subject.landmarks||{}).length?'Eyes · nose · mouth corners':'Face region only; no landmarks estimated'}</small></div></div>)}</div><p className="small-note">Animal support is currently limited to cat face regions. Other animal species are not marked.</p>{result.representative_frame && <p className="small-note">Video: representative frame at {result.representative_frame.timestamp.toFixed(2)}s.</p>}</div></div>;
}

function Heatmap({job}){
  const [source,setSource]=useState('whole'),[view,setView]=useState('gradcam');
  const result=job.result;
  const sources=[...(result.image_gradcam?.method?[{id:'whole',label:'Whole image',index:99,meta:result.image_gradcam}]:[]),...(result.faces||[]).flatMap((f,i)=>f.gradcam?.method?[{id:`face-${i}`,label:`Human face ${i+1}`,index:i,meta:f.gradcam}]:[])];
  const selected=sources.find(s=>s.id===source)||sources[0];
  if(!selected) return <div className="detail-empty"><Flame size={30}/><h3>Grad-CAM is unavailable</h3><p>No heatmap was fabricated. Run a new analysis if this is an earlier saved result.</p></div>;
  return <><div className="heatmap-toolbar"><div className="segmented">{sources.map(s=><button key={s.id} aria-pressed={selected.id===s.id} onClick={()=>setSource(s.id)}>{s.label}</button>)}</div><div className="segmented"><button aria-pressed={view==='original'} onClick={()=>setView('original')}>Original</button><button aria-pressed={view==='gradcam'} onClick={()=>setView('gradcam')}>Grad-CAM</button></div></div><div className="detail-face-layout"><div className="heatmap-image"><img src={`/api/analyses/${job.id}/evidence/${selected.index}/${view}`} alt={`${selected.label} ${view==='gradcam'?'Grad-CAM heatmap':'original model input'}`}/></div><div className="feature-summary"><span className="eyebrow">VISUAL EVIDENCE</span><h3>Where the model is looking.</h3><p>Warm areas influenced the model’s AI or manipulation signal. They are places to inspect, not confirmed edited pixels.</p><div className={`heat-legend ${selected.meta.colormap==='JET'?'jet-legend':''}`}><i/><span>Lower influence</span><span>Higher influence</span></div><p className="insight-box">{selected.meta.has_visible_support?'The map contains positive model influence. Its colors are scaled within this image.':'No positive influence was found for this class. A blank map does not establish authenticity.'}</p><p className="small-note">Grad-CAM uses gradients from the classifier. It does not identify the editing tool or prove that highlighted areas were manipulated.</p></div></div></>;
}

function Consistency({result}){
  const probe=result.robustness;
  if(!probe?.checks) return <div className="detail-empty"><SlidersHorizontal size={30}/><h3>Consistency checks unavailable</h3><p>{probe?.error||'This saved result has no processing comparison.'}</p></div>;
  return <div className="consistency-content"><div><h3>How processing changes the signal</h3><p>These are AI-class scores, not verdict confidence. Large changes can cause an INCONCLUSIVE result.</p></div><div className="signal-bars">{[{transformation:'Original',score:result.general_score??result.score},...probe.checks].map(check=><div key={check.transformation}><span>{check.transformation}</span><div><i style={{width:`${check.score*100}%`}}/></div><strong>{(check.score*100).toFixed(1)}%</strong></div>)}</div><p className="insight-box">Largest change: {(probe.max_absolute_shift*100).toFixed(1)} percentage points. {probe.note}</p>{result.media_type==='video' && <p className="small-note">These transformation checks apply to the representative frame. The verdict also considers all sampled frame scores.</p>}</div>;
}

export default function AnalysisDetails({job,onSeek,playbackAvailable}){
  const [tab,setTab]=useState('findings'),r=job.result;
  const tabs=[['findings','Key observations',ListChecks],['faces','Facial features',ScanFace],['heatmap','Grad-CAM',Flame],['checks','Consistency',SlidersHorizontal],...(r.frames?[['video','Video timeline',Film]]:[])];
  function navigateTabs(event,id){
    const index=tabs.findIndex(([value])=>value===id);
    let next;
    if(event.key==='ArrowRight') next=(index+1)%tabs.length;
    else if(event.key==='ArrowLeft') next=(index-1+tabs.length)%tabs.length;
    else if(event.key==='Home') next=0;
    else if(event.key==='End') next=tabs.length-1;
    else return;
    event.preventDefault();
    setTab(tabs[next][0]);
    event.currentTarget.parentElement.querySelectorAll('[role="tab"]')[next].focus();
  }
  return <details className="analysis-details"><summary><div><span className="detail-icon"><ListChecks size={21}/></span><div><strong>Explore detailed analysis</strong><small>Key observations, facial features and visual evidence</small></div></div><ChevronDown size={21}/></summary><div className="detail-tabs" role="tablist" aria-label="Detailed analysis">{tabs.map(([id,label,Icon])=><button key={id} role="tab" id={`tab-${id}`} aria-selected={tab===id} tabIndex={tab===id?0:-1} aria-controls={`pane-${id}`} onKeyDown={event=>navigateTabs(event,id)} onClick={()=>setTab(id)}><Icon size={16}/>{label}</button>)}</div><div className="detail-body" role="tabpanel" tabIndex={0} id={`pane-${tab}`} aria-labelledby={`tab-${tab}`}>
    {tab==='findings' && <div className="observations"><div><span className="eyebrow">THE REASONING BEHIND THE RESULT</span><h3>{r.verdict?.toUpperCase()==='UNSUPPORTED INPUT'?'INCONCLUSIVE':r.verdict?.toUpperCase()}</h3><p>{r.reason}</p></div><ul>{(r.observations||[r.aggregation,'Earlier result: rerun this file to use the updated automatic workflow.']).filter(Boolean).map(text=><li key={text}><span/><p>{text}</p></li>)}</ul><div className="analysis-facts"><span>Processing time <strong>{r.elapsed_seconds}s</strong></span><span>Dimensions <strong>{r.width} × {r.height}</strong></span><span>Media <strong>{r.media_type==='video'?'Video':'Image'}</strong></span></div></div>}
    {tab==='faces' && <Faces job={job}/>}{tab==='heatmap' && <Heatmap job={job}/>}{tab==='checks' && <Consistency result={r}/>}{tab==='video' && <VideoTimeline job={job} onSeek={onSeek} playbackAvailable={playbackAvailable}/>}
  </div></details>;
}
