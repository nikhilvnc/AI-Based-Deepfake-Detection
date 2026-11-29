import React,{useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ScanFace,UploadCloud,Image as ImageIcon,Film,ArrowUpRight,ArrowRight,ShieldCheck,LockKeyhole,Check,LoaderCircle,X,FileDown,Braces,ChevronRight,RotateCcw} from 'lucide-react';
import ResultCard from './ResultCard.jsx';
import AnalysisDetails from './AnalysisDetails.jsx';
import ProcessSteps from './ProcessSteps.jsx';
import HistoryPanel from './HistoryPanel.jsx';
import '@fontsource-variable/dm-sans/wght.css';
import '@fontsource-variable/manrope/wght.css';
import './studio.css';

async function api(path,options){
  let response;
  try { response=await fetch(path,{...options,signal:options?.signal||AbortSignal.timeout(120000)}); }
  catch (error) {
    if(error.name==='TimeoutError')throw new Error('The connection timed out. Check that the local backend and tunnel are running, then try again.');
    throw error;
  }
  if(!response.ok){const body=await response.json().catch(()=>({}));throw new Error(typeof body.detail==='string'?body.detail:`Request failed (${response.status}).`);}
  return response.status===204?null:response.json();
}

function App(){
  const [page,setPage]=useState(location.hash==='#history'?'history':'analysis');
  const [media,setMedia]=useState('image'),[file,setFile]=useState(null),[preview,setPreview]=useState('');
  const [job,setJob]=useState(null),[health,setHealth]=useState(null),[connection,setConnection]=useState('connecting');
  const [busy,setBusy]=useState(false),[error,setError]=useState(''),[drag,setDrag]=useState(false),[playbackError,setPlaybackError]=useState(false);
  const input=useRef(),player=useRef(),historyRequest=useRef(0);
  const [openingHistory,setOpeningHistory]=useState(false);
  const processing=busy||openingHistory||['queued','processing'].includes(job?.status),result=job?.result,isVideo=media==='video';
  useEffect(()=>{const route=()=>setPage(location.hash==='#history'?'history':'analysis');window.addEventListener('hashchange',route);return()=>window.removeEventListener('hashchange',route);},[]);
  useEffect(()=>{let active=true;const refresh=()=>api('/api/health').then(value=>{if(active){setHealth(value);setConnection('online');}}).catch(()=>{if(active){setHealth(null);setConnection('offline');}});refresh();const timer=setInterval(refresh,10000);return()=>{active=false;clearInterval(timer);};},[]);
  useEffect(()=>{if(!file){setPreview('');return;}const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url);},[file]);
  useEffect(()=>{
    if(!job?.id||!['queued','processing'].includes(job.status))return;
    let stopped=false,timer;
    const poll=async()=>{try{const next=await api(`/api/analyses/${job.id}`);if(!stopped){setJob(next);setError(next.status==='failed'?next.error:'');}}catch(e){if(!stopped)setError(`Connection interrupted. Retrying automatically. ${e.message}`);}finally{if(!stopped)timer=setTimeout(poll,1100);}};
    timer=setTimeout(poll,600);return()=>{stopped=true;clearTimeout(timer);};
  },[job?.id,job?.status]);
  function choose(next){
    if(!next||processing)return;
    const video=/\.mp4$/i.test(next.name);setError('');
    if(!next.size){setError('This file is empty. Choose another file.');return;}
    if(!/\.(jpe?g|png|webp|mp4)$/i.test(next.name)){setError('Choose a JPG, PNG, WebP image or MP4 video.');return;}
    const limit=import.meta.env.VITE_HOSTED?3:(video?50:10);
    if(next.size>limit*1024*1024){setError(`Choose a file under ${limit} MB.${import.meta.env.VITE_HOSTED?' The Vercel prototype has a smaller upload limit; use the local website for larger files.':''}`);return;}
    setMedia(video?'video':'image');setFile(next);setJob(null);setPlaybackError(false);
  }
  function clear(){if(processing)return;setFile(null);setJob(null);setError('');setPlaybackError(false);if(input.current)input.current.value='';}
  function switchMedia(value){if(processing||value===media)return;clear();setMedia(value);}
  async function submit(){
    if(!file||processing)return;setBusy(true);setError('');
    try{const data=new FormData();data.append('file',file);data.append('analysis_mode','auto');setJob(await api(isVideo?'/api/videos':'/api/analyses',{method:'POST',body:data}));}catch(e){setError(e.message);}finally{setBusy(false);}
  }
  async function openHistory(id){
    if(processing)return;
    const request=++historyRequest.current;
    setOpeningHistory(true);setError('');
    try{const saved=await api(`/api/analyses/${id}`);if(request!==historyRequest.current)return;setJob(saved);setFile(null);setError(saved.status==='failed'?saved.error:'');setMedia(saved.result?.media_type||saved.media_type||'image');setPlaybackError(false);location.hash='analyzer';setPage('analysis');}catch(e){if(request===historyRequest.current)setError(e.message);}finally{if(request===historyRequest.current)setOpeningHistory(false);}
  }
  const currentStep=result?3:processing?1:file?1:0;
  const hosted=import.meta.env.VITE_HOSTED||health?.deployment_mode==='hosted';
  return <div className="studio-shell">
    <a className="skip-link" href={page==='history'?'#history':'#analyzer'} onClick={()=>requestAnimationFrame(()=>document.getElementById(page==='history'?'history':'analyzer')?.focus())}>Skip to main content</a>
    <header className="site-header"><a className="brand" href="#analyzer" aria-label="VeriTrace home"><span><ScanFace size={24}/></span>VeriTrace<span className="brand-period">.</span></a><nav aria-label="Main navigation"><a href="#analyzer" className={page==='analysis'?'active':''}>Analyze</a><a href="#history" className={page==='history'?'active':''}>History</a><a href="#how-it-works">How it works</a></nav><div className="privacy-chip"><LockKeyhole size={14}/><span>{hosted?'Private server analysis':'On-device analysis'}</span></div></header>
    <main className="studio-main">
      {page==='history'?<section className="history-page"><div className="eyebrow">YOUR PREVIOUS CHECKS</div><h1>Evidence, kept close.</h1><p>Revisit an analysis or download a report. {hosted?'Saved in this protected server workspace.':'Everything is saved on this device.'}</p><a className="text-link" href="#analyzer">Start a new analysis <ArrowRight size={16}/></a>{openingHistory&&<p role="status">Opening saved analysis…</p>}<HistoryPanel onOpen={openHistory} onDeleted={id=>{if(id===job?.id)clear();}} disabled={processing} hosted={hosted} refreshKey={`${job?.id}:${job?.status}`}/>{error&&<p className="error" role="alert">{error}</p>}</section>:<>
      <section className="hero"><div><span className="eyebrow"><i/>MEDIA AUTHENTICITY, MADE CLEAR</span><h1>See the signals.<br/><span>Understand the result.</span></h1><p>Check an image or a video for AI generation and deepfake signals. Get a clear summary, then look closer at the evidence.</p><div className="hero-tags"><span><ImageIcon size={15}/>Images & video</span><span><ShieldCheck size={15}/>Private by default</span><span><ScanFace size={15}/>Visual explanations</span></div></div><div className="hero-note" aria-hidden="true"><div className="scan-emblem"><ScanFace size={69} strokeWidth={.9}/><span/><i/></div><span>A closer look.<br/>A clearer picture.</span></div></section>
      <section id="analyzer" className="analyzer" tabIndex={-1}>
        <div className="analyzer-heading"><div><span className="section-dot"/>Your analysis workspace</div><span className={`service-status ${connection}`}><i/>{connection==='connecting'?'Connecting':connection==='offline'?'Service offline':health?.unified_ready?'Ready to analyze':'Models need setup'}</span></div>
        <div className="analysis-layout">
          <section className="upload-card panel"><div className="card-heading"><h2>Start with your media</h2><span>01</span></div><div className="media-switch" role="group" aria-label="Media type"><button aria-pressed={!isVideo} disabled={processing} onClick={()=>switchMedia('image')}><ImageIcon size={17}/>Image</button><button aria-pressed={isVideo} disabled={processing} onClick={()=>switchMedia('video')}><Film size={17}/>Video</button></div>
          <input ref={input} type="file" accept={isVideo?'.mp4':'.jpg,.jpeg,.png,.webp'} hidden onChange={e=>{choose(e.target.files[0]);e.target.value='';}}/>
          {file||result?<div className="selected-media"><div className="preview-stage">{isVideo&&file?<video ref={player} src={preview} controls muted preload="metadata" onError={()=>setPlaybackError(true)} aria-label="Selected video"/>:<img src={job?.id?`/api/analyses/${job.id}/preview`:preview} alt="Selected media preview"/>}{processing&&<div className="preview-scanning" aria-hidden="true"/>}</div><div className="selected-info"><span className="file-icon">{isVideo?<Film size={18}/>:<ImageIcon size={18}/>}</span><div><strong>{file?.name||job.filename}</strong><small>{file?`${(file.size/1024/1024).toFixed(2)} MB`:'Saved analysis'}{result?` · ${result.width} × ${result.height}`:''}</small></div><button className="icon-button" disabled={processing} onClick={clear} aria-label="Clear selected media"><X size={17}/></button></div><button className="change-file" disabled={processing} onClick={()=>input.current.click()}><RotateCcw size={13}/>Choose another file</button></div>:<button className={`dropzone ${drag?'dragging':''}`} onClick={()=>input.current.click()} onDragOver={e=>{e.preventDefault();setDrag(true);}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);choose(e.dataTransfer.files[0]);}}><span className="upload-glyph"><UploadCloud size={31} strokeWidth={1.5}/></span><strong>Drop {isVideo?'a video':'an image'} here</strong><span>or <b>browse files</b> from your device</span><small>{isVideo?`MP4 · Up to ${import.meta.env.VITE_HOSTED?3:50} MB · 30 seconds`:`JPG, PNG, WebP · Up to ${import.meta.env.VITE_HOSTED?3:10} MB`}</small></button>}
          <div className="upload-privacy"><LockKeyhole size={14}/><span>{hosted?'Your media is processed on this server. This workspace shares saved history with authorized operators.':'Your media is analyzed locally. Saved previews and results stay in history until you delete them.'}</span></div>
          {playbackError&&<p className="inline-note">This video codec cannot play in the browser. Sampled-frame analysis may still work.</p>}
          {error&&<div className="error" role="alert">{error}</div>}
          {connection==='offline'&&<p className="inline-note">The service is offline. This page reconnects automatically.</p>}
          <button className="primary-button" disabled={!file||processing||!health?.unified_ready} onClick={submit}>{processing?<><LoaderCircle size={18} className="spin"/>{job?.stage||'Uploading media'}</>:<>Analyze {isVideo?'video':'image'}<ArrowUpRight size={18}/></>}</button>
          {processing&&<progress className="analysis-progress" max="100" value={isVideo?(job?.progress||0):undefined} aria-label="Analysis progress"/>}
          <div className="workflow-line">{['Upload','Analyze','Review'].map((text,i)=><span key={text} className={i<currentStep?'completed':i===currentStep?'current':''}><i>{i<currentStep?<Check size={10}/>:i+1}</i>{text}{i<2&&<ChevronRight size={12}/>}</span>)}</div>
          </section>
          <section className="result-card panel" aria-live="polite"><div className="card-heading"><h2>Your result, at a glance</h2><span className={`status-tag ${result?'complete':''}`}>{result?'COMPLETE':processing?'ANALYZING':'READY WHEN YOU ARE'}</span></div>{result?<ResultCard result={result}/>:<div className="awaiting-result"><div className={`empty-scan ${processing?'working':''}`}><ScanFace size={62} strokeWidth={1}/><span/></div><h3>{processing?'Connecting the evidence…':job?.status==='failed'?'We couldn’t complete this check.':'Clarity starts with a check.'}</h3><p>{processing?job?.stage:job?.status==='failed'?job.error:'Upload your media. We’ll bring the important findings together in one simple summary.'}</p><div className="result-preview-labels">{['Verdict','Media type','Confidence','Reason'].map((item,i)=><span key={item}><i>0{i+1}</i>{item}</span>)}</div></div>}</section>
        </div>
        {result&&<><AnalysisDetails key={job.id} job={job} onSeek={seconds=>{if(player.current?.readyState>0)player.current.currentTime=seconds;}} playbackAvailable={!!file}/><div className="export-bar"><div><FileDown size={20}/><div><strong>Keep the full picture.</strong><small>{job.saved?'Saved to workspace history.':job.history_error||'You can download this result.'}</small></div></div><div><a href={`/api/analyses/${job.id}/report.pdf`} download><FileDown size={15}/>PDF report</a><a href={`/api/analyses/${job.id}/report.json`} download><Braces size={15}/>JSON</a></div></div></>}
      </section><ProcessSteps hosted={hosted}/></>}
    </main><footer className="site-footer"><a className="brand" href="#analyzer"><ScanFace size={19}/>VeriTrace.</a><span>More context. Better judgment.</span><span>Private processing · v0.7</span></footer>
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);
