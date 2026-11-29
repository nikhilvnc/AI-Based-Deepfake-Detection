import React,{useEffect,useRef,useState} from 'react';
import {confidenceLevel} from './confidence.js';

export default function HistoryPanel({onOpen,onDeleted,disabled,refreshKey,hosted=false}) {
  const [data,setData] = useState({items:[],total:0}),[offset,setOffset] = useState(0),[error,setError] = useState(''),[pending,setPending] = useState(null),[loading,setLoading] = useState(false);
  const [fetching,setFetching] = useState(true);
  const request = useRef(null);
  async function refresh() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setFetching(true);
    try {
      const response = await fetch(`/api/history?limit=5&offset=${offset}`,{signal:controller.signal});
      if(!response.ok) throw new Error('Local history is unavailable.');
      const next = await response.json();
      if(controller.signal.aborted) return;
      if(offset>0 && offset>=next.total) {
        setOffset(Math.max(0,Math.floor((next.total-1)/5)*5));
      } else {
        setData(next);
      }
      setPending(null); setError('');
    } catch(e) {
      if(!controller.signal.aborted) setError(e.message);
    } finally {
      if(!controller.signal.aborted) setFetching(false);
    }
  }
  useEffect(()=>{refresh();return()=>request.current?.abort();},[offset,refreshKey]);
  async function remove(id) {
    setLoading(true);
    try {const response = await fetch(`/api/analyses/${id}`,{method:'DELETE'}); if(!response.ok) throw new Error('Could not delete this analysis.'); setPending(null); onDeleted(id); if(data.items.length === 1 && offset>0) setOffset(Math.max(0,offset-5)); else await refresh();}
    catch(e) {setError(e.message);} finally {setLoading(false);}
  }
  return <section className="panel history-panel" id="history" tabIndex={-1}><div className="panel-head"><div><h2>Analysis history</h2><span className="history-count">{data.total} saved</span></div><button className="subtle-button" onClick={refresh} disabled={loading || fetching}>Refresh history</button></div><div className="history-body" aria-busy={fetching || loading}><p>{hosted?'Stored in this protected server workspace: results, resized previews, sampled frames, and evidence.':'Stored only on this device: results, resized previews, sampled frames, and evidence.'} Original videos are not retained. Saved records remain until deleted.</p>{error && <div role="alert" className="error">{error}</div>}{fetching ? <p role="status">Loading saved analyses…</p> : error && data.items.length === 0 ? <p>Use Refresh history to try again.</p> : data.items.length === 0 ? <div className="history-empty">Your completed analyses will appear here.</div> : <div className="history-list">{data.items.map(item=><div className="history-item" key={item.id}><div className="history-item-main"><span className="history-type">{item.media_type === 'video' ? 'Video' : 'Image'}</span><div><strong title={item.filename}>{item.filename}</strong><small>{new Date(item.created_at).toLocaleString()} · {item.verdict || item.status}{item.stability_checked ? ' · Stability checked' : ''}</small></div><span className="history-score">{confidenceLevel(item.confidence)?.label || 'Unavailable'}<small className="history-confidence-note">model support</small></span></div><div className="history-actions"><button onClick={()=>onOpen(item.id)} disabled={disabled || loading}>Open analysis</button><a href={`/api/analyses/${item.id}/report.pdf`} download>PDF</a><button className="delete-link" onClick={()=>setPending(item.id)} disabled={disabled || loading}>Delete</button></div>{pending === item.id && <div className="delete-confirm"><span>Permanently delete this record and its saved evidence? Downloaded report copies will remain.</span><button onClick={()=>setPending(null)} disabled={loading}>Cancel</button><button className="confirm-delete" onClick={()=>remove(item.id)} disabled={disabled || loading}>Delete saved analysis</button></div>}</div>)}</div>}<div className="history-pages"><button disabled={offset===0 || loading || fetching} onClick={()=>setOffset(Math.max(0,offset-5))}>Previous</button><span>{data.total ? `${offset+1}–${Math.min(offset+5,data.total)} of ${data.total}` : 'No saved records'}</span><button disabled={offset+5>=data.total || loading || fetching} onClick={()=>setOffset(offset+5)}>Next</button></div></div></section>;
}
