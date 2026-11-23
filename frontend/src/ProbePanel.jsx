import React, {useState} from 'react';

export function ProbePanel({result}) {
  const probe = result.robustness;
  if (!probe) return null;
  if (probe.error) return <section className="panel probe-panel"><h3>Processing sensitivity</h3><p>{probe.error}</p></section>;
  return <section className="panel probe-panel">
    <div className="probe-heading"><div><div className="eyebrow">REAL-WORLD PROCESSING CHECK</div><h2>Does the signal hold up?</h2></div><span className="result-badge">4 TRANSFORMATIONS</span></div>
    <p>JPEG compression, reduced resolution, and blur can change a detector’s answer. Compare the same input under each condition.</p>
    <div className="probe-bars">{[{transformation:'Original',score:result.score},...probe.checks].map(check=><div className="probe-row" key={check.transformation}><span>{check.transformation}</span><div className="probe-track"><i style={{width:`${check.score*100}%`}}/></div><strong>{(check.score*100).toFixed(1)}</strong></div>)}</div>
    <div className="probe-metrics"><div><small>LARGEST SCORE SHIFT</small><strong>{(probe.max_absolute_shift*100).toFixed(1)} <em>points</em></strong></div><div><small>DIAGNOSTIC CLASS FLIPS</small><strong>{probe.diagnostic_flips} <em>/ 4</em></strong></div><div><small>REVIEW PRIORITY · HEURISTIC</small><strong>{probe.review_priority}</strong></div></div>
    {probe.flags.length > 0 && <ul>{probe.flags.map(flag=><li key={flag}>{flag}</li>)}</ul>}
    {probe.additional_attribution_views > 0 && <p><strong>Targeted evidence audit:</strong> {probe.worst_transformation}. Positive-map alignment: {probe.worst_map_alignment == null ? 'unavailable (insufficient positive support)' : `${probe.worst_map_alignment.toFixed(3)} cosine`}. One transformed map was computed after the four score probes.</p>}
    <p className="probe-note">{probe.note} {probe.scope}</p>
  </section>;
}

export function ImageEvidence({job}) {
  const [view,setView] = useState('overlay');
  const evidence = job.result.image_evidence;
  if (!evidence) return null;
  return <section className="panel image-evidence"><div className="probe-heading"><div><div className="eyebrow">VISUAL EVIDENCE</div><h2>What influenced the AI score?</h2></div><div className="view-picker"><button aria-pressed={view==='original'} onClick={()=>setView('original')}>Original</button><button aria-pressed={view==='overlay'} onClick={()=>setView('overlay')}>Heatmap</button></div></div>
    {evidence.error ? <p>{evidence.error}</p> : <div className="image-evidence-grid"><img src={`/api/analyses/${job.id}/evidence/0/${view}`} alt={view==='overlay'?'Whole-image AI-class occlusion attribution':'Whole image resized to model input'}/><div><h3>16 regions. One explainable signal.</h3><p>Each region is masked in turn. Warm regions show where masking lowered the model’s AI-generation score.</p><div className="legend"><span className="legend-gradient"/><span>Less influence</span><span>More influence</span></div><p><strong>{evidence.explanation}</strong></p><p>Colors show model influence, not proven manipulation. A blank heatmap does not mean an image is genuine. The model sees a resized 224 × 224 image.</p></div></div>}
  </section>;
}
