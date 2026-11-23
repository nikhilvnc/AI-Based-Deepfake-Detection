import React from 'react';
import {ShieldCheck,ShieldAlert, CircleHelp, Sparkles, MessageSquareText} from 'lucide-react';
import {confidenceLevel} from './confidence.js';

export default function ResultCard({result}) {
  const modern=result.analysis_mode==='auto';
  const verdict=modern && ['REAL','FAKE','INCONCLUSIVE'].includes(result.verdict) ? result.verdict : 'INCONCLUSIVE';
  const Icon=verdict==='REAL'?ShieldCheck:verdict==='FAKE'?ShieldAlert:CircleHelp;
  const confidence=modern && Number.isFinite(result.confidence)?result.confidence:null;
  const band=confidenceLevel(confidence);
  return <div className={`result-summary tone-${verdict.toLowerCase()}`}>
    <div className="verdict-block"><span className="field-label">01 / VERDICT</span><div><span className="verdict-icon"><Icon size={27}/></span><h2>{verdict}</h2></div><span className="estimate-label">Automated screening result</span></div>
    <div className="result-pair"><div className="type-block"><span className="field-label">02 / MEDIA TYPE</span><Sparkles size={19}/><h3>{result.media_assessment || 'Undetermined'}</h3></div><div className="confidence-block"><span className="field-label">03 / MODEL CONFIDENCE</span><strong className="confidence-level">{band?.label || 'Unavailable'}</strong><div className="confidence-track" aria-hidden="true"><i style={{width:`${(band?.level || 0)/3*100}%`}}/></div><p>{!band?'Run a new analysis for the updated summary.':verdict==='INCONCLUSIVE'?`Underlying signal leans ${result.confidence_label}; verdict withheld.`:'Support for this model verdict.'}</p></div></div>
    <div className="reason-block"><span className="field-label">04 / WHY THIS RESULT</span><div><MessageSquareText size={19}/><p>{modern?result.reason:'This saved analysis used an earlier workflow. Its evidence is available, but no new verdict or confidence has been inferred.'}</p></div></div>
    <p className="confidence-footnote">{band?'Confidence levels describe the strength of uncalibrated model support.':'Earlier results retain their original evidence.'}</p>
  </div>;
}
