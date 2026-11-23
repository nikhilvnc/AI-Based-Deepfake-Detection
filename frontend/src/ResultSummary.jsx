import React from 'react';
import {CircleHelp, FileSearch} from 'lucide-react';

export default function ResultSummary({result,expanded,onToggle}) {
  // Classification must come from a validated backend policy, never a UI cutoff.
  const verdict = result.calibrated && ['Fake','Real'].includes(result.verdict) ? result.verdict : 'Inconclusive';
  const confidence = result.calibrated && Number.isFinite(result.confidence) && result.confidence >= 0 && result.confidence <= 1 ? `${(result.confidence*100).toFixed(1)}%` : 'Not available';
  const scored = Number.isFinite(result.score);
  const general = result.analysis_mode === 'general';
  const reason = general ? result.reason : !result.faces?.length ? 'We could not find a usable face. Try a larger, well-lit, front-facing photo.' : verdict === 'Inconclusive' ? 'Face-model signals are available. Review the score, processing sensitivity, and visual evidence together.' : result.reason;
  return <div className={`simple-result verdict-${verdict.toLowerCase()}`}>
    <span className="eyebrow">{general ? 'WHOLE-IMAGE AI SIGNAL' : 'FACIAL MANIPULATION SIGNAL'}</span>
    {scored && <div className="risk-score"><strong>{(result.score*100).toFixed(1)}<small>/ 100</small></strong><span>Uncalibrated {general ? 'AI-generation' : 'manipulation'} risk score</span><div className="risk-track"><i style={{left:`${result.score*100}%`}}/></div><div className="risk-labels"><span>Lower model signal</span><span>Higher model signal</span></div></div>}
    <div className="verdict-title"><CircleHelp size={23}/><h2>{scored ? 'Needs interpretation' : 'Unsupported input'}</h2></div>
    <div className="confidence-summary"><span>Model confidence</span><strong>{confidence}</strong></div>
    {confidence === 'Not available' && <p className="confidence-note">Confidence is not calibrated for this model. Its raw score is not a probability of being correct.</p>}
    <h3>Why this result?</h3><p>{reason}</p>
    <button className="primary-button" aria-expanded={expanded} aria-controls="full-report" onClick={onToggle}><FileSearch size={18}/>{expanded ? 'Hide full report' : 'View full report'}</button>
    <small>{general ? 'Whole-image heatmap · Processing checks · Downloadable report' : 'Face details · Heatmaps · Quality checks · Downloadable report'}</small>
  </div>;
}
