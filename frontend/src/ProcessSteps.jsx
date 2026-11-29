import React from 'react';
import {Upload,ScanFace,ArrowRight,Image,Check} from 'lucide-react';

export default function ProcessSteps({hosted=false}){
  const steps=[
    {title:'One upload. No guesswork.',text:'Choose an image or a short video. We check its format and prepare it for analysis.',visual:'upload'},
    {title:'Look at the whole picture.',text:'The system checks the full image and any detected human faces. Videos are sampled across their duration.',visual:'face'},
    {title:'Check the signal holds up.',text:'Compression, resizing and blur checks reveal changing predictions. Grad-CAM highlights regions influencing the model.',visual:'layers'},
    {title:'Get an answer you can inspect.',text:'Read the verdict, likely media type, model confidence and reason. Expand the evidence or download your report.',visual:'result'}
  ];
  return <section className="how-section" id="how-it-works"><div className="how-title"><div><span className="eyebrow">FROM UPLOAD TO UNDERSTANDING</span><h2>A little clarity.<br/><span>At every step.</span></h2></div><p>Two media choices. One guided analysis.<br/>Here’s what happens behind your result.</p></div><div className="how-grid">{steps.map((step,i)=><article key={step.title} className="how-card"><div className={`step-illustration ${step.visual}`} aria-hidden="true">{step.visual==='upload'?<><div className="mini-file"><Image size={31}/><span/><span/></div><b><Upload size={17}/></b></>:step.visual==='face'?<><div className="mini-face"><ScanFace size={68} strokeWidth={1}/><i/><i/><i/></div><span className="scan-line"/></>:step.visual==='layers'?<><div className="layer-card back"/><div className="layer-card mid"/><div className="layer-card front"><span/><span/><span/><span/><span/><span/></div></>:<div className="mini-result"><span><Check size={14}/> Analysis complete</span><i/><i/><div><b/><b/><b/></div></div>}</div><div className="step-number">0{i+1}<ArrowRight size={15}/></div><h3>{step.title}</h3><p>{step.text}</p></article>)}</div><div className="how-bottom"><span><Check size={15}/> {hosted?'Protected workspace':'No account needed'}</span><span><Check size={15}/> {hosted?'Processed on this server':'Analysis stays on this device'}</span><span><Check size={15}/> Evidence you can revisit</span></div></section>;
}
