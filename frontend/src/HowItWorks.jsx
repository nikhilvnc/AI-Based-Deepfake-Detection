import React from 'react';

export default function HowItWorks() {
  return <section className="method how-it-works" id="method"><div className="method-title"><h2>How your analysis works</h2></div><p>From one upload to an understandable result, with evidence you can inspect.</p>
    <div className="explanation-steps">{[
      ['Choose the right analysis','AI-generated image mode examines the whole scene, without requiring a face. Facial deepfake mode examines portraits. Upload JPG, PNG or WebP images, or MP4 facial videos up to 30 seconds.'],
      ['Run a local AI model','SigLIP scores whole-image generation; ViT scores up to four frontal face crops. These models have different tasks and their scores are not combined. Video mode samples facial frames, without audio.'],
      ['Read the score and its sensitivity','A raw model score is a signal, not a calibrated probability of authenticity. The four processing probes show how the score responds to routine degradation. Stable scores can still be wrong.'],
      ['Inspect and export the evidence','Whole-image analysis includes an occlusion heatmap; facial images also include Grad-CAM. Warm colors show model influence, not proven edits. Save a PDF or JSON report, or reopen the result from history.']
    ].map(([title,body],i)=><article key={title}><span className="workflow-number">0{i+1}</span><h3>{title}</h3><p>{body}</p></article>)}</div>
    <div className="reading-guide"><h3>What do the numbers and colors mean?</h3><p><strong>Confidence:</strong> how often a prediction can be expected to be correct after validation. It is currently unavailable.</p><p><strong>Manipulation score:</strong> the model’s raw fake-class output. A high score alone does not prove an image is fake.</p><p><strong>Heatmap:</strong> regions that influenced the model. A blank map does not prove the image is real, and a bright area is not a verified manipulation boundary.</p><p><strong>Your files:</strong> processing happens locally. Saved previews, evidence and results remain in Analysis history until you delete them; original uploads are not retained.</p></div>
  </section>;
}
