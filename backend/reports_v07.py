"""Report export for automatic image/video screening; same summary as the UI."""
import io
from xml.sax.saxutils import escape
import unicodedata

from PIL import Image as PILImage, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, PageBreak, KeepTogether


def safe(value):
    return escape(unicodedata.normalize('NFKD',str(value)).encode('ascii','backslashreplace').decode())


def build_report(job):
    result=job['result'];buffer=io.BytesIO()
    document=SimpleDocTemplate(buffer,pagesize=A4,leftMargin=42,rightMargin=42,topMargin=40,bottomMargin=42,
                              title='VeriTrace analysis report',author='VeriTrace')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='VTBody',fontName='Helvetica',fontSize=9,leading=14,spaceAfter=8,textColor=colors.HexColor('#516859'),wordWrap='CJK'))
    styles.add(ParagraphStyle(name='VTHeading',fontName='Helvetica-Bold',fontSize=15,leading=20,spaceBefore=14,spaceAfter=12,keepWithNext=True,textColor=colors.HexColor('#245b49')))
    styles.add(ParagraphStyle(name='VTTitle',fontName='Helvetica-Bold',fontSize=27,leading=32,spaceAfter=9,textColor=colors.HexColor('#245b49')))
    def p(value,style='VTBody'):return Paragraph(safe(value),styles[style])
    def picture(blob,w=240,h=200):
        item=Image(io.BytesIO(blob));scale=min(w/item.imageWidth,h/item.imageHeight)
        item.drawWidth=item.imageWidth*scale;item.drawHeight=item.imageHeight*scale
        return item
    def table(rows,widths=[145,366]):
        item=Table([[p(cell) for cell in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
        item.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eef3e7')),
                                  ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),9),
                                  ('BOTTOMPADDING',(0,0),(-1,-1),6),
                                  ('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#dfe7d7'))]))
        return item
    confidence=result.get('confidence')
    confidence_text=f'{confidence*100:.1f}%' if confidence is not None else 'Unavailable'
    if result['verdict']=='INCONCLUSIVE' and confidence is not None:
        confidence_text+=f" support for {result['confidence_label']}; final verdict withheld"
    story=[p('VeriTrace.','VTTitle'),p('MEDIA ANALYSIS / '+result['media_type'].upper()),
           table([['Analysis','Record'],['File',job.get('filename','Untitled')],['Analysis ID',job['id']],
                  ['Completed (UTC)',job.get('completed_at','Not recorded')],['Input SHA-256',job.get('input_sha256','Not recorded')]]),
           p('Your result, at a glance','VTHeading'),
           table([['Summary','Finding'],['01 / Verdict',result['verdict']],['02 / Media type',result['media_assessment']],
                  ['03 / Model confidence',confidence_text],['04 / Reason',result['reason']]]),
           p(result['confidence_note']+' These are uncalibrated screening estimates, not an authenticity certificate.'),
           p('Key observations','VTHeading')]
    story.extend(p('- '+observation) for observation in result['observations'])
    story.append(p(f"Processing time: {result['elapsed_seconds']} seconds. Image/frame size: {result['width']} x {result['height']} pixels."))
    story.extend([PageBreak(),p('Facial features and Grad-CAM','VTHeading')])
    if result.get('representative_frame'):
        story.append(p(f"Video evidence is from the representative sampled frame at {result['representative_frame']['timestamp']:.2f}s. Audio and frames between samples were not analyzed."))
    preview=job.get('preview')
    if preview:
        canvas=PILImage.open(io.BytesIO(preview)).convert('RGB');draw=ImageDraw.Draw(canvas)
        sx,sy=canvas.width/result['width'],canvas.height/result['height']
        for subject in result.get('subjects',[]):
            x,y,w,h=subject['box'];color='#42bd8d' if subject['kind']=='human' else '#d5a14d'
            draw.rectangle([x*sx,y*sy,(x+w)*sx,(y+h)*sy],outline=color,width=max(2,canvas.width//250))
            for px,py in subject.get('landmarks',{}).values():
                px,py=px*sx,py*sy;radius=max(2,canvas.width//150)
                draw.ellipse([px-radius,py-radius,px+radius,py+radius],fill=color)
        annotated=io.BytesIO();canvas.save(annotated,'JPEG',quality=92)
        heat=job.get('evidence_images',{}).get(99,{}).get('gradcam')
        if heat:
            comparison=Table([[picture(annotated.getvalue()),picture(heat)],
                              [p('Detected face regions and measured human landmarks'),p('Whole-image Grad-CAM / AI-class influence')]],colWidths=[255,256])
            story.append(KeepTogether([comparison]))
        else:story.extend([picture(annotated.getvalue()),p('Whole-image Grad-CAM unavailable; no heatmap is asserted.')])
    story.append(p('Warm areas influenced the model output; they are not verified manipulated pixels. A blank heatmap is not evidence of authenticity.'))
    subjects=result.get('subjects',[])
    story.append(p(f"{sum(s['kind']=='human' for s in subjects)} human and {sum(s['kind']=='cat' for s in subjects)} cat face regions displayed. Human landmarks locate eyes, nose and mouth corners. Cat landmarks and other animal species are not supported. Detection does not prove that a depicted face is genuine."))
    probe=result.get('robustness')
    if probe and probe.get('checks'):
        story.append(p('Processing consistency','VTHeading'))
        rows=[['Condition','AI signal'],['Original',f"{result['general_score']*100:.1f}%"]]
        rows.extend([check['transformation'],f"{check['score']*100:.1f}%"] for check in probe['checks'])
        story.append(table(rows,[340,171]))
        story.append(p('These are raw AI-class scores, not verdict confidence. For video, this table describes the representative frame.'))
    story.append(p('Analysis record','VTHeading'))
    story.append(p('Policy: '+result['policy_version']+'. Heuristic screening thresholds are not independently validated.'))
    for model in result.get('models',[]):story.append(p(f"{model['role']}: {model['id']} / {model['revision']}"))
    story.append(p('Saved previews, results and evidence remain in this deployment until deleted. Original uploads are not retained after processing. Downloaded report copies are independent of saved history.'))
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#dfe7d7'));canvas.line(42,31,A4[0]-42,31)
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#72846c'))
        canvas.drawString(42,20,'VeriTrace / Automated screening estimate')
        canvas.drawRightString(A4[0]-42,20,str(doc.page))
    document.build(story,onFirstPage=footer,onLaterPages=footer)
    return buffer.getvalue()
