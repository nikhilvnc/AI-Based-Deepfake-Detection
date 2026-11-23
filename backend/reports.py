"""Local, on-demand analysis PDF. All user strings are escaped."""
import io
import unicodedata
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether


GREEN = colors.HexColor('#294d35')
PALE = colors.HexColor('#eef3e8')


def text(value):
    # Standard embedded PDF fonts cannot represent arbitrary Unicode. Show
    # unsupported filename characters as explicit escapes, not missing glyphs.
    return escape(unicodedata.normalize('NFKD',str(value)).encode('ascii','backslashreplace').decode())


def score(value):
    return 'Unscored' if value is None else f'{value*100:.1f} / 100'


def build_report(job):
    if job.get('result',{}).get('analysis_mode')=='auto':
        from backend.reports_v07 import build_report as build_unified_report
        return build_unified_report(job)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=45,bottomMargin=45,
                            title='VeriTrace analysis report',author='VeriTrace local research platform')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='VTTitle',fontName='Helvetica-Bold',fontSize=24,leading=29,textColor=GREEN,spaceAfter=10))
    styles.add(ParagraphStyle(name='VTBody',fontName='Helvetica',fontSize=9,leading=13,textColor=colors.HexColor('#405443'),spaceAfter=7,wordWrap='CJK'))
    styles.add(ParagraphStyle(name='VTSection',fontName='Helvetica-Bold',fontSize=13,leading=17,textColor=GREEN,spaceBefore=13,spaceAfter=9,keepWithNext=True))
    styles.add(ParagraphStyle(name='VTCell',fontName='Helvetica',fontSize=8,leading=11,wordWrap='CJK'))
    story = []
    def p(value,style='VTBody'): return Paragraph(text(value),styles[style])
    def heading(value): story.append(p(value,'VTSection'))
    def table(rows,widths=None):
        t = Table([[p(c,'VTCell') for c in row] for row in rows],colWidths=widths or [150,361],repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('TEXTCOLOR',(0,0),(-1,0),GREEN),
                               ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),
                               ('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#dce6d4'))]))
        story.append(t)
    def image_blob(blob,max_w=220,max_h=170):
        obj = Image(io.BytesIO(blob))
        ratio = min(max_w/obj.imageWidth,max_h/obj.imageHeight)
        obj.drawWidth,obj.drawHeight = obj.imageWidth*ratio,obj.imageHeight*ratio
        return obj
    result = job.get('result',{})
    general = result.get('analysis_mode') == 'general'
    story.extend([p('VERITRACE','VTTitle'),p('MEDIA ANALYSIS REPORT | Research prototype | v'+job.get('app_version','0.4.0')),
                  p('Not an authenticity certificate. Scores are uncalibrated and verdict thresholds have not been validated.')])
    table([['Analysis record','Details'],['Filename',job.get('filename','Untitled')],['Analysis ID',job['id']],
           ['Created (UTC)',job.get('created_at','Not recorded')],['Completed (UTC)',job.get('completed_at','Not recorded')],
           ['Media / status',f"{result.get('media_type',job.get('media_type','image'))} / {job['status']}"],
           ['Input SHA-256',job.get('input_sha256','Not recorded')]])
    heading('01 / Result and interpretation')
    table([['Measure','Result'],['Verdict',result.get('verdict','Analysis failed')],
           ['Raw score (video: mean sample score)',score(result.get('score'))],['Peak video sample',score(result.get('peak_score')) if result.get('media_type') == 'video' else 'Not applicable'],
           ['Runtime',str(result.get('elapsed_seconds','Unavailable'))+' seconds'],['Confidence calibration','Not available; no calibrated confidence is asserted.']])
    story.append(p(result.get('reason',job.get('error','No result available.'))))
    if result.get('aggregation'): story.append(p(result['aggregation']))
    robustness = result.get('robustness')
    if robustness:
        heading('Processing sensitivity / heuristic review cues')
        if robustness.get('error'):
            story.append(p(robustness['error']))
        else:
            rows = [['Input condition', 'Raw score', 'Change (points)']]
            rows.append(['Original', score(result.get('score')), 'Reference'])
            for check in robustness['checks']:
                rows.append([check['transformation'], score(check['score']), f"{check['score_shift']*100:+.2f}"])
            table(rows, [250, 131, 130])
            story.append(p(f"Review priority: {robustness['review_priority']} (heuristic). Diagnostic class flips: {robustness['diagnostic_flips']} / 4. These are not validated verdict thresholds."))
            for flag in robustness['flags']: story.append(p(flag))
            if robustness.get('additional_attribution_views'):
                alignment = robustness.get('worst_map_alignment')
                story.append(p(f"Targeted map audit: {robustness['worst_transformation']}. Positive-map cosine: {alignment if alignment is not None else 'Unavailable; negligible positive support'}."))
            story.append(p(robustness['note']))
            story.append(p(robustness.get('scope', '')))
    if not general:
        story.append(p('Known baseline failure: a genuine-source encoded demo received high fake scores. Compression and framing can cause false alarms. A high score is not proof of manipulation.'))
    if result.get('frames'):
        story.append(PageBreak())
        heading('Video sampling coverage')
        story.append(p(f"{result['sampled_frames']} of {result['total_frames']} frames classified ({result['coverage']*100:.1f}%). {result['scored_frames']} samples had usable faces. Duration estimate: {result['duration_seconds']:.2f} seconds."))
        rows = [['Frame (1-based)','Timestamp (s)','Raw score','Face detections']]
        for frame in result['frames']:
            rows.append([frame['index']+1,f"{frame['timestamp']:.3f}",score(frame['score']),frame['detected_faces']])
        table(rows,[100,120,150,141])
        story.append(p('Sparse sampling can miss brief edits. No-face samples are unscored. Timestamps may use nominal-FPS estimates where decoder timing is unavailable.'))
    faces = result.get('faces',[])
    if job.get('preview') or faces:
        if not general: story.append(PageBreak())
        heading('02 / Visual evidence')
    if job.get('preview') and not general:
        story.append(image_blob(job['preview'],240,150))
        story.append(p('Resized preview; for video this is the peak sampled frame. Original upload bytes are not embedded.'))
    if result.get('image_evidence'):
        heading('Whole-image AI-generation attribution')
        evidence = result['image_evidence']
        assets = job.get('evidence_images', {}).get(0, {})
        if assets.get('original') and assets.get('overlay'):
            pair = Table([[image_blob(assets['original'],190,175), image_blob(assets['overlay'],190,175)],
                          [p('Resized whole image','VTCell'), p('AI-class occlusion influence','VTCell')]], colWidths=[255,256])
            story.append(KeepTogether([pair]))
        story.append(p(evidence.get('explanation', evidence.get('error', 'Attribution unavailable.'))))
        story.append(p('Warm colors indicate model influence, not verified altered pixels. A blank map is not evidence of authenticity.'))
    if faces:
        heading('03 / Face evidence and input quality')
        if result.get('representative_frame'):
            story.append(p(f"These faces belong to the peak sampled video frame at {result['representative_frame']['timestamp']:.3f} seconds."))
        for i,face in enumerate(faces):
            heading(f"Face {i+1} | raw score {score(face['score'])}")
            q = face.get('quality',{})
            story.append(p(f"Original face: {q.get('face_width','?')} x {q.get('face_height','?')} px. Edge detail at 224 px: {q.get('sharpness_224','?')}. Mean brightness: {q.get('mean_brightness','?')} / 255."))
            story.append(p('; '.join(q.get('warnings',[])) or 'No heuristic quality flags. This does not imply reliability.'))
            assets = job.get('evidence_images',{}).get(i,{})
            if assets.get('original') and assets.get('overlay'):
                pair = Table([[image_blob(assets['original'],190,175),image_blob(assets['overlay'],190,175)],
                              [p('Original model crop','VTCell'),p('Relative positive attribution','VTCell')]],colWidths=[255,256])
                pair.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
                story.append(KeepTogether([pair]))
            evidence = face.get('evidence',{})
            story.append(p(evidence.get('explanation',evidence.get('error','Attribution unavailable.'))))
        story.append(p('Attribution: 4 x 4 fake-class occlusion with mean-RGB replacement. Bright regions indicate a larger score decrease when masked, scaled within each face. This is not a verified manipulation mask. Masking may itself introduce artifacts.'))
    stability = result.get('stability')
    if faces:
        story.append(PageBreak())
    if not general: heading('04 / Optional stability diagnostics')
    if stability and not stability.get('error'):
        story.append(p(f"Face {stability['face_index']+1}. Original fake score: {score(stability['original_score'])}. Largest absolute shift: {stability['max_absolute_shift']*100:.2f} score points."))
        rows = [['Transformation','Raw score','Shift (points)','Map cosine']]
        for check in stability['checks']:
            rows.append([check['transformation'],score(check['score']),f"{check['score_shift']*100:+.2f}",
                         'Unavailable' if check['positive_map_cosine'] is None else f"{check['positive_map_cosine']:.3f}"])
        table(rows,[180,110,110,111])
        story.append(p(stability['scope']))
        story.append(p(stability['note']))
    elif not general:
        story.append(p(stability.get('error') if stability else 'Not requested or no usable face. No stability result is asserted.'))
    heading('03 / Model provenance and limitations' if general else '05 / Model provenance and limitations')
    table([['Model record','Value'],['Repository',result.get('model_id','Not available')],['Immutable revision',result.get('revision','Not available')],
           ['Device',result.get('device','cpu')],['Thresholds / calibration','Not validated / not calibrated']])
    for limitation in result.get('limitations',[]): story.append(p('- '+limitation))
    story.append(p('Local retention: saved metadata, resized previews, sampled frames and evidence remain in local history until deleted. Original videos are removed after processing. Deleting local history cannot remove report copies already downloaded.'))
    def page_footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#dce6d4')); canvas.line(42,32,A4[0]-42,32)
        canvas.setFont('Helvetica',8); canvas.setFillColor(GREEN)
        canvas.drawString(42,20,'VeriTrace | Research prototype | Uncalibrated model output')
        canvas.drawRightString(A4[0]-42,20,str(doc.page))
    doc.build(story,onFirstPage=page_footer,onLaterPages=page_footer)
    return buffer.getvalue()
