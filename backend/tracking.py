"""Conservative adjacent-sample box tracking; never claims biometric identity."""


def overlap(a,b):
    x = max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    y = max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    intersection = x*y
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection) if intersection else 0.


def track_faces(frames, minimum_iou=.3):
    tracks, previous = [], []
    for frame in frames:
        current = frame['faces']
        # Only mutually unambiguous links survive; crossings start new tracks.
        candidates = {(i,j):overlap(face['box'],old['box']) for i,face in enumerate(current)
                      for j,old in enumerate(previous) if overlap(face['box'],old['box']) >= minimum_iou}
        for i,face in enumerate(current):
            links = [j for ii,j in candidates if ii == i]
            if len(links) == 1 and sum(j == links[0] for _,j in candidates) == 1:
                track_id = previous[links[0]]['track_id']
            else:
                track_id = len(tracks)+1
                tracks.append({'track_id':track_id,'samples':[]})
            face['track_id'] = track_id
            tracks[track_id-1]['samples'].append({'frame_index':frame['index'],'timestamp':frame['timestamp'],'score':face['score']})
        previous = current
    for track in tracks:
        scores = [s['score'] for s in track['samples']]
        track.update(mean_score=sum(scores)/len(scores),peak_score=max(scores),sample_count=len(scores),
                     temporal_score_range=max(scores)-min(scores))
    return tracks
