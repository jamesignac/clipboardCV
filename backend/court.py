"""Image coordinates are normalized. World coordinates are NBA feet, origin far left."""
import cv2
import numpy as np

LEFT = [(0,0),(0,3),(0,17),(0,33),(0,47),(0,50),(5.25,25),
        (9.17,3),(9.17,47),(19,17),(19,25),(19,33),(28,0),(29,25),(28,50)]
POINTS = np.float32(LEFT + [(47,0),(47,25),(47,50)] + [(94-x,y) for x,y in LEFT[12:]] +
                    [(94-x,y) for x,y in LEFT[9:12]] + [(94-x,y) for x,y in LEFT[7:9]] +
                    [(88.75,25)] + [(94-x,y) for x,y in LEFT[:6]])


def project(matrix, xy):
    return cv2.perspectiveTransform(np.float32(xy).reshape(1, -1, 2), np.asarray(matrix, float))[0]


def fit(source, target, manual=False):
    src, dst = np.float32(source), np.float32(target)
    if len(src) < (4 if manual else 6) or cv2.contourArea(cv2.convexHull(src)) < .012:
        return None
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 1.6)
    if h is None or mask.sum() < max(4 if manual else 6, len(src)*.55):
        return None
    inliers = src[mask.ravel() > 0]
    if cv2.contourArea(cv2.convexHull(inliers)) < .012 or abs(np.linalg.det(h)) < .001:
        return None
    if not manual:
        center, right, bottom = project(h, [[.5,.6],[.6,.6],[.5,.7]])
        if not (1 < right[0]-center[0] < 16 and 1 < bottom[1]-center[1] < 24):
            return None
    return h


def landmarks(net, frame):
    x = cv2.resize(frame, (640,640))[:, :, ::-1].astype('f')/255
    predictions = net.run(None, {"images": x.transpose(2,0,1)[None]})[0][0]
    best = predictions[:, predictions[4].argmax()]
    if best[4] < .45:
        return None
    points = best[5:].reshape(-1,3)
    src = points[:, :2]/640
    keep = (points[:,2] > .55) & (src.min(1) >= 0) & (src.max(1) <= 1)
    return fit(src[keep], POINTS[keep])


def motion(prev, curr, players):
    """Fit the previous-to-current image transform using floor texture outside players."""
    if prev is None:
        return None
    height,width = prev.shape
    mask = np.full_like(prev, 255)
    mask[:height//3] = mask[int(height*.93):] = 0
    for p in players:
        a,b,c,d = (np.array(p['box'])*[width,height,width,height]).astype(int)
        mask[b:d,a:c] = 0
    old = cv2.goodFeaturesToTrack(prev, 350, .006, 7, mask=mask)
    if old is None or len(old)<10:
        return None
    new, status, err = cv2.calcOpticalFlowPyrLK(prev,curr,old,None,winSize=(23,23),maxLevel=3)
    keep = (status.ravel()==1) & (err.ravel()<22)
    if keep.sum()<10:
        return None
    a,b = [p[keep,0]/[width,height] for p in (old,new)]
    m, ok = cv2.findHomography(a,b,cv2.RANSAC,.006)
    if m is None or ok.sum()<max(10,len(a)*.4) or abs(np.linalg.det(m)) < .1:
        return None
    corners = np.float32([[.1,.4],[.9,.4],[.9,.9],[.1,.9]])
    if np.max(abs(project(m,corners)-corners)) > .28:
        return None
    return m


def locate(frame, h):
    frame['matrix'] = h.tolist() if h is not None else None
    for p in frame['players']:
        a,b,c,d = p['box']
        p['xy'] = None
        if h is None or d > .995:
            continue
        x,y = project(h,[[(a+c)/2,d]])[0]
        if -3 <= x <= 97 and -3 <= y <= 53:
            p['xy'] = [round(float(x),2),round(float(y),2)]


def reanchor(frames, at, source, target):
    h = fit(source, target, True)
    if h is None:
        raise ValueError("Use four widely spaced, non-collinear matching points.")
    locate(frames[at], h)
    frames[at]['mapping'] = 'manual'
    for step in [-1,1]:
        current = h
        for j in range(at+step,len(frames) if step==1 else -1,step):
            m = frames[max(j,j-step)]['motion']
            if not m or frames[j]['mapping']=='manual':
                break
            current = current @ (np.linalg.inv(m) if step==1 else np.array(m))
            locate(frames[j], current)
            frames[j]['mapping']='adjusted'
