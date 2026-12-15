"""Motion tracking for a small, high-contrast car on a darker track.

Compare against recent frames at two time scales. Dilation of the reference
images suppresses small camera movements along rail edges. When the vehicle
leaves the image, do not extrapolate indefinitely. Require a moving, consistent
pair of detections before joining a new segment to the selected car.
"""
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .hybrid_tracker import HybridTrackSample


@dataclass
class Spot:
    x: float
    y: float
    width: int
    height: int
    contrast: float
    area: int
    floor: float
    chroma: float

    @property
    def point(self):
        return self.x, self.y

    @property
    def size(self):
        return max(self.width, self.height)


class MotionLock:
    """Designed for one light-coloured target. Other selections use CSRT."""
    @classmethod
    def try_create(cls, image, box, background, fps):
        x, y, w, h = box
        height, width = image.shape[:2]
        if max(w, h) > 0.16 * width or min(w, h) < 5:
            return None
        cx, cy = x+w/2, y+h/2
        patch = np.s_[max(0,int(y)):min(height,math.ceil(y+h)),
                      max(0,int(x)):min(width,math.ceil(x+w))]
        region = image[patch]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        reference = cv2.cvtColor(background[patch], cv2.COLOR_BGR2GRAY)
        gy, gx = np.indices(gray.shape)
        inner = ((gx+x-cx)/w)**2 + ((gy+y-cy)/h)**2 < 0.17
        # Estimate the body colour against the local track, not the entire box.
        level = float(np.percentile(reference, 40))
        moving = inner & (gray > max(119, level+32)) & (cv2.subtract(gray,reference) > 23)
        if moving.sum() < max(10, inner.sum()*.018):
            return None
        colors = region[moving].astype(float)
        if np.median(np.ptp(colors,axis=1)) > 42:
            return None
        ix, iy = gx[moving].mean()+x, gy[moving].mean()+y
        if math.hypot((ix-cx)/w, (iy-cy)/h) > .3:
            return None
        return cls(image, box, background, fps, level, float(np.median(gray[moving])))

    def __init__(self, image, box, background, fps, level, light):
        x, y, w, h = box
        self.height, self.width = image.shape[:2]
        self.factor = self.width/1280
        self.stride = self.factor * max(.55, min(2.0, 30/fps))
        self.floor_limit = max(125, min(170, level+38))
        self.brightness = max(90, min(120, light*.61))
        self.anchor = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        self.last = (x+w/2, y+h/2)
        self.last_index = 0
        self.velocity = (0., 0.)
        self.size = max(8, max(w,h)*.6)
        self.initial_sample = HybridTrackSample(0, self.last, tuple(box), 'initialized')
        self.box = tuple(box)
        self.pending = None
        self.confirmed = None
        self.lag = max(2, min(6, round(.10*fps)))
        self.memory = deque([cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)], maxlen=self.lag*3)
        self.close = np.ones((3,3),np.uint8)
        self.near = np.ones((5,5),np.uint8)
        self.far = np.ones((9,9),np.uint8)

    def _spots(self, image, t):
        now = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        short = cv2.dilate(self.memory[-min(self.lag,len(self.memory))], self.near)
        long = cv2.dilate(self.memory[0],self.far)
        bg = cv2.min(short,long)
        # A stationary start can occupy the entire short-term memory.
        if t <= self.lag or (t-self.last_index < 2 and math.hypot(*self.velocity)<1.5):
            x,y = map(round,self.last)
            r = math.ceil(self.size*1.3)
            local = np.s_[max(0,y-r):y+r,max(0,x-r):x+r]
            bg[local] = cv2.min(bg[local],self.anchor[local])
        self.memory.append(now)
        diff = cv2.subtract(now,bg)
        mask = cv2.bitwise_and(cv2.threshold(diff,24,255,cv2.THRESH_BINARY)[1],
                               cv2.threshold(now,self.brightness,255,cv2.THRESH_BINARY)[1])
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,self.close)
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x,y,w,h = cv2.boundingRect(c)
            if w<4 or h<2 or max(w,h) > .09*self.width or w>h*6 or h>w*2:
                continue
            sl = np.s_[y:y+h,x:x+w]
            active = mask[sl] != 0
            area = int(active.sum())
            if area<max(10, 0.14*w*h):
                continue
            contrast = float(diff[sl][active].mean())
            if contrast < 30:
                continue
            floor = float(bg[sl][active].mean())
            if floor > self.floor_limit + 12:
                continue
            chroma = float(np.ptp(image[sl][active].mean(axis=0)))
            if chroma>51:
                continue
            yield Spot(x+w*.5,y+h*.5,w,h,contrast,area,floor,chroma)

    def _measure(self, spot, t, state):
        dt = t-self.last_index
        measured = tuple((x-y)/dt for x,y in zip(spot.point,self.last))
        self.velocity = tuple(.78*a+.22*b for a,b in zip(measured,self.velocity)) if dt<=2 else (0.,0.)
        self.last, self.last_index = spot.point,t
        self.size = .55*spot.size+.45*self.size if dt<=2 else spot.size
        w = min(self.width,max(spot.width+6,1.22*self.size))
        h = min(self.height,max(spot.height+6,.82*self.size))
        self.box = (max(0,min(spot.x-w/2,self.width-w)), max(0,min(spot.y-h/2,self.height-h)),w,h)
        return HybridTrackSample(t,spot.point,self.box,state)

    def _edge(self, point):
        x,y = point
        return min(x,y,self.width-x,self.height-y)

    def update(self, image, t, *, allowed=None):
        self.confirmed = None
        dt = t-self.last_index
        velocity = math.hypot(*self.velocity)
        forecast = tuple(x + v*min(3,dt) for x,v in zip(self.last,self.velocity))
        gate = max(19*self.stride,1.06*self.size,velocity*1.07) * (1+.47*(dt-1))
        spots = [s for s in self._spots(image, t) if allowed is None or allowed(s.point)]
        spot = None
        if dt<=4:
            def cost(s):
                return (math.dist(s.point,forecast) / gate
                        + .12*abs(math.log(s.size/self.size)) + .004*s.chroma
                        - .10*min(s.contrast/90,1.4) - .10*min(s.area/self.size**2,.5))
            nearby = [s for s in spots if math.dist(s.point,forecast)<=gate
                      and math.dist(s.point,self.last)<=max(2.4*self.size,48*self.stride,1.8*velocity)*dt]
            spot = min(nearby,key=cost,default=None)
        if spot is not None:
            self.pending = None
            return self._measure(spot,t,'tracked' if dt==1 else 'reacquired')

        # Global search is deliberately stricter than short-range association.
        # Ignore ambiguous pairs rather than inventing an identity.
        if dt>=3:
            # Re-entry is normally near an image edge. A person moving behind
            # the track should not steal the car's identity during an exit.
            exited = self._edge(self.last) < max(self.size, .035*self.width)
            entry_band = max(.14*self.height, 2.5*self.size)
            strong = [s for s in spots if s.floor<=self.floor_limit and s.chroma<34
                      and (not exited or self._edge(s.point) < entry_band)
                      and s.contrast>=45 and s.area>=max(19,11*self.factor**2)
                      and s.width>=.78*s.height and s.area>.22*s.width*s.height
                      and math.dist(self.last,s.point)<max(65*self.stride,self.size*2.4)*dt]
            pairs = []
            for prev in self.pending or []:
                for s in strong:
                    dist = math.dist(s.point,prev.point)
                    if (max(1.5,2.1*self.stride) <= dist <= max(54*self.stride,1.8*max(s.size,prev.size))
                        and .30 < s.size/prev.size < 3.4
                        and abs(s.floor-prev.floor)<47):
                        pairs.append((prev,s))
            if len(pairs)==1:
                prev,s = pairs[0]
                self.confirmed = self._measure(prev,t-1,'reacquired')
                self.pending = None
                return self._measure(s,t,'tracked')
            self.pending = strong[:24]

        x,y = (max(0,min(limit-1,p)) for p,limit in zip(forecast,(self.width,self.height)))
        w,h = self.box[2:]
        box = (max(0,min(self.width-w,x-w/2)),max(0,min(self.height-h,y-h/2)),w,h)
        return HybridTrackSample(t,(x,y),box,'predicted' if dt<=3 else 'lost')
