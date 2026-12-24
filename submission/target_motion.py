"""Short-horizon pointer lead from ordinary public frames and prior input acks."""
import math


def center(box):return [(box[0]+box[2])/2,(box[1]+box[3])/2]


class PublicTargetMotion:
    def __init__(self):
        self.frame=None;self.previous=None;self.boxes=[];self.velocity={}
        self.delay=.15;self.request_frame=None;self.ack_seen=None

    def observe(self,obs,detector,decode):
        if obs.frame==self.frame:return
        fps=obs.info.get('fps',20);ack=obs.last_action
        if self.request_frame is not None and ack.get('ok') and ack.get('tool')=='click':
            run=ack.get('run_frame');key=(run,ack.get('received_frame'))
            if isinstance(run,int) and key!=self.ack_seen:
                delay=(run-self.request_frame)/fps
                if 0<=delay<=.5:self.delay=.4*self.delay+.6*delay
                self.ack_seen=key
        image=decode(obs.image);boxes=detector(image);prior=self.previous
        history=[(t,data) for t,data in [*(getattr(obs,'history',[]) or []),*(getattr(obs,'frames',[]) or [])]
            if .04<=obs.elapsed_s-t<=.25]
        if history:
            t,data=min(history,key=lambda item:abs(obs.elapsed_s-item[0]-.1))
            prior=(t,detector(decode(data)))
        velocities={}
        if prior and .025<=obs.elapsed_s-prior[0]<=.35:
            dt=obs.elapsed_s-prior[0];old=prior[1];candidates=[]
            for i,b in enumerate(boxes):
                size=max(b[2]-b[0],b[3]-b[1])
                for j,a in enumerate(old):
                    previous_size=max(a[2]-a[0],a[3]-a[1])
                    distance=math.dist(center(a),center(b))
                    if .6<=size/max(1,previous_size)<=1.65 and distance<=max(12,500*dt):
                        candidates.append((distance,i,j))
            used=set()
            for distance,i,j in sorted(candidates):
                if i in velocities or j in used:continue
                rivals=[d for d,ii,jj in candidates if (ii==i and jj!=j) or (jj==j and ii!=i)]
                if rivals and min(rivals)-distance<6:continue
                a,b=center(old[j]),center(boxes[i]);velocity=[(b[k]-a[k])/dt for k in (0,1)]
                if math.hypot(*velocity)>500:continue
                velocities[i]=velocity;used.add(j)
        self.frame=obs.frame;self.previous=(obs.elapsed_s,boxes);self.boxes=boxes;self.velocity=velocities

    def aim(self,box,obs):
        point=center(box);i=next((i for i,b in enumerate(self.boxes) if tuple(b)==tuple(box)),None)
        velocity=self.velocity.get(i);delay=min(.3,max(0,self.delay))
        lead=[v*delay for v in velocity] if velocity is not None else [0.,0.]
        point=[round(min(limit-1,max(0,p+d))) for p,d,limit in zip(point,lead,(obs.info['width'],obs.info['height']))]
        self.request_frame=obs.frame
        return point,{'source':'public frame association and prior successful click ack',
            'basis_frame':obs.frame,'velocity_px_s':velocity,'estimated_dispatch_delay_s':delay,
            'lead_px':lead,'associated':velocity is not None}
