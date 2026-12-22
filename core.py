import numpy as np, struct, os

def detect_cuts(path, th=120, minlen=20, merge=3000, step=4, progress=None):
    size=os.path.getsize(path); total=size//2
    CH=16*1024*1024
    gaps=[]; inlow=False; lowstart=0; gs=0; pos=0
    with open(path,'rb') as f:
        while pos<size:
            buf=f.read(CH)
            if not buf: break
            n=len(buf)-(len(buf)%2)
            a=np.frombuffer(buf,dtype=np.int16,count=n//2)
            av=np.abs(a.astype(np.int32))
            # sample every 'step'
            idxs=np.arange(0,len(a),step)
            low=av[idxs]<th
            # walk runs on decimated
            # convert to boundaries
            d=np.diff(low.astype(np.int8))
            starts=np.where(d==1)[0]+1
            ends=np.where(d==-1)[0]+1
            if low[0]: starts=np.concatenate(([0],starts))
            if low[-1]: ends=np.concatenate((ends,[len(low)]))
            for s,e in zip(starts,ends):
                gs_s=gs+idxs[s]; gs_e=gs+idxs[min(e,len(idxs)-1)]
                # handle run crossing chunk end crudely: treat within chunk
                if (gs_e-gs_s)>=minlen:
                    gaps.append([gs_s,gs_e])
            gs+=len(a); pos+=n
            if progress: progress(pos/size)
    # merge
    merged=[]
    for s,e in gaps:
        if merged and s-merged[-1][1]<merge: merged[-1][1]=e
        else: merged.append([s,e])
    cuts=[ (s+e)//2 for s,e in merged if (s+e)//2>1000 and (s+e)//2<total-1000 ]
    return cuts, total

def wav_header(dlen, rate):
    return (b'RIFF'+struct.pack('<I',36+dlen)+b'WAVE'+b'fmt '+
            struct.pack('<IHHIIHH',16,1,1,rate,rate*2,2,16)+b'data'+struct.pack('<I',dlen))

def export_segments(path, cuts, outdir, rate, names=None, prefix="sample", progress=None):
    total=os.path.getsize(path)//2
    pts=[0]+list(cuts)+[total]
    os.makedirs(outdir, exist_ok=True)
    written=0
    with open(path,'rb') as f:
        for i in range(len(pts)-1):
            s,e=pts[i],pts[i+1]
            f.seek(s*2); data=f.read((e-s)*2)
            if names and i<len(names) and names[i].strip():
                nm="".join(c for c in names[i].strip() if c.isalnum() or c in " -_#")
            else:
                nm="%s_%05d"%(prefix,i+1)
            with open(os.path.join(outdir,nm+".wav"),'wb') as o:
                o.write(wav_header(len(data),rate)); o.write(data)
            written+=1
            if progress: progress((i+1)/(len(pts)-1))
    return written
