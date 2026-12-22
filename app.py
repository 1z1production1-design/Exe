import os, sys, threading, tempfile, struct
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from core import detect_cuts, export_segments, wav_header

NOTES=["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
def note_name(m): return NOTES[m%12]+str(m//12-1)
def parse_note(s):
    s=s.strip().upper()
    import re
    m=re.match(r'^([A-G]#?)(-?\d+)$',s)
    if not m: return None
    return (int(m.group(2))+1)*12+NOTES.index(m.group(1))

class App:
    def __init__(self,root):
        self.root=root; root.title("Juzisound - Ndaj Samplet (1z1)")
        self.path=None; self.total=0; self.cuts=[]; self.names={}
        self.peaks=None; self.PK=0
        self.viewS=0; self.viewE=0
        top=tk.Frame(root); top.pack(fill="x",padx=8,pady=6)
        tk.Button(top,text="📁 Hap file",command=self.open_file).pack(side="left")
        tk.Label(top,text="Hz").pack(side="left",padx=(10,2)); self.rate=tk.Entry(top,width=7); self.rate.insert(0,"59968"); self.rate.pack(side="left")
        tk.Label(top,text="Prag").pack(side="left",padx=(10,2)); self.th=tk.Entry(top,width=5); self.th.insert(0,"100"); self.th.pack(side="left")
        tk.Label(top,text="Min").pack(side="left",padx=(6,2)); self.minlen=tk.Entry(top,width=5); self.minlen.insert(0,"150"); self.minlen.pack(side="left")
        tk.Label(top,text="Bashko").pack(side="left",padx=(6,2)); self.merge=tk.Entry(top,width=6); self.merge.insert(0,"3000"); self.merge.pack(side="left")
        tk.Button(top,text="Gjej prerjet",command=self.run_detect).pack(side="left",padx=8)
        tk.Button(top,text="+",command=lambda:self.zoom(0.6)).pack(side="left")
        tk.Button(top,text="−",command=lambda:self.zoom(1.6)).pack(side="left")
        tk.Button(top,text="Gjithë",command=self.zoom_all).pack(side="left")

        self.canvas=tk.Canvas(root,height=240,bg="#0c0e13",highlightthickness=1,highlightbackground="#2a2f3a")
        self.canvas.pack(fill="x",padx=8)
        self.canvas.bind("<Button-1>",self.on_click)
        self.canvas.bind("<MouseWheel>",self.on_wheel)
        self.canvas.bind("<Configure>",lambda e:self.draw())

        mid=tk.Frame(root); mid.pack(fill="x",padx=8,pady=4)
        tk.Label(mid,text="Emri bazë").pack(side="left"); self.prefix=tk.Entry(mid,width=12); self.prefix.insert(0,"sample"); self.prefix.pack(side="left",padx=4)
        tk.Label(mid,text="Nota e parë").pack(side="left"); self.startnote=tk.Entry(mid,width=6); self.startnote.insert(0,"C3"); self.startnote.pack(side="left",padx=4)
        tk.Button(mid,text="Vendos emra notash",command=self.apply_notes).pack(side="left",padx=4)
        tk.Button(mid,text="▶ Dëgjo të zgjedhurën",command=self.play_sel).pack(side="left",padx=4)
        tk.Button(mid,text="⬇ Nxirr WAV në dosje",command=self.run_export,bg="#2bb673",fg="white").pack(side="left",padx=10)

        self.tree=ttk.Treeview(root,columns=("s","d","name"),show="headings",height=10)
        for c,t,w in [("s","Fillimi (s)",90),("d","Gjatësia (s)",90),("name","Emri",200)]:
            self.tree.heading(c,text=t); self.tree.column(c,width=w)
        self.tree.pack(fill="both",expand=True,padx=8,pady=4)
        self.tree.bind("<Double-1>",self.edit_name)

        self.status=tk.Label(root,text="Hap një file .J01…",anchor="w"); self.status.pack(fill="x",padx=8)
        self.prog=ttk.Progressbar(root,maximum=1.0); self.prog.pack(fill="x",padx=8,pady=(0,6))

    def set_status(self,t): self.status.config(text=t); self.root.update_idletasks()

    def open_file(self):
        p=filedialog.askopenfilename(title="Zgjidh pjesën (.J01…)")
        if not p: return
        self.path=p; self.total=os.path.getsize(p)//2; self.cuts=[]; self.names={}
        threading.Thread(target=self._load_peaks,daemon=True).start()

    def _load_peaks(self):
        self.set_status("Po lexoj valën…")
        PK=min(200000,self.total); 
        mn=np.full(PK,32767,dtype=np.int16); mx=np.full(PK,-32768,dtype=np.int16)
        spb=self.total/PK; CH=16*1024*1024; gs=0
        with open(self.path,'rb') as f:
            while True:
                buf=f.read(CH)
                if not buf: break
                n=len(buf)-(len(buf)%2); a=np.frombuffer(buf,dtype=np.int16,count=n//2)
                b=((np.arange(len(a))+gs)/spb).astype(np.int64); b=np.clip(b,0,PK-1)
                np.minimum.at(mn,b,a); np.maximum.at(mx,b,a)
                gs+=len(a); self.prog['value']=gs*2/os.path.getsize(self.path)
                self.root.update_idletasks()
        self.peaks=(mn,mx,spb); self.PK=PK; self.viewS=0; self.viewE=self.total
        self.prog['value']=1.0; self.set_status("Gati: %d sample. Shtyp 'Gjej prerjet'."%self.total)
        self.draw()

    def run_detect(self):
        if not self.path: return
        threading.Thread(target=self._detect,daemon=True).start()
    def _detect(self):
        self.set_status("Po gjej prerjet…")
        cuts,total=detect_cuts(self.path,int(self.th.get()),int(self.minlen.get()),int(self.merge.get()),
                               progress=lambda p:(self.prog.__setitem__('value',p),self.root.update_idletasks()))
        self.cuts=[int(c) for c in cuts]; self.set_status("U gjetën %d copa."%(len(self.cuts)+1)); self.draw(); self.fill_tree()

    # ---- waveform ----
    def x2s(self,x): W=self.canvas.winfo_width() or 1; return self.viewS+(x/W)*(self.viewE-self.viewS)
    def s2x(self,s): W=self.canvas.winfo_width() or 1; return (s-self.viewS)/((self.viewE-self.viewS) or 1)*W
    def draw(self):
        c=self.canvas; c.delete("all")
        if self.peaks is None: return
        W=c.winfo_width() or 800; H=c.winfo_height() or 240; mid=H/2; amp=(H/2-14)/32768
        mn,mx,spb=self.peaks
        try: rate=int(self.rate.get())
        except: rate=59968
        # time ticks
        dur=(self.viewE-self.viewS)/rate; step=dur/10
        for ns in [0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10,20,30,60,120,300]:
            if ns>=step: step=ns; break
        t=((self.viewS/rate)//step+1)*step
        while t*rate<self.viewE:
            x=self.s2x(t*rate); c.create_line(x,0,x,H,fill="#1c2230")
            c.create_text(x+2,8,text=("%.2f"%t if step<1 else "%d"%t)+"s",fill="#6b7686",anchor="w",font=("Arial",7))
            t+=step
        # waveform from peaks
        pts=[]
        for x in range(0,W,1):
            s=self.x2s(x); b=int(min(self.PK-1,max(0,s/spb)))
            c.create_line(x,mid-mx[b]*amp,x,mid-mn[b]*amp,fill="#4f8cff")
        # cuts
        for cut in self.cuts:
            if cut<self.viewS or cut>self.viewE: continue
            x=self.s2x(cut); c.create_line(x,0,x,H,fill="#e0a23f",width=2)
    def zoom(self,f):
        ctr=(self.viewS+self.viewE)/2; ns=max(2000,min(self.total,(self.viewE-self.viewS)*f))
        self.viewS=max(0,ctr-ns/2); self.viewE=min(self.total,self.viewS+ns)
        if self.viewE-self.viewS<ns: self.viewS=self.viewE-ns
        self.draw()
    def zoom_all(self): self.viewS=0; self.viewE=self.total; self.draw()
    def on_wheel(self,e): self.zoom(0.8 if e.delta>0 else 1.25)
    def on_click(self,e):
        if self.peaks is None: return
        x=e.x; s=int(self.x2s(x))
        near=-1; nd=1e18
        for i,cu in enumerate(self.cuts):
            d=abs(self.s2x(cu)-x)
            if d<nd: nd=d; near=i
        if near>=0 and nd<6: self.cuts.pop(near)
        else: self.cuts.append(s); self.cuts.sort()
        self.draw(); self.fill_tree()

    # ---- segments ----
    def segments(self):
        pts=[0]+list(self.cuts)+[self.total]; return [(pts[i],pts[i+1]) for i in range(len(pts)-1)]
    def fill_tree(self):
        for it in self.tree.get_children(): self.tree.delete(it)
        try: rate=int(self.rate.get())
        except: rate=59968
        for i,(s,e) in enumerate(self.segments()):
            if i>5000: break
            self.tree.insert("","end",iid=str(i),values=("%.2f"%(s/rate),"%.2f"%((e-s)/rate),self.names.get(i,"")))
    def apply_notes(self):
        st=parse_note(self.startnote.get())
        self.names={}
        if st is not None:
            for i in range(len(self.segments())): self.names[i]=note_name(st+i)
        self.fill_tree()
    def edit_name(self,e):
        it=self.tree.focus()
        if not it: return
        i=int(it); cur=self.names.get(i,"")
        w=tk.Toplevel(self.root); w.title("Emri"); tk.Label(w,text="Emri i sample-it:").pack(padx=10,pady=4)
        ent=tk.Entry(w,width=30); ent.insert(0,cur); ent.pack(padx=10,pady=4); ent.focus()
        def ok(): self.names[i]=ent.get(); self.fill_tree(); w.destroy()
        tk.Button(w,text="OK",command=ok).pack(pady=6)
    def play_sel(self):
        it=self.tree.focus()
        if not it or not self.path: return
        i=int(it); s,e=self.segments()[i]
        try: rate=int(self.rate.get())
        except: rate=59968
        with open(self.path,'rb') as f:
            f.seek(s*2); data=f.read((e-s)*2)
        tmp=os.path.join(tempfile.gettempdir(),"juzi_preview.wav")
        with open(tmp,'wb') as o: o.write(wav_header(len(data),rate)); o.write(data)
        try:
            import winsound; winsound.PlaySound(tmp,winsound.SND_FILENAME|winsound.SND_ASYNC)
        except Exception as ex:
            messagebox.showinfo("Dëgjim","Nuk u luajt dot: %s"%ex)

    def run_export(self):
        if not self.path: return
        out=filedialog.askdirectory(title="Zgjidh dosjen ku të ruhen WAV-et")
        if not out: return
        threading.Thread(target=self._export,args=(out,),daemon=True).start()
    def _export(self,out):
        try: rate=int(self.rate.get())
        except: rate=59968
        segs=self.segments(); names=[self.names.get(i,"") for i in range(len(segs))]
        self.set_status("Po nxjerr %d copa…"%len(segs))
        w=export_segments(self.path,self.cuts,out,rate,names,self.prefix.get(),
                          progress=lambda p:(self.prog.__setitem__('value',p),self.root.update_idletasks()))
        self.set_status("Përfundoi: %d WAV në %s"%(w,out))
        messagebox.showinfo("Gati","U nxorën %d sample në:\n%s"%(w,out))

if __name__=="__main__":
    root=tk.Tk(); root.geometry("980x640"); App(root); root.mainloop()
