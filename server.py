from pathlib import Path
import base64, csv, io, tempfile
import cv2, numpy as np, torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms

ROOT=Path(__file__).parent; app=FastAPI(title='ObjectTrace AI'); app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
@app.get('/')
def home(): return FileResponse(ROOT/'index.html')
MODEL=None; PREP=None; DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def embedding(image):
 global MODEL,PREP
 if MODEL is None:
  MODEL=torch.hub.load('facebookresearch/dinov2','dinov2_vits14',source='github',trust_repo=True,skip_validation=True).to(DEVICE).eval()
  PREP=transforms.Compose([transforms.Resize(256,antialias=True),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
 with torch.inference_mode(): return torch.nn.functional.normalize(MODEL(PREP(image).unsqueeze(0).to(DEVICE)),dim=1).cpu().numpy()[0]
def tc(s): s=int(s); return f'{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}'
@app.post('/api/search')
async def search(reference:UploadFile=File(...),videos:list[UploadFile]=File(...),threshold:float=Form(.8),interval:int=Form(2),permission:bool=Form(False)):
 if not permission: raise HTTPException(400,'Please confirm you have permission to use these files.')
 if not videos or len(videos)>10: raise HTTPException(400,'Choose 1 to 10 videos.')
 data=await reference.read(100*1024*1024+1)
 if len(data)>100*1024*1024: raise HTTPException(413,'Reference photo exceeds 100 MB.')
 try: target=embedding(Image.open(io.BytesIO(data)).convert('RGB'))
 except Exception as e: raise HTTPException(400,'Could not read reference photo.')
 matches=[]
 with tempfile.TemporaryDirectory() as folder:
  for i,v in enumerate(videos):
   ext=Path(v.filename or 'clip.mp4').suffix.lower()
   if ext not in {'.mp4','.mov','.avi','.mkv'}: continue
   raw=await v.read(100*1024*1024+1)
   if len(raw)>100*1024*1024: raise HTTPException(413,f'{v.filename} exceeds 100 MB.')
   p=Path(folder)/f'{i}{ext}'; p.write_bytes(raw); cap=cv2.VideoCapture(str(p))
   try:
    fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not np.isfinite(fps) or fps<=0 or count<=0 or count/fps>300: continue
    for n in range(0,count,max(1,int(fps*interval))):
     cap.set(cv2.CAP_PROP_POS_FRAMES,n); ok,frame=cap.read()
     if not ok: break
     rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); score=float(np.dot(target,embedding(Image.fromarray(rgb))))
     if score>=threshold:
      im=Image.fromarray(rgb); im.thumbnail((720,480)); buf=io.BytesIO(); im.save(buf,format='JPEG',quality=78)
      matches.append({'video':v.filename,'time':tc(n/fps),'seconds':round(n/fps,2),'similarity':round(score*100,1),'image':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()})
   finally: cap.release()
 matches.sort(key=lambda x:x['similarity'],reverse=True)
 return {'matches':matches[:50]}
