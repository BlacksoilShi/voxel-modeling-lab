"""Run with Python 3.10+, then open the printed loopback URL."""
from collections import defaultdict
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse,json,math,struct,urllib.parse,zlib
ROOT=Path(__file__).resolve().parent
parts=json.loads((ROOT/'data/anatomy.json').read_text())['parts']
slabs=[{s:(a,b) for s,a,b in p['slabs']} for p in parts]
@lru_cache(maxsize=128)
def slab(i,k):
    p=parts[i];offset,n=slabs[i][k];shard,base=p['volume']
    with (ROOT/'data'/f"volume-{p['group']}-{shard}.bin").open('rb') as f:
        f.seek(base+offset);return zlib.decompress(f.read(n))
@lru_cache(maxsize=1)
def pose_index():
    return json.loads((ROOT/'data/poses.json').read_text())['poses']
@lru_cache(maxsize=100)
def posed_slab(posekey,i,k):
    record=pose_index()[posekey]['parts'].get(parts[i]['id'])
    if not record:return b''
    fragment=next((s for s in record['slabs'] if s[0]==k),None)
    if not fragment:return b''
    with (ROOT/'data'/f'pose-{posekey}.bin').open('rb') as f:
        f.seek(record['offset']+fragment[1]);return zlib.decompress(f.read(fragment[2]))
def plane(i,height,posekey='rest'):
    p=parts[i];z=math.floor(height*p['scale']);k=z//(8*p['scale'])
    if posekey!='rest':r=posed_slab(posekey,i,k)
    elif k in slabs[i]:r=slab(i,k)
    else:return b''
    n=len(r)//8
    def first(v):
        a,b=0,n
        while a<b:
            mid=(a+b)//2
            if struct.unpack_from('<h',r,mid*8+6)[0]<v:a=mid+1
            else:b=mid
        return a*8
    return r[first(z):first(z+1)]
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT),**kwargs)
    def log_message(self,*args):pass
    def send_data(self,data,typ='application/octet-stream'):
        self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        url=urllib.parse.urlparse(self.path);q=urllib.parse.parse_qs(url.query)
        try:
            if url.path=='/slice':
                z=float(q['z'][0]);groups=set(q['groups'][0].split(','));out=bytearray()
                for i,p in enumerate(parts):
                    if p['group'] in groups:
                        rows=plane(i,z,q.get('pose',['rest'])[0])
                        if rows:out.extend(struct.pack('<II',i,len(rows)//8));out.extend(rows)
                return self.send_data(out)
            if url.path=='/patch':
                i=int(q['i'][0]);assert 0<=i<len(parts);p=parts[i];s=p['scale'];side=48
                x,y,z=(math.floor(float(q[n][0])*s)-side//2 for n in 'xyz');mask=bytearray(side**3)
                for dz in range(side):
                    for xx,n,yy,zz in struct.iter_unpack('<hhhh',plane(i,(z+dz+.5)/s)):
                        if y<=yy<y+side:
                            a=max(x,xx);b=min(x+side,xx+n)
                            if a<b:
                                start=(dz*side+yy-y)*side+(a-x);mask[start:start+b-a]=bytes([1])*(b-a)
                return self.send_data(struct.pack('<iiiii',x,y,z,side,s)+mask)
        except (ValueError,KeyError,IndexError,AssertionError):return self.send_error(400)
        if url.path=='/':self.path='/viewer/index.html'
        return super().do_GET()
class AtlasServer(ThreadingHTTPServer):
    # A full portrait view opens several asset and texture requests together.
    request_queue_size=128


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8769);a=ap.parse_args()
    server=AtlasServer(('127.0.0.1',a.port),Handler);print(f'http://127.0.0.1:{server.server_port}',flush=True);server.serve_forever()
