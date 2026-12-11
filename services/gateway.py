"""Bounded ASR/text router for the benchmark's OpenAI-compatible bridge."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os,json,hmac,urllib.request,urllib.error,threading,time,argparse,uuid
STATE={k:dict(active=0,queued=0,completed=0,errors=0) for k in ('asr','text')};LOCK=threading.Lock()
SEMS={k:threading.BoundedSemaphore(int(os.environ.get(k.upper()+'_CONCURRENCY',str(v)))) for k,v in [('asr',2),('text',24)]}
KEY=os.environ['MUBENCH_GATEWAY_KEY'];TEXT_KEY=os.environ['TEXT_API_KEY'];TEXT_URL=os.environ['TEXT_BASE_URL'].rstrip('/');ASR_URL=os.environ.get('ASR_BASE_URL','http://127.0.0.1:18991').rstrip('/')
# ASR is a private speech-service endpoint. urllib's NO_PROXY does not handle
# CIDR entries consistently; it must never take the text provider's proxy path.
ASR_OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
TEXT_REASONING_EFFORTS=json.loads(os.environ.get('TEXT_REASONING_EFFORTS','{}'))
TEXT_MODEL_MAP=json.loads(os.environ.get('TEXT_MODEL_MAP','{}'))
TEXT_NORMALIZE_MAX_TOKENS=os.environ.get('TEXT_NORMALIZE_MAX_TOKENS','0').strip().lower() in ('1','true','yes')
def url(base,path):return base+path[3:] if base.endswith('/v1') and path.startswith('/v1/') else base+path
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def reply(self,status,body):
  self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
  if getattr(self,'gateway_request_id',None):self.send_header('X-MuBench-Request-ID',self.gateway_request_id)
  for name,value in getattr(self,'upstream_request_ids',{}).items():self.send_header(name,value)
  self.end_headers();self.wfile.write(body)
 def auth(self):return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+KEY)
 def do_GET(self):
  if not self.auth():self.reply(401,b'{}');return
  with LOCK:body=json.dumps(STATE if self.path=='/metrics' else {'ok':True}).encode()
  self.reply(200,body)
 def do_POST(self):
  if not self.auth():self.reply(401,b'{}');return
  self.gateway_request_id=uuid.uuid4().hex
  self.upstream_request_ids={}
  raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
  try:
   data=json.loads(raw);audio=any(isinstance(m.get('content'),list) and any(isinstance(p,dict) and ('input_audio' in p or p.get('type')=='input_audio') for p in m['content']) for m in data.get('messages',[]))
   kind='asr' if audio or str(data.get('model','')).startswith('gpt-audio') else 'text';sem=SEMS[kind];status=503;acquired=False
   if kind=='text':
    _changed=False
    if data.get('model') in TEXT_MODEL_MAP:
     data['model']=TEXT_MODEL_MAP[data['model']];_changed=True
    if data.get('model') in TEXT_REASONING_EFFORTS and 'reasoning_effort' not in data:
     data['reasoning_effort']=TEXT_REASONING_EFFORTS[data['model']];_changed=True
    if TEXT_NORMALIZE_MAX_TOKENS and 'max_tokens' in data:
     _mt=data.pop('max_tokens');data.setdefault('max_completion_tokens',_mt);_changed=True
    if _changed:raw=json.dumps(data).encode()
   with LOCK:STATE[kind]['queued']+=1
   try:
    acquired=sem.acquire(timeout=90)
    with LOCK:
     STATE[kind]['queued']-=1
     if acquired:STATE[kind]['active']+=1
    if not acquired:self.reply(503,b'{"error":"queue_timeout"}');return
    upstream=url(ASR_URL if kind=='asr' else TEXT_URL,self.path)
    headers={'Content-Type':'application/json','Authorization':'Bearer '+(KEY if kind=='asr' else TEXT_KEY)}
    req=urllib.request.Request(upstream,data=raw,headers=headers,method='POST')
    # Standard proxy variables are respected for text; loopback should be in NO_PROXY.
    started=time.monotonic();transport_error=None
    try:
     try:
      open_request=ASR_OPENER.open if kind=='asr' else urllib.request.urlopen
      with open_request(req,timeout=720) as r:
       status=r.status;body=r.read();response_headers=r.headers
     except urllib.error.HTTPError as e:status=e.code;body=e.read();response_headers=e.headers
    except Exception as e:
     # An upstream reset is not a disconnected benchmark client. Return a
     # bounded HTTP error so callers retain a useful failure and request ID.
     reason=getattr(e,'reason',None)
     status=504 if isinstance(e,TimeoutError) or isinstance(reason,TimeoutError) else 502
     transport_error={'exception_type':type(e).__name__,'reason_type':type(reason).__name__}
     body=json.dumps({'error':'upstream_transport_error','request_id':self.gateway_request_id,**transport_error}).encode();response_headers={}
    self.upstream_request_ids={name:str(value) for name,value in response_headers.items() if name.lower() in {'x-request-id','request-id','x-ms-request-id','apim-request-id'}}
    print(json.dumps({'component':'mu-gateway','request_id':self.gateway_request_id,'route':kind,'model':data.get('model'),'temperature':data.get('temperature'),'reasoning_effort':data.get('reasoning_effort'),'http_status':status,'elapsed_seconds':round(time.monotonic()-started,3),'request_bytes':len(raw),'upstream_request_ids':self.upstream_request_ids,'transport_error':transport_error}),flush=True)
    body=body.replace(TEXT_KEY.encode(),b'[redacted]');self.reply(status,body)
   finally:
    with LOCK:
     if acquired:STATE[kind]['active']-=1
     STATE[kind]['completed']+=1;STATE[kind]['errors']+=int(status!=200)
    if acquired:sem.release()
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as e:self.reply(502,json.dumps({'error':type(e).__name__}).encode())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=18992);a=p.parse_args();ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
