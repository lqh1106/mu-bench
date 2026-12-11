"""Portable CLI. Every episode runs in an isolated interpreter/profile."""
from pathlib import Path
import argparse,concurrent.futures,json,os,subprocess,sys,time,fcntl,hashlib,threading
from .config import ROOT,MODELS,ARMS,load,profile,environment
from .provider_errors import attempt_admission_block

def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name('.'+p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def selected(subset,ids):
    cases=sorted((ROOT/'cases'/subset).glob('*.json'))
    if ids:cases=[p for p in cases if p.stem in ids or p.stem.split('__')[0] in ids]
    if not cases:raise ValueError('No matching cases')
    return cases

def start_case_gpu_phase(cfg,subset,case,arm,slot,async_eval=True):
    sut=cfg['sut'];provider=sut['provider'];name=sut['model'];transport=sut.get('transport','audio')
    if provider=='native' and name in ('sage','sage_1b','sage_0','sage_1a_force_listen','cascade_qwen3_8b','qwen3_omni','bayling_duplex','kimi_audio','vita_audio_boost','mimo_audio','ming_lite_omni','step_audio_2_mini','fun_audio_chat','sov_omni','lfm3_omni','f_actor','caramel_1','haru_4b','sophon_realtime') and arm:
        raise ValueError('Sage/Cascade ablation transports are not registered')
    rt=profile(provider,subset,arm,transport);env=environment(rt,subset,arm,provider)
    runroot=Path(cfg.get('output_root','outputs')).expanduser().resolve()/name/subset/(arm or 'baseline')
    lockfile=runroot/'claims'/(case.stem+'.lock');lockfile.parent.mkdir(parents=True,exist_ok=True)
    lock=lockfile.open('a')
    try:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return 'immediate',{'case_id':case.stem,'status':'claimed_elsewhere'}
        published=runroot/'formal'/case.stem
        if (published/'release_receipt.json').is_file() and not (published/'rerun_pending_marker.json').is_file():
            try:
                _rcp=json.loads((published/'release_receipt.json').read_text())
                _pending=((_rcp.get('rerun_marker') or {}).get('pending_rerun') is True)
            except Exception:
                _pending=False
            if not _pending:
                lock.close()
                return 'immediate',{'case_id':case.stem,'status':'already_complete'}
        attempts=runroot/'runs'/case.stem;attempts.mkdir(parents=True,exist_ok=True)
        number=1+max([int(p.name.split('_')[-1]) for p in attempts.glob('attempt_*') if p.name.split('_')[-1].isdigit()]+[0])
        attempt=attempts/f'attempt_{number:03d}';attempt.mkdir()
        text=cfg['text'];speech=cfg.get('speech',{});env['MUBENCH_TEXT_MODEL']=text.get('model','gpt-6-luna')
        env['MUBENCH_TEXT_BASE_URL']=text.get('direct_base_url','')
        values={'GPT_URL':text['base_url'],'GPT_KEY':text['api_key']}
        for p in ('GPT','GROK','GEMINI','SEEDUPLEX','QWEN_AUDIO_LIVE'):
            values['REALTIME_'+p+'_URL']=sut.get('url','')
            values['REALTIME_'+p+'_KEY']=sut.get('api_key','')
        envfile=attempt/'private.env';envfile.write_text('\n'.join(k+'='+str(v) for k,v in values.items())+'\n');envfile.chmod(0o600)
        env['MUBENCH_CONFIG_FILE']=str(attempt/'private_text.json')
        write(env['MUBENCH_CONFIG_FILE'],dict(base_url=text.get('direct_base_url') or text['base_url'],api_key=text['api_key'],sut_model=name,simulator_model=text.get('model','gpt-6-luna'),judge_model=text.get('model','gpt-6-luna'),timeout_seconds=cfg.get('api_timeout_seconds',720),https_proxy=text.get('https_proxy')))
        Path(env['MUBENCH_CONFIG_FILE']).chmod(0o600)
        gpu_sig=attempt/'gpu_released.json'
        env['MUBENCH_GPU_RELEASE_SIGNAL']=str(gpu_sig)
        if transport=='text':
            if subset!='tool_augmented':raise ValueError('Text track is the tool-augmented diagnostic track')
            result=attempt/'evidence'
            cmd_args=[sys.executable,str(rt/'run_text_case.py'),'--case-id',case.stem,'--output',str(result)]
        else:
            result=attempt/'output'/case.stem
            sage_tools=provider=='native' and name in ('sage','sage_1b','sage_0','sage_1a_force_listen') and subset=='tool_augmented'
            sage_toolfree=provider=='native' and name in ('sage','sage_1b','sage_0','sage_1a_force_listen') and subset=='tool_free' and not arm
            cascade_tools=provider=='native' and name=='cascade_qwen3_8b' and subset=='tool_augmented'
            qwen3_omni_tools=provider=='native' and subset=='tool_augmented' and (ROOT/'adapters/native'/name/'run_tool_augmented.py').is_file()
            entry='run_audio_ablation.py' if arm else 'run_mu_logical_voice.py'
            runner_script=str(ROOT/'adapters/native/sage_tools/run_tool_augmented.py') if sage_tools else (str(ROOT/'adapters/native/sage_tools/run_tool_free.py') if sage_toolfree else (str(ROOT/'adapters/native/cascade/run_tool_augmented.py') if cascade_tools else (str(ROOT/'adapters/native'/name/'run_tool_augmented.py') if qwen3_omni_tools else str(rt/entry))))
            # MOSS ablation has its own transport entry, preserving acknowledged source records.
            if arm and provider not in ('moss','native'):raise ValueError('This backend lacks an ablation auxiliary-context transport')
            cmd_args=[sys.executable,runner_script,'--env',str(envfile),'--bridge',str(ROOT/'runtime/core/run_tau_voice_realtime_debug_20260909.py'),'--tau2-src',str(ROOT/'third_party/tau2/src'),'--output-dir',str(attempt/'output'),'--case-id',case.stem,'--realtime-model',name,'--planner-model',text.get('model','gpt-6-luna'),'--tts-backend','cosyvoice_http','--tts-endpoint-file',speech['tts_endpoint'],'--tts-cache-dir',str(attempt/'tts_cache'),'--tts-run-namespace','mu-'+hashlib.sha256(str(attempt).encode()).hexdigest()[:18],'--enrollment-transport','audio_self_identification','--planner-observation','audible_asr','--logical-max-seconds','1800','--bilateral-silence-seconds','600','--final-drain-seconds','30']
            if arm:cmd_args+=['--ablation-arm',arm]
            if sage_tools:
                endpoints=sut.get('endpoints') or [sut['endpoint_file']]
                if sut.get('backend_config'):env['MUBENCH_SAGE_BACKEND_CONFIG']=str(sut['backend_config'])
                default_mode={'sage':'1a','sage_1b':'1b','sage_0':'0','sage_1a_force_listen':'1a-force_listen'}[name]
                env['MUBENCH_SAGE_DELEGATION_MODE']=str(sut.get('delegation_mode',default_mode))
                cmd_args+=['--realtime-provider','moss','--moss-endpoint',endpoints[slot%len(endpoints)],'--logical-tick-ms','1000']
            elif cascade_tools or qwen3_omni_tools:
                endpoints=sut.get('endpoints') or [sut['endpoint_file']]
                cmd_args+=['--realtime-provider','moss','--moss-endpoint',endpoints[slot%len(endpoints)],'--logical-tick-ms','200']
            elif provider=='moss' and subset=='tool_augmented':
                endpoints=sut.get('endpoints') or [sut['endpoint_file']]
                cmd_args+=['--realtime-provider','moss','--moss-endpoint',endpoints[slot%len(endpoints)]]
            elif provider in ('native','moss'):
                endpoints=sut.get('endpoints') or [sut['endpoint_file']]
                cmd_args+=['--openweight-endpoint',endpoints[slot%len(endpoints)]]
            else:cmd_args+=['--realtime-provider',{'openai':'openai','xai':'xai','gemini':'gemini','seeduplex':'seeduplex','qwen_audio_live':'qwen_audio_live'}[provider]]
        if provider=='seeduplex' and transport=='audio' and sut.get('voice'):
            cmd_args+=['--seeduplex-voice',sut['voice']]
        if provider=='qwen_audio_live' and transport=='audio':
            if sut.get('voice'):cmd_args+=['--qwen-voice',sut['voice']]
            if sut.get('frontend_model'):cmd_args+=['--qwen-frontend-model',sut['frontend_model']]
        started=time.time();case_timeout=cfg.get('case_timeout_seconds',6000)
        log=(attempt/'case.log').open('ab')
        try:
            proc=subprocess.Popen(cmd_args,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,close_fds=True)
        except Exception:
            log.close()
            raise
        timed_out_in_gpu=False
        while True:
            if proc.poll() is not None:
                gpu_released_at=time.time()
                break
            if async_eval and gpu_sig.is_file():
                gpu_released_at=time.time()
                break
            if time.time()-started>case_timeout:
                timed_out_in_gpu=True
                proc.kill();proc.wait()
                gpu_released_at=time.time()
                break
            time.sleep(0.2)
        return 'deferred',{
            'proc':proc,'log':log,'lock':lock,'case':case,'subset':subset,'transport':transport,
            'name':name,'rt':rt,'env':env,'envfile':envfile,'attempt':attempt,'result':result,
            'published':published,'cfg':cfg,'started':started,'gpu_released_at':gpu_released_at,
            'case_timeout':case_timeout,'timed_out_in_gpu':timed_out_in_gpu,'cmd_args':cmd_args,
            'async_eval':async_eval,
        }
    except Exception:
        try:lock.close()
        except Exception:pass
        raise

def finish_case_eval_phase(ctx,on_admission_block=None,on_row_ready=None,eval_sem=None):
    proc=ctx['proc'];log=ctx['log'];lock=ctx['lock'];case=ctx['case'];subset=ctx['subset']
    transport=ctx['transport'];name=ctx['name'];rt=ctx['rt'];env=ctx['env'];envfile=ctx['envfile']
    attempt=ctx['attempt'];result=ctx['result'];published=ctx['published'];cfg=ctx['cfg']
    started=ctx['started'];gpu_released_at=ctx['gpu_released_at'];case_timeout=ctx['case_timeout']
    status='technical_error';block_reason=None;row=None
    try:
        try:
            if ctx['timed_out_in_gpu']:
                raise subprocess.TimeoutExpired(ctx['cmd_args'],case_timeout)
            rem=max(60.0,case_timeout-(time.time()-started))
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
                raise
        finally:
            try:log.close()
            except Exception:pass
        if not (result/'score.json').is_file():raise RuntimeError('No score: retained evidence can be inspected or evaluated offline')
        # Shared recognition/floor split and RICE; no synthetic audio or substituted transcript.
        final=[sys.executable,str(ROOT/'mubench/finalize.py'),'--case-dir',str(result),'--runtime',str(rt),'--env',str(envfile),'--model',name,'--formal',str(published),'--transport',transport]
        if cfg.get('auto_cleanup',True):final+=['--cleanup']
        subprocess.run(final,env=env,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        status='complete'
        row={'case_id':case.stem,'status':status,'task_success':json.loads((published/'score.json').read_text())['task_success']}
        return row
    except Exception as exc:
        block_reason=attempt_admission_block(attempt,result,exc)
        write(attempt/'error.json',{'type':type(exc).__name__,'message':str(exc),'model_failure':False,'admission_block_reason':block_reason})
        row={'case_id':case.stem,'status':status,'error_type':type(exc).__name__}
        if block_reason:
            row['admission_block_reason']=block_reason
            if on_admission_block is not None:
                on_admission_block(case.stem,block_reason)
        return row
    finally:
        write(attempt/'run_receipt.json',{'case_id':case.stem,'subset':subset,'transport':transport,'model':name,'profile':rt.relative_to(ROOT).as_posix(),'status':status,'started':started,'gpu_released_at':gpu_released_at,'ended':time.time(),'async_eval':ctx['async_eval'],'evidence_dir':str(result),'config_secrets_removed':True,'admission_block_reason':block_reason})
        envfile.unlink(missing_ok=True);Path(env['MUBENCH_CONFIG_FILE']).unlink(missing_ok=True)
        if row is not None and on_row_ready is not None:
            on_row_ready(row)
        try:lock.close()
        except Exception:pass
        if eval_sem is not None:
            eval_sem.release()

def run_one(cfg,subset,case,arm,slot):
    kind,payload=start_case_gpu_phase(cfg,subset,case,arm,slot,async_eval=False)
    if kind=='immediate':return payload
    return finish_case_eval_phase(payload)
_DEFAULT_RUN_ONE=run_one

def run(args):
    cfg=load(args.config);cases=selected(args.subset,args.case);sut=cfg['sut']
    if args.workers<1:raise ValueError('workers must be positive')
    if sut['provider']=='moss' and args.workers>len(sut.get('endpoints') or [sut['endpoint_file']]):raise ValueError('MOSS requires one independent key endpoint per lane')
    # Each lane holds its own endpoint/key; it never changes credentials inside a case.
    buckets=[cases[i::args.workers] for i in range(args.workers)]
    stop_new=threading.Event();pause_lock=threading.Lock();print_lock=threading.Lock();blocked={}
    runroot=Path(cfg.get('output_root','outputs')).expanduser().resolve()/sut['model']/args.subset/(args.ablation or 'baseline')
    async_eval=os.environ.get('MUBENCH_SYNC_EVAL','0').strip().lower() not in ('1','true','yes')
    max_eval_workers=max(1,int(os.environ.get('MUBENCH_EVAL_WORKERS',str(max(args.workers*3,8)))))
    eval_sem=threading.Semaphore(max_eval_workers)
    def emit_row(row):
        with print_lock:
            print(json.dumps(row),flush=True)
    def handle_admission_block(case_id,reason):
        with pause_lock:
            if not stop_new.is_set():
                blocked.update(reason=reason,trigger_case_id=case_id,at=time.time())
                stop_new.set()
                write(runroot/'admission_status.json',dict(blocked,state='paused',active_cases_finish_naturally=True))
    def lane(index):
        items=[]
        for case in buckets[index]:
            if stop_new.is_set():
                row={'case_id':case.stem,'status':'not_started','reason':'provider_admission_blocked'}
                emit_row(row);items.append(row)
                continue
            if run_one is not _DEFAULT_RUN_ONE:
                row=run_one(cfg,args.subset,case,args.ablation,index)
                emit_row(row);items.append(row)
                if row.get('admission_block_reason'):handle_admission_block(case.stem,row['admission_block_reason'])
                continue
            kind,payload=start_case_gpu_phase(cfg,args.subset,case,args.ablation,index,async_eval=async_eval)
            if kind=='immediate':
                emit_row(payload);items.append(payload)
                if payload.get('admission_block_reason'):handle_admission_block(case.stem,payload['admission_block_reason'])
                continue
            if not async_eval:
                row=finish_case_eval_phase(payload,on_admission_block=handle_admission_block,on_row_ready=emit_row)
                items.append(row)
                continue
            eval_sem.acquire()
            try:
                fut=eval_pool.submit(finish_case_eval_phase,payload,handle_admission_block,emit_row,eval_sem)
            except Exception:
                finish_case_eval_phase(payload,handle_admission_block,emit_row,eval_sem)
                raise
            items.append(fut)
        return items
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_eval_workers) as eval_pool:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as gpu_pool:
            lane_chunks=list(gpu_pool.map(lane,range(args.workers)))
        rows=[item.result() if isinstance(item,concurrent.futures.Future) else item for chunk in lane_chunks for item in chunk]
    if stop_new.is_set():
        write(runroot/'admission_status.json',dict(blocked,state='paused',active_cases_finish_naturally=True,
              pending_case_ids=[r['case_id'] for r in rows if r['status']=='not_started'],model_failure=False))
    write(Path(cfg.get('output_root','outputs'))/'latest_run_summary.json',rows)
    return int(any(r['status']=='technical_error' for r in rows))

def main():
    p=argparse.ArgumentParser(prog='mubench');sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run');q.add_argument('--config',required=True);q.add_argument('--subset',choices=('tool_free','tool_augmented'),required=True);q.add_argument('--case',action='append');q.add_argument('--workers',type=int,default=1);q.add_argument('--ablation',choices=ARMS)
    q=sub.add_parser('validate');q.add_argument('--assets',action='store_true')
    q=sub.add_parser('model-config');q.add_argument('--model',choices=list(MODELS)+['sage_tools'],required=True);q.add_argument('--paths',required=True);q.add_argument('--output',required=True)
    q=sub.add_parser('evaluate');q.add_argument('--config',required=True);q.add_argument('--case-dir',required=True);q.add_argument('--subset',choices=('tool_free','tool_augmented'),required=True);q.add_argument('--provider',default='native');q.add_argument('--transport',choices=('audio','text'),default='audio');q.add_argument('--ablation',choices=ARMS)
    a=p.parse_args()
    if a.command=='run':return run(a)
    if a.command=='validate':
        subprocess.run([sys.executable,str(ROOT/'scripts/validate_release.py')]+(['--assets'] if a.assets else []),check=True);return 0
    if a.command=='model-config':
        from .model_config import generate
        generate(a.model,load(a.paths),Path(a.output));return 0
    if a.command=='evaluate':
        rt=profile(a.provider,a.subset,a.ablation,a.transport);env=environment(rt,a.subset,a.ablation,a.provider)
        subprocess.run([sys.executable,str(ROOT/'mubench/evaluate.py'),'--config',a.config,'--case-dir',a.case_dir,'--runtime',str(rt),'--transport',a.transport],env=env,cwd=ROOT,check=True);return 0
if __name__=='__main__':raise SystemExit(main())
