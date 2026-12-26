"""Check the original inference package with real Qwen through local official RPC.

Fixtures are recorded public training screenshots. Returned inputs are validated,
not executed in a game, and no diagnostic result is an official score.
"""
def run_diagnostic(server,agent,probes,out):
    import base64,dataclasses,json,time,traceback
    from pathlib import Path
    from gga.protocol import Observation,tools,validate
    from kaggle_evaluation.core import base_gateway,relay
    assert not base_gateway.IS_RERUN,'diagnostic is not a competition submission'
    out=Path(out)
    report={'kind':'actual Qwen1110, official local RPC, recorded public fixtures',
        'official_score':False,'game_inputs_executed':False,'policy':1110,'cases':[],'ready':False}
    def save():out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    client=None;save()
    try:
        server.serve()
        # Shorten only the local probe client's startup allowance: the model is
        # already loaded here. The official server source stays unmodified.
        relay.STARTUP_LIMIT_SECONDS=15;relay.FIRST_CALL_LIMIT_SECONDS=15
        client=relay.Client('localhost',port=server.port);client.endpoint_deadline_seconds=90
        tick=time.monotonic();ready=client.send('predict',{'ping':True})
        report.update(ready=ready=={'ready':True},ping_s=time.monotonic()-tick);save()
        if not report['ready']:raise ValueError('unexpected readiness response')
        for index,probe in enumerate([probes[0],probes[1],probes[0]]):
            parts=[part for message in probe['messages'] if message['role']=='user' for part in message['content']]
            state=json.loads(next(part['text'] for part in parts if part['type']=='text' and part['text'].startswith('{"game":')))
            data=next(part['image_url']['url'] for part in reversed(parts) if part['type']=='image_url')
            obs=Observation(image=base64.b64decode(data.split(',',1)[1]),elapsed_s=state['elapsed_s'],
                frame=state['frame'],info=state['game'],held=state.get('held',{}),
                program=state.get('program',[]),program_left_s=state.get('program_left_s',0))
            width,height=obs.info['width'],obs.info['height']
            request={'observation':dataclasses.asdict(obs),'tools':[dataclasses.asdict(t) for t in tools(width,height)]}
            case={'index':index,'fixture':'recorded public screenshot; no game execution'}
            report['cases'].append(case);save();tick=time.monotonic()
            try:
                reply=client.send('predict',request)
                validate(reply['tool'],reply['params'],width,height)
                json.dumps(reply,allow_nan=False)
                trace=getattr(agent.agent,'last_trace',{})
                case.update(rpc_s=time.monotonic()-tick,tool=reply['tool'],params=reply['params'],
                    source=reply.get('meta',{}).get('source'),server_error=reply.get('meta',{}).get('error'),
                    trace_status=trace.get('status'),trace_error=trace.get('error'),
                    events=[{k:e[k] for k in ['agent','operation'] if k in e} for e in trace.get('events',[])],
                    allocated_bytes=agent.policy.torch.cuda.memory_allocated(0),
                    reserved_bytes=agent.policy.torch.cuda.memory_reserved(0))
            except Exception as error:
                case.update(rpc_s=time.monotonic()-tick,error_type=type(error).__name__,
                    error=str(error),traceback=traceback.format_exc())
                save();raise
            save();print('OFFICIAL_RELAY_CASE',json.dumps(case),flush=True)
        report.update(completed=True,ping_after_actions=client.send('predict',{'ping':True})=={'ready':True})
    except Exception as error:
        report.update(completed=False,error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        save()
        if client and client.channel:client.channel.close()
        server.server.stop(0).wait(3)
        print('OFFICIAL_RELAY_DIAGNOSTIC',json.dumps(report),flush=True)
