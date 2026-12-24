"""Keep recorded tool continuations exact; upgrade retention labels consistently."""
import copy
from agent_runtime import payloads,supervised_rows
from skill_runtime import VERSION,tool_cards,extend_request
from context_feedback import adapt
from structured_actions import validate_target,order_required


def prepare_rows(rows,*,root=None,rejected=None):
    rejected=[] if rejected is None else rejected
    result=[]
    for row in rows:
        try:
            if row.get('interaction_harness') not in (None,VERSION):
                raise ValueError('teacher harness version differs')
            if row.get('interaction_harness')==VERSION:
                value=copy.deepcopy(row)
                if value.get('request_metadata',{}).get('autonomous_game_controllers') is not True:
                    raise ValueError('teacher did not preserve the automatic controllers')
                value['target']=order_required(value['target'],value['response_schema'])
                validate_target(value['target'],value['response_schema'])
                state,_,_=payloads(value['messages'])
                if state['response_contract']['version']!=VERSION:
                    raise ValueError('teacher contract version differs')
            else:
                converted=supervised_rows([row],root=root,structured=True)
                if len(converted)!=1:raise ValueError('retention label unavailable')
                value=converted[0]
                request={'messages':value['messages'],'response_schema':value['response_schema'],
                    'metadata':{'agent_role':value['role']}}
                state,_,_=payloads(request['messages'])
                cards=tool_cards(state['game'],ocr=True,options=[],snapshots=[],experiments=[],tracks=[])
                request=adapt(extend_request(request,cards,public_state={'option_count':0,'recent_experiments':[],
                    'offline_ocr_available':True,'autonomous_game_controllers':True},preserve_controllers=True),'compact')
                value['messages']=request['messages'];value['response_schema']=request['response_schema']
                value['target']=order_required(value['target'],value['response_schema'])
                validate_target(value['target'],value['response_schema'])
                value['interaction_harness']=VERSION;value['request_metadata']=request['metadata']
            result.append(value)
        except (ValueError,KeyError,TypeError) as error:
            rejected.append({'id':row.get('id'),'game':row.get('game'),'reason':str(error)})
    return result
