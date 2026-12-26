"""Desktop game picker, native play recording, and conversion. No web server."""
import argparse
import asyncio
from datetime import datetime,timezone
import os
from pathlib import Path
import queue
import secrets
import threading
import time
import uuid

from human_play.paths import ROOT,RUNTIME,HOME,configure_runtime
configure_runtime()
from human_play.recording import record_play,convert_plays


def safe_folder(base,game,seed):
    """Create a new workspace recording path; never overwrite a previous play."""
    import re
    base=Path(base).resolve()
    if not base.is_relative_to(ROOT) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',game):raise ValueError('workspace/game path required')
    path=base/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+game+'-'+str(seed)+'-'+uuid.uuid4().hex[:10])
    path.mkdir(parents=True,exist_ok=False);return path


def event_record(event,frames):
    """Compatibility for older raw metadata readers, not a dataset audit stage."""
    if event.get('type') not in {'keydown','keyup','mousedown','mouseup','mousemove','wheel','blur','note'}:raise ValueError('unknown input event')
    seq=event.get('frame_seq')
    if type(seq) is not int or not 0<=seq<len(frames):raise ValueError('no preceding image')
    return {**event,'source_game_frame':frames[seq].get('game_frame'),
            'source_image':frames[seq]['image'],'sft_approved':False,'replay_verified':False,
            'alignment':'during-frame-capture' if event.get('capture_pending') else 'last-completed-frame'}


def desktop(root,store):
    import tkinter as tk
    from tkinter import ttk,messagebox
    from training.registry import list_games,get_game
    for directory in ['recordings','converted']:(root/directory).mkdir(parents=True,exist_ok=True)
    window=tk.Tk();window.title('GGA · 내 플레이 기록');window.geometry('700x690')
    window.minsize(620,610);window.configure(bg='#f3f5f9')
    style=ttk.Style();style.theme_use('clam');style.configure('TFrame',background='#f3f5f9')
    style.configure('TLabel',background='#f3f5f9',font=('Malgun Gothic',10))
    style.configure('TButton',font=('Malgun Gothic',10),padding=8)
    frame=ttk.Frame(window,padding=22);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='직접 플레이하고, 기록을 학습 자료로',font=('Malgun Gothic',17,'bold')).pack(anchor='w')
    ttk.Label(frame,text='별도 서버 없이 게임 창에서 조작합니다. 검사·선별은 수행하지 않습니다.').pack(anchor='w',pady=(8,18))
    ids=sorted({g['id'] for g in list_games(store=store)})
    ttk.Label(frame,text=f'게임 · {len(ids)}종').pack(anchor='w')
    game=tk.StringVar(value='general_tower_v2' if 'general_tower_v2' in ids else ids[0])
    selector=ttk.Combobox(frame,textvariable=game,values=ids,state='readonly');selector.pack(fill='x',pady=5)
    options=ttk.Frame(frame);options.pack(fill='x',pady=8)
    seed=tk.StringVar(value=str(secrets.randbits(32)));seconds=tk.StringVar(value='300');fps=tk.StringVar(value='10')
    for col,(label,value,width) in enumerate([('시드',seed,16),('최대 초',seconds,9),('저장 FPS',fps,9)]):
        ttk.Label(options,text=label).grid(row=0,column=col,sticky='w',padx=(0,14))
        ttk.Entry(options,textvariable=value,width=width).grid(row=1,column=col,sticky='w',padx=(0,14))
    ttk.Button(options,text='새 시드',command=lambda:seed.set(str(secrets.randbits(32)))).grid(row=1,column=3)
    ttk.Label(frame,text='시작 전 목표·가설 (선택)').pack(anchor='w',pady=(10,4))
    goal=tk.Text(frame,height=2,font=('Malgun Gothic',10),wrap='word');goal.pack(fill='x')
    controls=tk.StringVar(value='게임 창에서 직접 키보드·마우스를 사용하세요. F8을 누르면 저장하고 종료합니다.')
    ttk.Label(frame,textvariable=controls,wraplength=640).pack(anchor='w',pady=12)
    status=tk.StringVar(value='준비 · 화면과 원본 입력을 모두 저장합니다.')
    ttk.Label(frame,textvariable=status,wraplength=640).pack(anchor='w',pady=6)
    buttons=ttk.Frame(frame);buttons.pack(fill='x',pady=8)
    stop=threading.Event();notes=queue.Queue();state={'thread':None,'seq':-1,'folder':None}
    def received(value):
        def show():
            state['seq']=value.get('seq',state['seq'])
            if value.get('status') in {'recording','paused'}:
                label='게임 일시 정지 · 녹화/제한 시간 정지' if value['status']=='paused' else '기록 중'
                status.set(f'{label} · 플레이 {value.get("elapsed_s",0):.1f}초 · 남은 {value.get("remaining_s",0):.1f}초\n'
                           f'화면 {value["frames"]}장 · 입력/메모 {value["events"]}개')
            else:
                start_button.configure(state='normal');stop_button.configure(state='disabled');convert_button.configure(state='normal')
                status.set(('저장 완료 · '+str(value['folder'])) if value.get('status')=='complete' else '오류 · '+str(value.get('error')))
        try:window.after(0,show)
        except RuntimeError:pass
    def start():
        if state['thread'] and state['thread'].is_alive():return
        try:
            chosen=get_game(game.get(),store=store);seed_value=int(seed.get());duration=int(seconds.get());rate=int(fps.get())
            if not 0<=seed_value<2**32 or not 5<=duration<=3600 or not 1<=rate<=30:raise ValueError('시드:0~4294967295, 시간:5~3600초, FPS:1~30')
        except Exception as error:messagebox.showerror('시작할 수 없습니다',str(error));return
        folder=root/'recordings'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:10])
        stop.clear();state['folder']=folder;state['seq']=-1
        notes.initial_goal=goal.get('1.0','end').strip()[:300]
        while not notes.empty():notes.get_nowait()
        controls.set(chosen.spec.controls+'\n게임 Pause/Resume에 녹화와 제한 시간도 연동됩니다. F8: 저장·종료.')
        start_button.configure(state='disabled');stop_button.configure(state='normal');convert_button.configure(state='disabled')
        status.set('게임 창을 불러오고 있습니다…')
        state['thread']=threading.Thread(target=lambda:asyncio.run(record_play(chosen,folder,seed=seed_value,
            seconds=duration,fps=rate,stop=stop,notes=notes,update=received)),daemon=True)
        state['thread'].start()
    start_button=ttk.Button(buttons,text='게임 시작 · 녹화',command=start);start_button.pack(side='left',fill='x',expand=True,padx=(0,8))
    stop_button=ttk.Button(buttons,text='저장하고 종료',command=stop.set,state='disabled');stop_button.pack(side='left',fill='x',expand=True)
    ttk.Label(frame,text='플레이 중 관찰·실패 원인 메모 (선택)').pack(anchor='w',pady=(10,4))
    memo=tk.Text(frame,height=2,font=('Malgun Gothic',10),wrap='word');memo.pack(fill='x')
    def add_note():
        text=memo.get('1.0','end').strip()
        if text and state['thread'] and state['thread'].is_alive():
            notes.put({'text':text[:300],'view_seq':state['seq'],'wall_ns':time.time_ns()});memo.delete('1.0','end')
    ttk.Button(frame,text='메모 저장',command=add_note).pack(anchor='e',pady=5)
    bottom=ttk.Frame(frame);bottom.pack(fill='x',pady=(14,6))
    def convert():
        folder=state['folder']
        if not folder or (state['thread'] and state['thread'].is_alive()):return
        dest=root/'converted'/(folder.name+'-'+uuid.uuid4().hex[:6])
        def work():
            try:
                result=convert_plays([folder],dest)
                window.after(0,lambda:status.set(f'변환 완료 · {result["rows"]}행 · {dest}.zip\n검사와 성공 여부 선별은 하지 않았습니다.'))
            except Exception as error:
                text=str(error);window.after(0,lambda:status.set('변환 오류 · '+text))
            finally:window.after(0,lambda:convert_button.configure(state='normal'))
        convert_button.configure(state='disabled');status.set('저장한 기록을 화면·행동 쌍으로 변환 중…')
        threading.Thread(target=work,daemon=True).start()
    convert_button=ttk.Button(bottom,text='최근 기록 → 학습 형식 변환',command=convert);convert_button.pack(side='left',fill='x',expand=True,padx=(0,8))
    def open_folder():root.mkdir(parents=True,exist_ok=True);os.startfile(str(root))
    ttk.Button(bottom,text='저장 폴더 열기',command=open_folder).pack(side='left')
    ttk.Label(frame,text='원본은 그대로 보관합니다. 변환 자료에는 검사 대기 표시가 붙으며 자동 학습·업로드하지 않습니다.',wraplength=640).pack(anchor='w',pady=8)
    def closing():
        stop.set()
        if state['thread'] and state['thread'].is_alive():
            status.set('기록을 저장한 뒤 창을 닫습니다…');window.after(200,closing)
        else:window.destroy()
    window.protocol('WM_DELETE_WINDOW',closing);window.mainloop()


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HOME)
    p.add_argument('--store',type=Path,default=RUNTIME/'data/games');a=p.parse_args()
    if not a.out.resolve().is_relative_to(ROOT):raise ValueError('project output required')
    desktop(a.out.resolve(),a.store.resolve())


if __name__=='__main__':main()
