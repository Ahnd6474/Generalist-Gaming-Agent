"""Bounded pre-episode UI readiness checks, never automatic game inputs."""

# Tower initially exposes a nonblank HUD before its start overlay and board
# have painted. Keep this isolated from auto-starting games: waiting globally
# would consume their playable time off camera.
TOWER_READY = """() => {
 const button=document.getElementById('startBtn');
 const canvas=document.querySelector('canvas');
 if(!button||!canvas||button.disabled)return false;
 const r=button.getBoundingClientRect(),s=getComputedStyle(button);
 if(s.display==='none'||s.visibility==='hidden'||+s.opacity===0||
    r.width<=0||r.height<=0||r.left<0||r.top<0||r.right>innerWidth||r.bottom>innerHeight)return false;
 const hit=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
 return !!hit&&(hit===button||button.contains(hit));
}"""


def readiness(game_id):
    if game_id == "general_tower_v2":
        return {"script": TOWER_READY, "minimum_frames": 4, "consecutive_frames": 2,
                "maximum_frames": 80}
    return None
