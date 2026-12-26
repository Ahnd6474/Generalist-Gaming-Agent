"""Build a bounded, explicitly human-observed SFT view; no success audit."""
import argparse
from pathlib import Path
from human_play.paths import ROOT,HOME,configure_runtime
configure_runtime()
from human_sft_data import prepare


def main():
    p=argparse.ArgumentParser();p.add_argument('converted',type=Path)
    p.add_argument('--recordings',type=Path,default=HOME/'recordings');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not a.out.resolve().is_relative_to(ROOT):raise ValueError('project output required')
    result=prepare(a.converted,a.recordings,a.out)
    print({'rows':result['rows'],'games':result['games'],'native_event_verified':False,'output':str(a.out)})


if __name__=='__main__':main()
