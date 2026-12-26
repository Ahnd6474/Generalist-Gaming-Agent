"""Classify owned source builds and registered games without downloading/playing.

The taxonomy is curated, versioned project metadata. Genre, engine/source
family, executable registration and actual SFT availability remain separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def relative(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def genre_index(taxonomy):
    index = {}
    for genre, spec in taxonomy["genres"].items():
        for value in spec["arcade_ids"]:
            if value in index:
                raise ValueError("source game assigned two primary genres: " + str(value))
            index[value] = genre
    if set(index) != set(range(1, 101)):
        raise ValueError("taxonomy must cover exactly the pinned100 source games")
    return index


class RenderTags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = Counter()

    def handle_starttag(self, tag, attrs):
        self.tags[tag] += 1


def inspect_entry(text):
    parser = RenderTags()
    parser.feed(text)
    result = {"canvas_elements": parser.tags["canvas"], "svg_elements": parser.tags["svg"]}
    # A DOM board might draw SVG marks later; this is static evidence only.
    result["renderer_hint"] = "canvas_present" if result["canvas_elements"] else "dom_without_static_canvas"
    marker = re.search(r"window\.__arcadeMissionSource\s*=\s*Object\.assign\(", text)
    if marker:
        source, _ = json.JSONDecoder().raw_decode(text[marker.end():].lstrip())
        result["public_objective_description"] = source.get("note")
        result["objective_label"] = source.get("label")
    return result


def collect(runtime, data, archive, taxonomy_path):
    tax = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    index = genre_index(tax)
    config = json.loads((ROOT/"config/diversity_games.json").read_text(encoding="utf-8"))
    archive_raw = archive.read_bytes()
    if sha(archive_raw) != config["archive_sha256"]:
        raise ValueError("pinned source archive differs")
    cert = json.loads((runtime/"runtime-manifest.json").read_text(encoding="utf-8"))
    available = cert["available_games"]
    if len(available) != len(set(available)):
        raise ValueError("duplicate registered game")
    official_path = runtime/"generalist-gaming-agent/games.json"
    if sha(official_path.read_bytes()) != cert["files_sha256"]["generalist-gaming-agent/games.json"]:
        raise ValueError("official registry changed")
    official = json.loads(official_path.read_text(encoding="utf-8"))["games"]
    meta, slug_ids = {}, {}
    for gid in available:
        if gid in official:
            meta[gid] = official[gid]
        else:
            path = runtime/"data/games"/gid/"game.json"
            if sha(path.read_bytes()) != cert["files_sha256"][path.relative_to(runtime).as_posix()]:
                raise ValueError("registered metadata changed: " + gid)
            m = json.loads(path.read_text(encoding="utf-8")); meta[gid] = m
            if m["source_url"].startswith("https://github.com/NnopponS/100-games/"):
                slug = m["entry"].split("/")[0]
                if slug in slug_ids: raise ValueError("two active versions for source build: " + slug)
                slug_ids[slug] = gid
    data_cert = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    train_raw = (data/"train.jsonl").read_bytes()
    if sha(train_raw) != data_cert["files_sha256"]["train.jsonl"]:
        raise ValueError("SFT rows changed")
    label_counts, roles, provenance, native_flags = Counter(), Counter(), Counter(), Counter()
    for line in train_raw.decode("utf-8").splitlines():
        row = json.loads(line)
        if row["split"] != "train" or row["game"] not in available:
            raise ValueError("unknown game or nontraining row in SFT")
        label_counts[row["game"]] += 1
        roles[row["role"]] += 1
        provenance[row.get("supervision", {}).get("kind", "unspecified")] += 1
        if row.get("native_event_verified") is True: native_flags[row["game"]] += 1
    if sum(label_counts.values()) != data_cert["rows"]:
        raise ValueError("SFT manifest count differs")
    registered, source_rows = [], []
    with zipfile.ZipFile(archive) as z:
        root = z.namelist()[0].split("/")[0]+"/"
        text = z.read(root+"assets/games.js").decode("utf-8")
        games, _ = json.JSONDecoder().raw_decode(text.split("=", 1)[1].lstrip())
        if len(games) != 100 or {g["id"] for g in games} != set(index):
            raise ValueError("source game index changed")
        for game in games:
            entry = game["dir"]+"/index.html"
            raw = z.read(root+entry)
            gid = slug_ids.get(game["dir"])
            row = {"source_game_id": game["id"], "source_slug": game["dir"], "title": game["title"],
                   "upstream_category": game["cat"], "primary_genre": index[game["id"]],
                   "source_family": "arcade100", "engine_family": "arcade100_vanilla_js_dom_canvas",
                   "visual_style": "100-games 공통 stage-light 테마·2D",
                   "source_entry": entry, "source_entry_sha256": sha(raw),
                   "game_id": gid, "registered": gid is not None,
                   "source_repository": "NnopponS/100-games", "source_commit": config["commit"],
                   "status": "registered" if gid else "source_only_not_runtime_verified",
                   "sft_rows": label_counts.get(gid, 0),
                   "concept": tax.get("concept_overrides", {}).get(str(game["id"]), game["dir"]),
                   **inspect_entry(raw.decode("utf-8"))}
            source_rows.append(row)
            if gid: registered.append({**row, "controls": meta[gid]["controls"]})
    for gid in available:
        if gid in slug_ids.values(): continue
        if gid not in tax["non_arcade_games"]:
            raise ValueError("non-arcade game needs explicit taxonomy: " + gid)
        spec = tax["non_arcade_games"][gid]
        row = {"game_id": gid, "title": spec["title"], "primary_genre": spec["genre"],
               "source_family": "official_sample" if gid in official else meta[gid]["family"],
               "engine_family": spec["engine_family"], "visual_style": spec["style"],
               "engine_evidence": spec.get("engine_evidence"), "registered": True,
               "status": "heldout_evaluation_only" if gid in cert.get("heldout_games", []) else "registered",
               "sft_rows": label_counts.get(gid, 0), "concept": spec.get("concept", gid),
               "controls": meta[gid]["controls"]}
        if gid not in official: row["source_repository"] = meta[gid]["source_url"]
        source_rows.append(row); registered.append(row)
    if {r["game_id"] for r in registered} != set(available):
        raise ValueError("registered coverage mismatch")
    for row in source_rows:
        row["genre_ko"] = tax["genres"][row["primary_genre"]]["ko"]
        row["secondary_skill_tags"] = tax["genres"][row["primary_genre"]]["skills"]
        row["native_event_flagged_rows"] = native_flags.get(row.get("game_id"), 0)
        row["all_sft_rows_are_successful_episodes"] = False
    # Registered rows are copies so fill their derived fields independently.
    sources_by_gid = {r["game_id"]:r for r in source_rows if r["registered"]}
    registered = [sources_by_gid[gid] for gid in available]
    for row in registered:
        row["controls"] = meta[row["game_id"]]["controls"]
    by_genre = []
    for key, spec in tax["genres"].items():
        selected = [r for r in registered if r["primary_genre"] == key]
        owned = [r for r in source_rows if r["primary_genre"] == key]
        by_genre.append({"genre":key, "ko":spec["ko"], "registered_games":len(selected),
            "sft_games":sum(r["sft_rows"]>0 for r in selected), "sft_rows":sum(r["sft_rows"] for r in selected),
            "owned_source_builds":len(owned), "games":[r["title"] for r in selected],
            "raw_only_examples":[r["title"] for r in owned if not r["registered"]][:6]})
    missing = [r for r in registered if not r["sft_rows"] and r["status"] != "heldout_evaluation_only"]
    historical_targets=set(tax["success_collection_targets"])
    covered_historical_targets=sorted(historical_targets & {gid for gid,n in label_counts.items() if n>0})
    plan = {"schema":"gga-genre-collection-plan-v1", "execution_started":False,
            "missing_demonstrations":[{"game":r["game_id"],"title":r["title"],"genre":r["genre_ko"],
                **tax["success_collection_targets"].get(r["game_id"],{'criterion':'새 게임의 명시적 완료·성과 기준을 먼저 정의','scope':'미정'})} for r in missing],
            "original_ten_targets_now_with_sft":covered_historical_targets,
            "raw_genres_without_registered_environment":[r for r in by_genre if not r["registered_games"]],
            "external_acquisition_targets":[
                {"genre":"platformer_2d", "ko":"횡스크롤 플랫폼·액션", "reason":"수집 구간·수준·시각 스타일 다양성을 계속 늘릴 필요", "style":"독립 픽셀아트/타일맵 엔진"},
                {"genre":"sports", "ko":"스포츠", "reason":"성과·세부 종목·독립 구현별 데이터 범위 보강", "style":"공통 테마가 아닌 별도 물리·시각 구현"},
                {"genre":"cards_chance", "ko":"카드·턴제 전략", "reason":"실제 판단 분기가 있는 카드·턴제 경험 보강", "style":"독립 카드/보드 UI; 순수 무작위 게임은 후순위"},
                {"genre":"3d_navigation", "ko":"실제 3D 공간 탐색", "reason":"현재는 2D 화면 중심; 장식용3D와 구분", "style":"WebGL/Godot 등 별도 구현"},
                {"genre":"racing", "ko":"레이싱·물리 제어", "reason":"Off Line은 아직 단1행; 다양한 주행 과제 보강 필요", "style":"독립 주행/비행 화면"}],
            "quality_rules":["새 엔진·화면 스타일을 우선하고 같은 테마의 타이틀 수만 늘리지 않는다.",
                "행동 선택에는 공개 픽셀·조작 설명·도구 결과만 사용한다.",
                "native 판독은 수집 후 채택/제외 검사에만 사용한다.",
                "성공·양성 구간·합법 입력·시작 성공을 구분하고 실패를 성공 SFT로 넣지 않는다.",
                "게임 family와 seed를 분리하며 파생 버전 간 검증 누수를 확인한다.",
                "출처·라이선스·커밋·파일SHA·이미지/행동 정렬을 보존한다."]}
    summary = {"registered_environments":len(registered), "train_environments":len(cert["train_games"]),
               "heldout_environments":len(cert.get("heldout_games", [])),
               "owned_source_builds":len(source_rows), "raw_only_builds":sum(not r["registered"] for r in source_rows),
               "sft_games":len(label_counts), "sft_rows":sum(label_counts.values()),
               "missing_train_demonstrations":len(missing),
               "original_ten_targets_with_sft":len(covered_historical_targets),
               "registered_source_families":dict(Counter(r["source_family"] for r in registered)),
               "registered_engine_families":dict(Counter(r["engine_family"] for r in registered)),
               "source_upstream_categories":dict(Counter(r.get("upstream_category") for r in source_rows if r.get("upstream_category"))),
               "arcade100_registered_share":sum(r["source_family"]=="arcade100" for r in registered)/len(registered),
               "sft_roles":dict(roles),"sft_provenance":dict(provenance),"by_genre":by_genre}
    return {"schema":"gga-owned-game-inventory-v1", "generated_at":datetime.now(timezone.utc).isoformat(),
            "taxonomy_sha256":sha(taxonomy_path.read_bytes()),
            "inputs":{"runtime":relative(runtime),"runtime_manifest_sha256":sha((runtime/"runtime-manifest.json").read_bytes()),
                      "data":relative(data),"data_manifest_sha256":sha((data/"manifest.json").read_bytes()),
                      "archive":relative(archive),"archive_sha256":sha(archive_raw)},
            "counting_rules":tax["counting_rules"], "summary":summary,
            "registered_games":registered,"owned_source_games":source_rows,
            "excluded_local_items":[{"id":"tiny_runner_v1","reason":"examples/tiny_runner and tests/test_training.py fixture"},
                {"id":"javascript-racer","reason":"excluded source, not in registered runtime; source README attribution issue"},
                {"id":"duplicate_copies_or_retired_versions","reason":"같은 활성 게임·구현의 중복 복사본과 구버전은 중복 집계하지 않는다"}],
            "collection_plan":plan}


def write_reports(result, out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"inventory.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"collection-plan.json").write_text(json.dumps(result["collection_plan"],ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fields=["game_id","source_game_id","title","genre_ko","primary_genre","source_family","engine_family","visual_style",
            "registered","status","sft_rows","native_event_flagged_rows","source_slug","upstream_category","controls"]
    for name, rows in [("registered-games.csv",result["registered_games"]),("owned-source-games.csv",result["owned_source_games"])]:
        with (out/name).open("w",encoding="utf-8-sig",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    summary=result["summary"]
    text=["# 보유 게임 장르 분류", "",f"등록 환경 **{summary['registered_environments']}개**, 원본 구현 **{summary['owned_source_builds']}개**, SFT **{summary['sft_games']}종 / {summary['sft_rows']:,}행**.",
          f"원본만 있는{summary['raw_only_builds']}개는 아직 실행·판독·학습 검증을 마친 환경이 아니다. Tetris/2048의 다른 구현도 별도 build로 센다.","",
          "| 주 장르 | 등록 환경 | SFT가 있는 게임 | SFT행 | 원본 구현 | 등록 게임 |",
          "|---|---:|---:|---:|---:|---|"]
    for row in summary["by_genre"]:
        text.append(f"| {row['ko']} | {row['registered_games']} | {row['sft_games']} | {row['sft_rows']:,} | {row['owned_source_builds']} | {', '.join(row['games']) or '—'} |")
    share=summary['arcade100_registered_share'];arcade=summary['registered_source_families'].get('arcade100',0)
    text += ["", "## 편중", "", f"- 등록{summary['registered_environments']}개 중{arcade}개({share:.1%})가 100-games 공통 테마·코드 컬렉션이다.",
             f"- Cavebots는 평가 전용이다. 학습 시연이 없는 환경은{summary['missing_train_demonstrations']}개다.",
             "- SFT행은 조회·호출·복귀도 포함한다. 성공 판수나 물리 행동 수로 읽지 않는다.",
             "- 장르 분류는 이 프로젝트의 작업용 분류이며 공식 Kaggle 장르와 다를 수 있다.", "", "## 현재 시연이 없는 환경", "", "| 게임 | 장르 | 수집 채택 기준 |", "|---|---|---|"]
    for row in result["collection_plan"]["missing_demonstrations"]:
        text.append(f"| {row['title']} | {row['genre']} | {row['criterion']} |")
    text += ["", "## 등록 전 원본에서 이미 찾을 수 있는 부족 장르", ""]
    for row in result["collection_plan"]["raw_genres_without_registered_environment"]:
        text.append(f"- {row['ko']}: {row['owned_source_builds']}개 — {', '.join(row['raw_only_examples'])}")
    text += ["", f"전체 목록: `registered-games.csv`({summary['registered_environments']}개), `owned-source-games.csv`({summary['owned_source_builds']}개).", "",
             "이번 실행은 인벤토리·분류·수집 기준 작성이며 새로운 다운로드·시연 수집·모델 학습은 실행하지 않았다.", ""]
    (out/"summary.md").write_text("\n".join(text),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,default=ROOT/".tools/genre-training-v1/game-runtime")
    p.add_argument("--data",type=Path,default=ROOT/".tools/genre-training-v1/data")
    p.add_argument("--archive",type=Path,default=ROOT/".tools/game-pipeline-v1/arcade.zip")
    p.add_argument("--taxonomy",type=Path,default=ROOT/"config/game_taxonomy.json")
    p.add_argument("--out",type=Path,default=ROOT/".tools/game-inventory-v2")
    args=p.parse_args();result=collect(args.runtime,args.data,args.archive,args.taxonomy);write_reports(result,args.out)
    summary=result["summary"]
    print(json.dumps({k:v for k,v in summary.items() if k not in {"by_genre","sft_provenance","sft_roles"}},ensure_ascii=False))


if __name__=="__main__":main()
