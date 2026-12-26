"""Rasterize static, pinned sprite definitions for collection-side perception.

This isolated page has no game instance, map, RNG state, score, or network.
Templates are ordinary source graphics, not runtime object coordinates.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".tools/official-relay-check/site")]


def build(out=None):
    from scripts.prepare_ui_expansion import verify_source
    from playwright.sync_api import sync_playwright
    source, proof = verify_source("diegeist")
    out = out or ROOT / ".tools/ui-teacher-assets-v1"
    out.mkdir(parents=True, exist_ok=True)
    code = ""
    for name in ["constants.js", "sprites.js"]:
        text = (source / "src" / name).read_text(encoding="utf-8")
        text = re.sub(r"^import[^\n]*\n", "", text, flags=re.M)
        text = re.sub(r"^export\s+", "", text, flags=re.M)
        code += text + "\n"
    code += """
window.renderTemplates=()=>{
 const result={}, registry=new SpriteRegistry();registry.init();
 for(const [name,canvas] of Object.entries(registry.cache))result[name]=canvas.toDataURL('image/png');
 for(const [biome,theme] of Object.entries(BIOME_THEMES)){
   if(biome==='town')registry.setTown(theme.palette);else registry.setBiome(theme.palette);
   const names=biome==='town'?Object.keys(buildTownTileSprites(theme.palette)):Object.keys(buildBiomeTileSprites(theme.palette));
   for(const name of names)result[biome+':'+name]=registry.get(name).toDataURL('image/png');
 }
 return result;
};
"""
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"))
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.route("**/*", lambda route: route.abort())
            page.set_content("<html><body></body></html>")
            page.add_script_tag(content=code)
            images = page.evaluate("renderTemplates()")
        finally:
            browser.close()
    for name, data in images.items():
        (out / (name.replace(":", "_") + ".png")).write_bytes(base64.b64decode(data.split(",", 1)[1]))
    manifest = {"source": proof["repo"], "commit": proof["commit"],
                "scope": "Static sprite artwork only; isolated renderer has no live game state",
                "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.png"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("STATIC_SPRITES", len(images), flush=True)
    return out


if __name__ == "__main__":
    build()
