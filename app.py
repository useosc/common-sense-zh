"""Local web demo: compare the common-sense model with the unfiltered-web model.

  pip install flask
  python app.py            # then open http://127.0.0.1:7860

Both checkpoints stay on GPU (about 0.8 GB total); generation is ~30-100 tok/s.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOK = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
MODELS = {
    "common": "checkpoints/common_100m/best.pt",
    "base": "checkpoints/base_100m/best.pt",
}
_cache: dict[str, object] = {}

app = Flask(__name__)

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>常识模型 vs 网页模型</title>
<style>
body{background:#0f1115;color:#e8eaf0;font:15px/1.6 -apple-system,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:860px;margin:0 auto;padding:18px}
h1{font-size:17px;margin:0 0 4px}.sub{color:#8b93a7;font-size:12px;margin-bottom:14px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
textarea{width:100%;min-height:70px;background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:10px;padding:10px;font:inherit}
button{background:#4f8cff;color:#fff;border:0;border-radius:9px;padding:8px 16px;font:inherit;cursor:pointer}
button:disabled{opacity:.5}
select,label{background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:8px;padding:6px 8px;font:inherit}
.out{background:#171a21;border:1px solid #232733;border-radius:10px;padding:12px;margin-top:10px;white-space:pre-wrap}
.meta{color:#8b93a7;font-size:11px;margin-top:6px}
.chip{background:#1d2433;border:1px solid #2a3040;border-radius:999px;padding:3px 10px;font-size:12px;cursor:pointer;color:#c9d1e3}
</style></head><body><main>
<h1>中文常识模型 vs 未过滤网页模型</h1>
<div class="sub">同结构 100.68M 参数、同 tokenizer、同超参，唯一差别是训练数据。输入开头让它续写。</div>
<div class="row">
  <label>模型
    <select id="model">
      <option value="common">常识模型（T0×6…）</option>
      <option value="base">未过滤网页模型</option>
    </select>
  </label>
  <label>温度 <input id="temp" type="range" min="0" max="1.2" step="0.1" value="0.7" style="vertical-align:middle"> <span id="tv">0.7</span></label>
  <label>长度 <input id="n" type="number" value="60" min="10" max="200" style="width:70px"></label>
</div>
<div class="row" id="chips"></div>
<textarea id="q" placeholder="例如：中国的首都是 / 一天有 / 火警电话是 / 小明问：中午吃什么？妈妈说："></textarea>
<div class="row" style="margin-top:10px"><button id="go">生成</button><span id="status" class="meta"></span></div>
<div class="out" id="out">（输出会显示在这里）</div>
<div class="meta">提示：100M 参数的 base 模型能力有限，输出可能不准确；这里看的是两个模型在同样输入下的差异。</div>
</main><script>
const chips=["中国的首都是","一天有","火警电话是","水在零下会","《静夜思》的作者是","小明问：中午吃什么？\\n妈妈说："];
const box=document.getElementById('chips');
chips.forEach(t=>{const b=document.createElement('span');b.className='chip';b.textContent=t.replace('\\\\n',' ');b.onclick=()=>{document.getElementById('q').value=t;};box.appendChild(b);});
document.getElementById('temp').oninput=e=>document.getElementById('tv').textContent=e.target.value;
async function run(){
  const q=document.getElementById('q').value.trim(); if(!q) return;
  const btn=document.getElementById('go'); btn.disabled=true;
  const st=document.getElementById('status'); st.textContent='生成中…';
  const t0=performance.now();
  try{
    const r=await fetch('/api/gen',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:document.getElementById('model').value,q,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value})});
    const j=await r.json();
    document.getElementById('out').textContent=j.text||j.error;
    st.textContent=`${j.tok_s.toFixed(1)} tok/s · ${((performance.now()-t0)/1000).toFixed(2)}s`;
  }catch(e){document.getElementById('out').textContent=String(e);st.textContent='出错';}
  btn.disabled=false;
}
document.getElementById('go').onclick=run;
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();run();}});
</script></body></html>"""


def get_model(name: str):
    if name not in _cache:
        ck = torch.load(MODELS[name], map_location=DEVICE, weights_only=False)
        cfg = ModelConfig(**ck["model_cfg"])
        m = build_model(cfg).to(DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        _cache[name] = m
    return _cache[name]


@app.get("/")
def index():
    return PAGE


@app.post("/api/gen")
def gen_api():
    body = request.get_json(force=True)
    name = body.get("model", "common")
    q = body.get("q", "").strip()
    n = int(body.get("n", 60))
    temp = float(body.get("temp", 0.7))
    if name not in MODELS:
        return jsonify({"error": "unknown model"}), 400
    m = get_model(name)
    ids = TOK.encode(q, add_special_tokens=False).ids
    x = torch.tensor([ids], device=DEVICE)
    t0 = time.time()
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=n, temperature=temp, top_k=40,
                       eos_id=TOK.token_to_id("<|endoftext|>"))
    dt = max(time.time() - t0, 1e-6)
    text = TOK.decode(y[0].tolist(), skip_special_tokens=True)
    return jsonify({"text": text, "tok_s": (y.shape[1] - len(ids)) / dt})


if __name__ == "__main__":
    print(f"device={DEVICE}; open http://127.0.0.1:7860")
    app.run(host="127.0.0.1", port=7860, debug=False)
