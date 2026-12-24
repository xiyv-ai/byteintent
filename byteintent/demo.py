"""Export the paired BANKING77 checkpoints as a self-contained browser demo."""

import base64
import json
from pathlib import Path

import numpy as np


def export(directory=Path("artifacts")):
    directory = Path(directory)
    models = []
    for name in ("mlp", "augmented"):
        with np.load(directory / f"{name}.npz", allow_pickle=False) as bundle:
            meta = json.loads(str(bundle["metadata"]))
            if not models:
                shared = meta
            if meta != shared or meta["bpe"]["special_tokens"]:
                raise ValueError("Expected identical byte BPE and labels without reserved tokens")
            models.append(
                {
                    key: base64.b64encode(bundle[key].astype("<f4").tobytes()).decode("ascii")
                    for key in ("idf", "encoder", "offset", "head", "bias")
                }
            )
    payload = json.dumps(dict(shared, models=models), separators=(",", ":")).replace("<", r"\u003c")
    page = directory / "byteintent.html"
    page.write_text(HTML.replace("__CHECKPOINTS__", payload), encoding="utf-8")
    return page


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ByteIntent · BANKING77</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#192d38;background:#f5f5ef;font:16px/1.5 system-ui,sans-serif}
main{width:min(980px,92%);margin:auto;padding:24px 0 50px}
header,.row{display:flex;align-items:center;gap:12px;justify-content:space-between}
header{padding-bottom:16px;border-bottom:1px solid #ccd4cf;font-weight:750;font-size:20px;letter-spacing:-.6px}
header span{color:#087462;font:600 12px monospace;letter-spacing:1px}
h1{font-size:clamp(29px,4.8vw,48px);letter-spacing:-.05em;line-height:1.12;margin:30px 0 8px}
p,footer{color:#50616a;margin:0 0 19px}
section,article{background:white;border:1px solid #d6dedb;border-radius:16px;padding:clamp(15px,3vw,24px)}
label,h2{font-weight:700;font-size:17px;margin:0}
button{padding:7px 13px;color:#24424a;background:#f3f6f6;border:1px solid #d7e0df;
font:600 14px system-ui;border-radius:9px;cursor:pointer}
button:hover{background:#e0efeb}
button:disabled{opacity:.5;cursor:default}
#swap{background:#193a45;color:white;border-color:transparent}
#swap:hover{background:#215667}
textarea{display:block;resize:vertical;width:100%;margin:12px 0;min-height:78px;border:1px solid #b8c7ca;
border-radius:10px;padding:12px;color:inherit;font:500 18px/1.4 system-ui}
:focus-visible{outline:3px solid #218578;outline-offset:2px}
#examples,#tokens{display:flex;flex-wrap:wrap;gap:7px;align-items:center}
#examples,small,footer{font-size:14px;color:#50616a}
#tokens{margin-top:10px;max-height:150px;overflow:auto}
code{padding:4px 7px;border-radius:5px;background:#e6f3f0;color:#00594e;font-size:15px}
code:nth-child(even){background:#edf0fc;color:#394da2}
aside{border-top:1px solid #e2e6e6;margin-top:18px;padding-top:12px}
#results{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:14px;margin:14px 0}
article{--ink:#3b58ba;border-top:4px solid var(--ink);min-width:0}
article+article{--ink:#087866}
h2{color:var(--ink);font-size:20px;letter-spacing:-.5px}
article .row{font-size:15px;margin-top:16px;align-items:baseline;font-variant-numeric:tabular-nums}
article .row:first-of-type{font-weight:700}
article span:first-child{overflow-wrap:anywhere}
.track{background:#edf0f1;height:7px;margin-top:6px;border-radius:4px;overflow:hidden}
.track div{height:100%;background:var(--ink)}
footer{margin-top:20px}
</style>
<main>
<header>ByteIntent <span>● OFFLINE DEMO</span></header>
<h1>Can a typo change the intent?</h1>
<p>Write an English banking question. Compare how two neural networks rank the 77 BANKING77 intents.</p>
<section>
<div class="row"><label for="question">Your question</label><button id="swap">Add a typo</button></div>
<textarea rows="2" maxlength="500" id="question" autocomplete="off" spellcheck="false"></textarea>
<div id="examples">Try an example</div>
<aside><small id="count"></small><div id="tokens"></div></aside>
</section>
<div id="results" aria-live="polite"></div>
<footer>Each model shows its three highest softmax scores. Both models always choose from the same 77 labels, even for unrelated questions. Text stays in this tab.<br>Seed 7 · Trained on BANKING77 by PolyAI (CC BY 4.0) · github.com/xiyv-ai/byteintent</footer>
<noscript>Enable JavaScript to run both models locally.</noscript>
</main>
<script>
"use strict";
const data = __CHECKPOINTS__;
for (const model of data.models) {
  for (const key of Object.keys(model)) {
    const bytes = Uint8Array.from(atob(model[key]), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    model[key] = Float32Array.from({length:bytes.length / 4}, (_,i) => view.getFloat32(i*4,true));
  }
}
const vocab = Array.from({length:256}, (_,i) => [i]);
const ranks = new Map();
for (const [a,b] of data.bpe.merges) {
  ranks.set(a+","+b,vocab.length);
  vocab.push(vocab[a].concat(vocab[b]));
}
const utf8 = new TextEncoder();
function encode(raw) {
  const text = raw.toLowerCase().replace(/^[\p{White_Space}\x1c-\x1f]+|[\p{White_Space}\x1c-\x1f]+$/gu,"");
  const pieces = /'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;
  const ids = [];
  for (const piece of text.match(pieces) || []) {
    let word = Array.from(utf8.encode(piece));
    while (word.length > 1) {
      let best = Infinity;
      for (let i=1; i<word.length; i++) {
        const rank = ranks.get(word[i-1]+","+word[i]);
        if (rank < best) best = rank;
      }
      if (!Number.isFinite(best)) break;
      const [a,b] = data.bpe.merges[best-256], next = [];
      for (let i=0; i<word.length; i++) {
        if (word[i]===a && word[i+1]===b) {
          next.push(best);
          i++;
        } else next.push(word[i]);
      }
      word = next;
    }
    ids.push(...word);
  }
  return ids;
}
function linear(input, weights, bias) {
  const out = Float64Array.from(bias);
  input.forEach((x,i) => {
    if (x) for (let j=0; j<out.length; j++) out[j] += x * weights[i*out.length+j];
  });
  return out;
}
function predict(ids,m) {
  const counts = new Float32Array(m.idf.length);
  for (const id of ids) counts[id]++;
  const x = counts.map((n,i) => Math.fround(Math.log1p(n))*m.idf[i]);
  const norm = Math.hypot(...x) || 1;
  const hidden = linear(x.map(t => t/norm),m.encoder,m.offset).map(t => Math.max(0,t));
  const scores = linear(hidden,m.head,m.bias);
  const max = Math.max(...scores), exp = scores.map(t => Math.exp(t-max));
  const sum = exp.reduce((a,b) => a+b);
  return Array.from(exp,t => t/sum);
}

const el = id => document.getElementById(id);
const question = el("question"), swap = el("swap");
function add(parent,tag,text="",cls="") {
  const child = document.createElement(tag);
  child.textContent = text;
  child.className = cls;
  parent.append(child);
  return child;
}
const decoder = new TextDecoder("utf-8",{fatal:true});
function tokenText(id) {
  try {
    return decoder.decode(Uint8Array.from(vocab[id])).replaceAll(" ","·").replaceAll("\n","↵").replaceAll("\t","⇥");
  } catch {
    return vocab[id].map(b => "\\x"+b.toString(16).padStart(2,"0")).join("");
  }
}
function typo(text) {
  const words = [...text.matchAll(/[A-Za-z]+/g)].sort((a,b) => b[0].length-a[0].length);
  for (const word of words) {
    const n = word[0].length;
    for (let j=0; j<n-1; j++) {
      const i = word.index + (Math.floor((n-1)/2)+j)%(n-1);
      if (text[i].toLowerCase()!==text[i+1].toLowerCase())
        return text.slice(0,i)+text[i+1]+text[i]+text.slice(i+2);
    }
  }
  return text;
}
let original = null;
function render() {
  const ids = encode(question.value);
  swap.disabled = typo(question.value)===question.value;
  swap.textContent = original===null ? "Add a typo" : "Undo typo";
  el("count").textContent = ids.length ? ids.length+" BPE tokens after lowercasing and trimming · A dot marks a space." : "Enter a question to see tokens and scores.";
  el("tokens").replaceChildren();
  for (const id of ids) add(el("tokens"),"code",tokenText(id)).title = "Token ID "+id;
  el("results").replaceChildren();
  if (!ids.length) return;
  data.models.forEach((model,i) => {
    const card = add(el("results"),"article");
    add(card,"h2",i ? "Typo-augmented MLP" : "Baseline MLP");
    add(card,"small",i ? "Trained with a mix of clean and edited questions" : "Trained on clean questions");
    const scores = predict(ids,model);
    const top = Object.keys(scores).sort((a,b) => scores[b]-scores[a]).slice(0,3);
    for (const id of top) {
      const row = add(card,"div","","row"), pct = scores[id]*100;
      add(row,"span",data.classes[id].replaceAll("_"," "));
      add(row,"span",pct<0.05 ? "<0.1%" : pct.toFixed(1)+"%");
      add(add(card,"div","","track"),"div").style.width = pct+"%";
    }
  });
}
question.oninput = () => {original=null; render()};
swap.onclick = () => {
  if (original===null) {
    original = question.value;
    question.value = typo(original);
  } else {
    question.value = original;
    original = null;
  }
  render();
};
const examples = {
  "Lost card":"I lost my card",
  "PIN change":"How can I change my PIN?",
  "Stolen card":"My card was stolen",
  "Card delivery":"When will my new card arrive?",
  "Refund":"Where is my refund?"
};
for (const [label,text] of Object.entries(examples)) {
  add(el("examples"),"button",label).onclick = () => {
    question.value = text;
    question.oninput();
  };
}
question.value = Object.values(examples)[0];
render();
</script>
</html>
"""


if __name__ == "__main__":
    print(export())
