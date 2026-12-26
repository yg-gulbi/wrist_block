"""Self-contained replay of wrist depth, association and offline pad decisions."""

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np


SCENES = {
    "pos_throw": "+Y에서 던지기", "pos_hold": "손에 들고 있기", "pos_carry": "들고 접근하기",
    "pos_no_person": "사람 없음", "pos_no_ball": "사과 없음", "pos_lost": "잠시 가림",
    "pos_switch_ball": "다른 물체 출현", "pos_outside": "멀리 벗어난 투구", "pos_drag": "공기 저항 · 보정 전",
    "pos_drag_model": "공기 저항 · 보정 후 다른 투구",
    "neg_throw": "−Y 비교",
}


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def depth_view(path):
    # Quantise the optical Z data for display. Share identical images across scenes.
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != (480, 848):
        raise ValueError(f"Expected an 848×480 depth frame at {path}")
    bins = np.clip((3050 - np.minimum(depth, 3050).astype(np.int16)) // 100, 0, 28)
    shades = (24 + 8 * bins).astype(np.uint8)
    shades[depth == 0] = 0
    return shades


def store(images, shades):
    ok, png = cv2.imencode(".png", shades, [cv2.IMWRITE_PNG_COMPRESSION, 5])
    if not ok:
        raise ValueError("Cannot encode the depth preview")
    return images.setdefault(png.tobytes(), len(images))


def numbers(row, fields, scale=1):
    keys = fields.split()
    if any(not row[k] for k in keys):
        return None
    return [round(float(row[k]) * scale, 3) for k in keys]


def geometry_settings(path):
    """Read per-clip base coordinates in mm. Old clips have no geometry file."""
    rest = [0, -700 if path.parent.name.startswith("neg_") else 700, 400]
    if not path.is_file():
        return {}, 55, rest
    geometry = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    limits = {}
    try:
        face = geometry.getNode("face")
        if not face.empty():
            centre = face.mat()
            if centre is None or centre.shape != (3, 1) or not np.isfinite(centre).all():
                raise ValueError(f"Expected a finite 3×1 face in {path}")
            rest = (1000. * centre[:, 0]).round(6).tolist()
        table = geometry.getNode("tcp_workspace")
        if table.isMap():
            for key in ("x_min", "x_max", "y_min", "y_max", "z_min"):
                node = table.getNode(key + "_m")
                if (node.isReal() or node.isInt()) and np.isfinite(node.real()):
                    limits[key] = round(node.real() * 1000, 6)
        workspace = geometry.getNode("workspace")
        reserve = .055
        if workspace.isMap() and not workspace.getNode("reserve_s").empty():
            reserve = workspace.getNode("reserve_s").real()
    finally:
        geometry.release()
    return limits, round(1000 * reserve, 6), rest


def milestones(frames, plan, end):
    """Times in ms from observations and the exported plan. Never infer release from truth."""
    def first(state):
        return next((f["t"] for f in frames if f["s"] == state), None)

    decision = next((f for f in frames if f["s"] == "preview"), None)
    if decision is None:
        decision = next((f for f in frames if f["s"] in
                         {"late", "outside_tcp", "outside", "workspace_unset"}), None)
    if bool(plan) != bool(decision and decision["s"] == "preview"):
        raise ValueError("Inconsistent plan and preview")
    arrival = None
    if plan:
        arrival = round(decision["t"] + decision["timing"][1], 6)
        if arrival > end:
            arrival = None
    return [frames[0]["t"], first("acquiring"), first("held"), first("observing"),
            first("confirming"), decision["t"] if decision else None, arrival, end]


def load(path, images):
    src, out = path / "input", path / "output"
    truth = json.loads((src / "truth.json").read_text(encoding="utf-8"))
    data = []
    frames = rows(src / "frames.csv")
    decisions = rows(out / "decisions.csv")
    if not frames or len(frames) != len(decisions):
        raise ValueError(f"Missing decisions in {path}")
    # Encode only the part that changed from the first frame of this clip.
    first = depth_view(src / frames[0]["file"])
    background = store(images, first)
    for frame, row in zip(frames, decisions):
        if abs(float(frame["stamp_s"]) - float(row["stamp_s"])) > 1e-6:
            raise ValueError(f"Mismatched exposure time in {path}")
        view = depth_view(src / frame["file"])
        x, y, w, h = cv2.boundingRect(cv2.absdiff(view, first))
        crop = [x, y, w, h, store(images, view[y:y+h, x:x+w])] if w else None
        info = dict(t=round(1000 * float(row["stamp_s"]), 6), crop=crop,
                    s=row["state"], people=int(row["person_count"]), hand=row["at_hand"] == "1",
                    box=numbers(row, "person_x person_y person_w person_h"),
                    apple=numbers(row, "ball_u ball_v ball_radius_px"))
        if row["state"] in ("confirming", "preview", "late", "outside_tcp", "outside", "workspace_unset"):
            info.update(xyz=numbers(row, "target_x target_y target_z", 1000),
                        contact=round(float(row["contact_s"]) * 1000, 3),
                        timing=numbers(row, "remaining_s travel_s reachable_m", 1000))
        data.append(info)
    plan = []
    if (out / "plan.csv").exists():
        plan = [numbers(r, "stamp_s x_m z_m", 1000) for r in rows(out / "plan.csv")]
    tcp, reserve, rest = geometry_settings(path / "geometry.yml")
    end = max(data[-1]["t"], 1000 * (truth.get("contact_s") or 0))
    return dict(name=SCENES[path.name], sign=-1 if path.name.startswith("neg_") else 1,
                release=1000 * (truth.get("release_s") or 0), end=end,
                contact=1000 * truth["contact_s"] if truth.get("contact_s") is not None else None,
                target=[round(v * 1000, 3) for v in truth["target_m"]] if truth.get("target_m") else None,
                frames=data, plan=plan, background=background, tcp=tcp, reserve=reserve, rest=rest,
                steps=milestones(data, plan, end))


def build(root):
    if not (root / "pos_throw").is_dir():
        raise ValueError("Expected pos_throw in the results directory")
    images = {}
    scenes = [load(root / key, images) for key in SCENES if (root / key).is_dir()]
    pngs = [base64.b64encode(png).decode("ascii") for png in images]
    return (PAGE.replace("@DATA@", json.dumps(scenes, ensure_ascii=False, allow_nan=False,
                                               separators=(",", ":")).replace("<", r"\u003c"))
            .replace("@IMAGES@", json.dumps(pngs)))


PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>모형 사과 추적 · 손목 카메라 합성 시험</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f0f4f7;color:#132f46;font:15px/1.55 system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:clamp(12px,2.4vw,30px)}
header,.bar,.controls,.guide,aside,section h2,.key{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.bar,section h2{justify-content:space-between}
h1{font-size:clamp(23px,2.6vw,32px);margin:0;letter-spacing:-.045em}
header span{font-size:13px;color:#456071}p{margin:6px 0 18px;color:#455e70}
button,select{font:inherit;font-size:14px;font-weight:600;color:inherit;cursor:pointer;border:1px solid #bed0dc;border-radius:8px;background:white;padding:8px 11px}
button:enabled:hover,select:hover{border-color:#008177;background:#e6f5f4}
button:disabled{cursor:default;color:#7a8995;background:#f4f7f9;border-color:#e0e8ef}
button:focus-visible{outline:3px solid #2a789c;outline-offset:2px}
label{line-height:2;color:#375165;font-size:14px}label select{margin-left:6px}
article{background:white;border:1px solid #d6e1e7;overflow:hidden;border-radius:16px}
.bar{background:#102f46;color:white;padding:13px 19px}.bar output{font-size:17px;font-weight:700}
#summary{color:#c4dfed;font-size:14px;font-weight:500}
.tcp{display:flex;flex-wrap:wrap;gap:4px 20px;background:#eff5f8;color:#385770;
     border-bottom:1px solid #d6e1e7;padding:9px 19px;font-size:13px}
.tcp b{color:#15364c}
.plots{display:grid;grid-template-columns:1.83fr 1fr}
section{min-width:0;padding:14px}section+section{border-left:1px solid #d6e1e7}
section h2{margin:0 2px 10px;font-size:16px}
small{font-size:13px;color:#496678;font-weight:400}
svg{display:block;width:100%;font:13px system-ui,sans-serif;fill:#486779}
#camera{background:#111f2f;border-radius:9px}
.key{gap:3px 12px;margin-top:7px;color:#34536b;font-size:13px}
.key b{font-size:16px}
aside{background:#eff5f8;border-block:1px solid #dbe6ef;padding:11px 0;gap:0}
aside div{flex:1;text-align:center;color:#466075;font-size:13px}aside div+div{border-left:1px solid #c9d8e0}
aside output{display:block;color:#113148;font-size:18px;font-weight:700}
.controls{padding:14px 18px}#play{background:#036f68;color:white;min-width:93px}
.controls label{display:flex;align-items:center;gap:5px;cursor:pointer}
#single{width:16px;height:16px;accent-color:#007b73;margin:0}
#seek{flex:1;min-width:130px;accent-color:#007b73;cursor:pointer}
#clock{font-size:14px}.steps{display:grid;grid-template-columns:repeat(8,1fr);gap:6px;padding:12px 14px 0}
.steps button{font-size:14px;padding:8px 3px 7px;line-height:1.4}
.steps span{display:block;font-size:11px;font-weight:500}
.steps .num{font-weight:750;letter-spacing:.08em}
.steps button[aria-current=step]{background:#056d66;color:white;border-color:#056d66}
.guide{padding:11px 14px;font-size:14px;flex-wrap:nowrap}
#hint{flex:1;min-width:0;color:#294b63}
#next{background:#11334b;color:white}#next:disabled{background:#f4f7f9;color:#7a8995}
.controls .marker{font-size:12px;padding:5px 8px}
footer{font-size:13px;margin:14px 3px;color:#466174}
@media(max-width:760px){.plots{display:block}section+section{border-top:1px solid #d6e1e7;border-left:0}
section{padding:11px}#face{max-width:300px;margin:auto}.bar{gap:2px;padding:9px 13px}.bar output{width:100%;font-size:15px}
aside{row-gap:8px}aside div{flex:0 0 50%}aside div:nth-child(odd){border:0}aside output{font-size:16px}
.controls,.steps,.guide{padding-inline:10px}.steps{grid-template-columns:repeat(4,1fr);gap:4px}
.steps button{font-size:13px;padding:5px 1px}.guide{flex-wrap:wrap;justify-content:space-between;gap:6px}
#hint{order:-1;flex-basis:100%;font-size:13px}.guide button{padding:6px 10px}
#seek{flex-basis:100%;order:-1}.key{font-size:12px}#clock{font-size:12px}}
</style>
<main><header><div><span>손목 카메라 · 합성 시험 · 구동 명령 없음</span><h1>모형 사과 추적과 패드 이동</h1></div>
<label>장면<select id="scene"></select></label></header>
<p id="axis"></p>
<article>
<nav class="steps" id="steps" aria-label="투구 단계"></nav>
<div class="guide">
<button id="prev">← 이전 단계</button>
<span id="hint" aria-live="polite"></span>
<button id="next">다음 단계 →</button></div>
<div class="bar"><output id="state"></output><output id="summary"></output></div>
<div class="tcp"><b>TCP 작업영역 · 베이스 기준</b>
<span>X <b id="tableX"></b></span><span>Y <b id="tableY"></b></span>
<span>최저 높이 <b id="tableZ"></b></span></div>
<div class="plots">
<section><h2>손목에서 본 깊이 영상 <small id="frame"></small></h2>
<svg id="camera" viewBox="0 0 848 480" role="img" aria-label="깊이 영상, 사람 후보와 모형 사과의 검출 결과">
<defs><filter id="ramp" color-interpolation-filters="sRGB"><feColorMatrix values=".65 0 0 0 0 0 .88 0 0 .05 0 0 .95 0 .10 0 0 0 1 0"/></filter></defs>
<g filter="url(#ramp)"><image id="depth" width="848" height="480"/><image id="crop"/></g>
<g id="overlay"></g></svg>
<div class="key"><span><b style="color:#00887c">□</b> 사람 후보</span>
<span><b style="color:#c35a00">◯</b> 사과 후보</span><span><b style="color:#af6700">┄</b> 관측 경로</span><span>가까울수록 밝음</span></div></section>
<section><h2>타격면 확대 <small>베이스 X · Z (mm)</small></h2>
<svg id="face" viewBox="0 0 360 324" role="img" aria-label="패드와 시간 내 도달 범위, 예상 접촉점"></svg>
<div class="key"><span><b style="color:#416074">●</b> 대기점 <span id="restXZ"></span></span>
<span><b style="color:#00816f">◯</b> 패드 반경 60 mm</span>
<span><b style="color:#639cdc">●</b> 시간 내 이동 범위</span><span><b style="color:#793fae">＋</b> 예측점</span>
<span><b style="color:#c56200">●</b> 모의 도달점</span></div></section>
</div>
<aside>
<div>예측 당시 남은 시간<output id="remaining"></output></div>
<div>이동 시간 + 여유 <span id="reserve"></span><output id="needed"></output></div>
<div>대기점에서 예측점까지<output id="distance"></output></div>
<div>시간 내 이동 반경<output id="reach"></output></div>
</aside>
<div class="controls"><button id="play">재생</button>
<select id="speed" aria-label="재생 속도"><option value=".1">0.1배</option><option value=".2" selected>0.2배</option><option value="1">1배</option></select>
<label><input type="checkbox" id="single">단계마다 멈춤</label>
<input id="seek" type="range" min="0" step="any" aria-label="경과 시간"><output id="clock"></output>
<button class="marker" id="release" hidden></button><button class="marker" id="loss" hidden></button>
</div></article>
<footer>높이 80 mm의 가벼운 모형 사과를 근사한 합성 깊이 영상입니다. 사람 후보는 깊이 실루엣의 형태로 추정합니다.
손 근처 판정은 실제 파지를 보장하지 않습니다. 던진 시각은 시뮬레이션 설정값입니다. 회색 단계는 해당 장면에서 진행되지 않았습니다.
모의 TCP는 패드 중심입니다. 파란 영역은 판단 시점의 이동 가능 반경을 설정된 TCP 경계에서 잘라 표시합니다.
미설정 경계는 표시하지 않습니다. 실제 장비의 충돌과 제어 지연은 검증하지 않았습니다.</footer>
</main><script>
const scenes=@DATA@, images=@IMAGES@;
const el=id=>document.getElementById(id), select=el('scene'), slider=el('seek');
const state={
  waiting_person:'사람 후보 대기',waiting_ball:'손 근처 사과 대기',acquiring:'손 근처 후보 확인 중',
  held:'추적 대상 확정 · 던지기 대기',observing:'접근 궤적 관측 중',confirming:'접촉 위치와 시각 확인 중',
  waiting_motion:'접근 대기',tracking:'계획 후 계속 추적 중',track_lost:'추적 끊김',outside_view:'관측 영역 밖',
  preview:'패드 이동 계획 확정',late:'보류 · 시간 부족',outside_tcp:'보류 · TCP 작업영역 밖',outside:'보류 · 이동 범위 초과',
  workspace_unset:'보류 · TCP 경계 미설정',
  no_intercept:'접촉 경로 없음',uncertain:'예측 불확실',non_ballistic:'자유비행 조건 미충족',ambiguous:'후보가 여러 개'
};
const ms=v=>Math.round(v)+' ms', mm=v=>v.toFixed(1)+' mm';
const labels=['사람 찾기','사과 찾기','추적 확정','비행 관측','접촉 예측','이동 판단','패드 도착','결과 확인'];
let d,decision,end,t,raf,previous,active,loss;
function camera(i){
  const f=d.frames[i];
  const crop=el('crop');
  crop.setAttribute('visibility',f.crop?'visible':'hidden');
  if(f.crop){
    ['x','y','width','height'].forEach((key,j)=>crop.setAttribute(key,f.crop[j]));
    crop.setAttribute('href','data:image/png;base64,'+images[f.crop[4]]);
  }
  el('frame').textContent=t>d.frames.at(-1).t?'영상 종료 · 마지막 프레임':`${i+1} / ${d.frames.length}장 · 90 Hz`;
  let marks='';
  if(f.box){
    const [x,y,w,h]=f.box;
    marks+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" stroke="#48e2c5" fill="none" stroke-width="2.5"/>`;
  }
  if(f.apple){
    const [u,v,r]=f.apple, trail=[];
    for(let j=i;j>=0;j--){
      const a=d.frames[j];
      if(!a.apple||a.s==='track_lost'||a.s==='waiting_ball'||a.s==='waiting_person')break;
      trail.push(a.apple.slice(0,2).join(','));
    }
    marks+=`<polyline points="${trail.join(' ')}" stroke="#ffd391" stroke-dasharray="7 4" stroke-width="3" fill="none"/>
      <circle cx="${u}" cy="${v}" r="${r+4}" stroke="#ffab37" stroke-width="3.5" fill="none"/>`;
  }
  el('overlay').innerHTML=marks;
}
function padAt(time){
  if(!d.plan.length||time<d.plan[0][0])return [0,d.rest[0],d.rest[2]];
  const j=d.plan.findIndex(a=>a[0]>=time);
  if(j<1)return j===0?d.plan[0]:d.plan.at(-1);
  const a=d.plan[j-1],b=d.plan[j];
  return a.map((v,k)=>v+(b[k]-v)*(time-a[0])/(b[0]-a[0]));
}
function face(event,pad,done){
  const [x0,y,z0]=d.rest;
  // Keep a fixed close-up for normal throws. Fit outliers on either side,
  // without revealing the simulated contact point before it is reached.
  const r=Math.max(130,event?.timing[2]??0);
  let xmin=x0-r,xmax=x0+r,zmin=z0-r,zmax=z0+r;
  function include(x,z,radius){
    xmin=Math.min(xmin,x-radius);xmax=Math.max(xmax,x+radius);
    zmin=Math.min(zmin,z-radius);zmax=Math.max(zmax,z+radius);
  }
  include(pad[1],pad[2],60);
  if(event)include(event.xyz[0],event.xyz[2],event.s==='preview'?60:0);
  if(done)include(d.target[0],d.target[2],0);
  const scale=Math.min(282/(xmax-xmin),255/(zmax-zmin));
  const X=x=>195+(x-(xmin+xmax)/2)*scale, Z=z=>151.5-(z-(zmin+zmax)/2)*scale;
  let tick=50;
  while(tick*scale<46)tick*=2;
  const circle=(x,z,r,color,alpha,style='')=>`<circle cx="${X(x)}" cy="${Z(z)}" r="${r*scale}" stroke="${color}" stroke-width="2" fill="${color}" fill-opacity="${alpha}" ${style}/>`;
  let s='';
  const xStart=Math.ceil(((xmin+xmax)/2-145/scale)/tick)*tick;
  const zStart=Math.ceil(((zmin+zmax)/2-135/scale)/tick)*tick;
  for(let x=xStart;X(x)<=340;x+=tick)
    s+=`<path d="M${X(x)} 10V293" stroke="#dce4e9"/><text x="${X(x)}" y="314" text-anchor="middle">${x}</text>`;
  for(let z=zStart;Z(z)>=16;z+=tick)
    s+=`<path d="M40 ${Z(z)}H350" stroke="#dce4e9"/><text x="34" y="${Z(z)+5}" text-anchor="end">${z}</text>`;
  // Slice the configured table footprint at this demo's fixed Y. Only the
  // allowed TCP centres are clipped. The physical pad can overhang the mask.
  const a=d.tcp, inY=y>=(a.y_min??-Infinity)&&y<=(a.y_max??Infinity);
  const left=Math.max(40,X(a.x_min??-Infinity)),right=Math.min(350,X(a.x_max??Infinity));
  const floor=Math.min(293,Z(a.z_min??-Infinity));
  if(inY&&right>left&&floor>10){
    const area=`x="${left}" y="10" width="${right-left}" height="${floor-10}"`;
    if(left>40||right<350||floor<293){
      s+=`<path d="M40 10H350V293H40Z M${left} 10H${right}V${floor}H${left}Z"
        fill="#ffe5d0" fill-opacity=".62" fill-rule="evenodd"/>`;
    }
    if(event)s+=`<clipPath id="valid"><rect ${area}/></clipPath>`+
      circle(x0,z0,event.timing[2],'#639cdc',.22,'clip-path="url(#valid)"');
  }else s+='<rect x="40" y="10" width="310" height="283" fill="#ffe5d0" fill-opacity=".62"/>';
  s+=circle(pad[1],pad[2],60,'#00816f',.14);
  s+=circle(x0,z0,2/scale,'#416074',1);
  if(event)s+=`<path d="M${X(event.xyz[0])-10} ${Z(event.xyz[2])}h20m-10 -10v20" stroke="#793fae" stroke-width="3"/>`;
  if(done)s+=circle(d.target[0],d.target[2],3/scale,'#c56200',1);
  el('face').innerHTML=s;
}
function outcome(){
  if(loss)return '관측 중 추적이 끊겼습니다. 손에서 대상을 다시 확인할 때까지 계획을 보류합니다.';
  if(decision)return state[decision.s]+' · 패드 이동 계획을 만들지 않았습니다.';
  if(d.steps[3]!=null)return '접촉 위치와 시각을 확정하지 못해 패드 이동 계획을 만들지 않았습니다.';
  if(d.steps[2]!=null)return '사과가 계속 손 근처에 있어 비행으로 판단하지 않았습니다.';
  if(d.steps[1]!=null)return '손 근처 후보가 충분히 오래 유지되지 않았습니다.';
  return d.frames.some(f=>f.people===1)?'손 근처에 사과 후보가 없어 추적을 시작하지 않았습니다.':
    '사람 한 명을 확인하지 못해 추적을 시작하지 않았습니다.';
}
function guidance(pad){
  if(active===7){
    if(!d.plan.length||!d.target)return outcome();
    const error=Math.hypot(d.target[0]-pad[1],d.target[2]-pad[2]);
    const timing=d.contact==null?'':' 예측 시각 오차는 '+Math.abs(decision.contact-d.contact).toFixed(2)+' ms입니다.';
    return '사과가 패드 중심에서 '+mm(error)+' 떨어진 지점에 도달해 반경 60 mm '+(error<=60?'안':'밖')+'에 있습니다.'+timing;
  }
  if(loss&&t>=loss.t)return outcome();
  switch(active){
    case 0:return '빈 배경과 비교해 머리와 어깨 형태를 찾습니다. 사람 후보가 한 명일 때 손 주변을 확인합니다.';
    case 1:return '손 앞의 곡면을 분리합니다. 한 후보가 100 ms 이상, 6장 이상에서 처음 위치의 30 mm 안에 있어야 합니다.';
    case 2:return '손과 함께 움직이는 동안에는 위치만 추적합니다. 손과 분리되어 패드 쪽으로 접근하면 비행 관측을 시작합니다.';
    case 3:return '손과 분리된 사과가 패드 쪽으로 접근합니다. 100 ms 이상에 걸친 관측 6개 이상으로 비행 궤적을 확인합니다.';
    case 4:return '첫 예측을 검토합니다. 연속 세 번의 예측에서 위치 변화가 12 mm 미만이고 시각 변화가 5 ms 미만이어야 합니다.';
    case 5:{
      const slack=decision.timing[0]-decision.timing[1]-d.reserve;
      if(decision.s==='late')return '접촉 전 이동과 대기에 필요한 시간이 '+ms(-slack)+' 부족해 이 투구를 보류합니다.';
      if(decision.s!=='preview')return outcome();
      return 'TCP 경계와 시간을 확인했습니다. 여유 '+ms(d.reserve)+'를 빼고도 '+ms(slack)+' 남아 모의 경로를 한 번 만듭니다.';
    }
    case 6:return '모의 패드가 목표점에 도착했습니다. 예상 접촉까지 '+ms(decision.contact-d.steps[6])+' 동안 이 위치를 유지합니다.';
  }
}
function adjacent(dir){
  let i=active+dir;
  while(i>=0&&i<labels.length&&d.steps[i]==null)i+=dir;
  return i>=0&&i<labels.length?i:null;
}
function draw(time){
  t=Math.max(0,Math.min(time,end));slider.value=t;
  el('clock').value=ms(t)+' / '+ms(end);
  let i=d.frames.length-1;
  while(i&&d.frames[i].t>t)i--;
  const f=d.frames[i], decided=decision&&t>=decision.t, pad=padAt(t);
  const estimate=decided?decision:(f.timing?f:null);
  const done=t>=end&&d.target;
  camera(i);face(estimate,pad,done);
  let status=state[f.s]||f.s;
  if(decided&&decision.s!=='preview')status=state[decision.s];
  if(decided&&decision.s==='preview'&&f.s==='tracking')
    status=d.steps[6]==null||t<d.steps[6]?'추적 중 · 모의 패드 이동':'추적 중 · 패드 도착';
  if(loss&&t>=loss.t)status='추적 끊김 · 이동 보류';
  let detail=`사람 후보 ${f.people} · ${f.hand?'손 주변':f.apple?'사과 후보 검출':'사과 후보 없음'}`;
  if(estimate)detail=`예측점 (X, Y, Z) = (${estimate.xyz.map(v=>v.toFixed(1)).join(', ')}) mm`;
  if(done&&d.plan.length){
    status='모의 타격면 도달';
    detail='모의 도달점과 패드 중심 거리 '+mm(Math.hypot(d.target[0]-pad[1],d.target[2]-pad[2]));
  }
  el('state').value=status;el('summary').value=detail;
  el('remaining').value=estimate?ms(estimate.timing[0]):'—';
  el('needed').value=estimate?ms(estimate.timing[1]+d.reserve):'—';
  el('distance').value=estimate?mm(Math.hypot(estimate.xyz[0]-d.rest[0],estimate.xyz[2]-d.rest[2])):'—';
  el('reach').value=estimate?mm(estimate.timing[2]):'—';
  active=0;
  d.steps.forEach((at,j)=>{if(at!=null&&at<=t)active=j});
  Array.from(el('steps').children).forEach((b,j)=>b.setAttribute('aria-current',j===active?'step':'false'));
  el('prev').disabled=adjacent(-1)==null;
  el('next').disabled=adjacent(1)==null;
  const hint=guidance(pad);
  if(el('hint').textContent!==hint)el('hint').textContent=hint;
}
function pause(){
  cancelAnimationFrame(raf);raf=0;el('play').textContent=t>=end?'처음부터':'재생';
}
function jump(stamp){
  if(stamp==null)return;
  draw(stamp);pause();
}
function move(dir){
  const index=adjacent(dir);
  if(index!=null)jump(d.steps[index]);
}
el('prev').onclick=()=>move(-1);
el('next').onclick=()=>move(1);
document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target===slider||e.target===select||e.target===el('speed'))return;
  if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight')return;
  e.preventDefault();move(e.key==='ArrowLeft'?-1:1);
});
function tick(now){
  const next=el('single').checked?adjacent(1):null;
  const stop=next==null?end:d.steps[next];
  draw(Math.min(stop,t+(now-previous)*Number(el('speed').value)));previous=now;
  if(t>=stop)pause();else raf=requestAnimationFrame(tick);
}
el('play').onclick=()=>{
  if(raf)return pause();
  if(t>=end)draw(d.steps[0]);
  previous=performance.now();el('play').textContent='일시정지';raf=requestAnimationFrame(tick);
};
slider.oninput=()=>jump(+slider.value);
function marker(id,label,stamp){
  const b=el(id);
  b.hidden=stamp==null;
  if(!b.hidden){b.textContent=label+' '+ms(stamp);b.onclick=()=>jump(stamp)}
}
select.onchange=()=>{
  d=scenes[select.selectedIndex];end=d.end;
  el('depth').setAttribute('href','data:image/png;base64,'+images[d.background]);
  slider.max=end;
  decision=d.frames.find(f=>f.t===d.steps[5]);
  loss=d.frames.find(f=>f.s==='track_lost');
  const side=d.sign>0?'+Y':'−Y';
  const interval=(lo,hi)=>lo==null&&hi==null?'미설정':`${lo??'미설정'} ~ ${hi??'미설정'} mm`;
  el('tableX').textContent=interval(d.tcp.x_min,d.tcp.x_max);
  el('tableY').textContent=interval(d.tcp.y_min,d.tcp.y_max);
  el('tableZ').textContent=d.tcp.z_min==null?'미설정':`Z ≥ ${d.tcp.z_min} mm`;
  el('reserve').textContent=ms(d.reserve);
  el('restXZ').textContent=`(${d.rest[0]}, ${d.rest[2]}) mm`;
  el('axis').textContent=`${side}를 향한 손목 카메라 · 패드 대기점 (${d.rest.join(', ')}) mm · 접촉면 Y = ${d.rest[1]} mm`;
  el('steps').replaceChildren();
  labels.forEach((label,index)=>{
    const b=document.createElement('button'),at=d.steps[index];
    b.innerHTML='<span class="num">STEP '+(index+1)+'</span>'+label+'<span>'+(at==null?'미진행':ms(at))+'</span>';
    b.disabled=at==null;b.onclick=()=>jump(at);el('steps').append(b);
  });
  marker('release','모의 던지기',d.release||null);
  marker('loss','추적 끊김',loss?.t);
  jump(d.steps[0]);
};
for(const scene of scenes)select.add(new Option(scene.name));
select.onchange();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(build(args.results), encoding="utf-8")
