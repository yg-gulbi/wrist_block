"""Export a self-contained Korean replay of the recorded I1/I2 trials."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def sample(row, names="x_m y_m z_m"):
    return [round(float(row[key]) * 1000, 6) for key in ("stamp_s " + names).split()]


def load(root, case, start, workspace):
    """Pack base coordinates in mm and exposure times in ms for the viewer."""
    run = root / (case + "_7")
    truth = json.loads((run / "input/truth.json").read_text(encoding="utf-8"))
    path = [sample(r) for r in rows(run / "input/truth.csv")]
    flight = case not in ("still", "carry")
    end = path[-1][0]
    if flight:
        # First tangency occurs with the centre one radius in front of the plane.
        end = 1000 * truth["contact_s"]
        x, y, z = [1000 * v for v in truth["target_m"]]
        path.append([end, x + 30, y, z])
    decisions = rows(run / "output/decisions.csv")
    event = next((r for r in decisions if r["state"] == "preview"), None)
    plan = [sample(r) for r in rows(run / "output/plan.csv")] if event else []
    if not event:
        event = next((r for r in decisions if r["state"] in ("late", "outside")), None)
    when = round(1000 * float(event["stamp_s"]), 6) if event else end
    seen = [sample(r) for r in decisions if r["x_m"] and round(float(r["stamp_s"]) * 1000, 6) <= when]
    phases = []
    for row in decisions:
        stamp = round(1000 * float(row["stamp_s"]), 6)
        if stamp > when:
            break
        if not phases or phases[-1][1] != row["state"]:
            phases.append([stamp, row["state"]])
    trial = dict(path=path, seen=seen, when=when, end=end, start=start, plan=plan,
                 flight=flight, release=truth.get("release_s", 0) * 1000, phases=phases)
    if event:
        target = sample(event, "target_x target_y target_z")
        distance = math.dist(target[1:], start[1:])
        if event.get("remaining_s"):
            remaining, travel, reach = [float(event[key])*1000 for key in
                                        ("remaining_s", "travel_s", "reachable_m")]
        else:
            # Older demo logs predate the three timing columns.
            remaining = 1000 * float(event["contact_s"]) - when
            budget = max(0, remaining - workspace["reserve"])
            v, a = workspace["speed"], workspace["accel"] / 1000
            travel = max(1.875 * distance / v, math.sqrt(10 * distance / (math.sqrt(3) * a)))
            reach = min(workspace["limit"], v * budget / 1.875, math.sqrt(3) * a * budget**2 / 10)
        trial.update(target=target, state=event["state"], distance=distance,
                     remaining=remaining, travel=travel, reach=reach)
    return trial


def demo_workspace():
    file = cv2.FileStorage(str(Path(__file__).resolve().parents[1] / "config/demo.yml"),
                           cv2.FILE_STORAGE_READ)
    config = file.getNode("workspace")

    def value(key, default):
        node = config.getNode(key)
        return default if node.empty() else node.real()

    return dict(limit=1000 * value("max_travel_m", .110), reserve=1000 * value("reserve_s", .055),
                speed=value("max_speed_mps", .45), accel=value("max_accel_mps2", 3.0))


def build(root):
    summary = rows(root / "summary.csv")
    start = sample(rows(root / "offset_7/output/plan.csv")[0])
    start[0] = 0
    workspace = demo_workspace()
    trials = {key: load(root, key, start, workspace)
              for key in ("release", "offset", "center", "outside", "late", "still", "carry")
              if (root / (key + "_7")).is_dir()}

    def fraction(test):
        subset = [r for r in summary if r["test"] == test]
        return f"{sum(r['pass'] == 'True' for r in subset)}/{len(subset)}"

    def peak(key):
        return f"{max(float(r[key]) for r in summary if r[key]):.2f}"

    return (PAGE.replace("@TRIALS@", json.dumps(trials, allow_nan=False))
            .replace("@LIMIT@", f"{workspace['limit']:g}").replace("@RESERVE@", f"{workspace['reserve']:g}")
            .replace("@I1@", fraction("I1")).replace("@I2@", fraction("I2"))
            .replace("@POS@", peak("position_error_mm")).replace("@TIME@", peak("time_error_ms")))


PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>손목 카메라로 공 막기 · 모의 재생</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#162f43;font:15px/1.55 system-ui,sans-serif;word-break:keep-all}
main{max-width:1130px;margin:auto;padding:clamp(12px,2.3vw,28px)}header,nav,.legend,.controls,.metrics,.steps,.status{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:clamp(23px,3vw,32px);margin:0;letter-spacing:-.04em}p{margin:5px 0 15px;color:#506778}
button,select{font:inherit;font-weight:600;color:inherit;cursor:pointer;border:1px solid #c5d4dc;border-radius:8px;background:white;padding:8px 14px}
button:hover,select:hover{background:#e0edf1}button[aria-pressed=true],#play{background:#143650;color:white;border-color:#143650}
.card{background:white;border:1px solid #d8e2e8;border-radius:16px;overflow:hidden;margin:16px 0}
nav{gap:5px}nav button{font-size:14px;padding:8px 12px}.plots{display:grid;grid-template-columns:2.05fr 1fr}
section{padding:15px 13px 0;min-width:0}section+section{border-left:1px solid #e0e8ec}h2{margin:0 0 6px 8px;font-size:16px}
small{font-weight:400;color:#547080}svg{display:block;width:100%;overflow:visible;font:14px system-ui,sans-serif;fill:#4d6677}
.legend{padding:5px 18px 11px;font-size:13px;gap:4px 16px}.legend b{font-size:18px}
.status{background:#153449;padding:13px 20px;color:white;justify-content:space-between}
#state{font-size:17px;font-weight:650}#detail{color:#d4e8ef;font-size:14px}
.decision{display:grid;grid-template-columns:repeat(4,1fr);background:#eaf2f7;border-top:1px solid #d8e2e8;padding:11px 0}
.decision div{text-align:center;font-size:13px;color:#37546b}.decision div+div{border-left:1px solid #cedce6}
.decision output{display:block;font-weight:700;color:#12374e;font-size:18px}
.controls{background:#f7fafb;padding:14px 20px 9px;border-top:1px solid #e0e8ec;gap:10px}.controls>*{font-size:14px}
.steps{padding:0 20px 14px;background:#f7fafb;gap:6px}.steps button{font-size:13px;padding:5px 10px}
#seek{flex:1;min-width:130px;accent-color:#007d74;cursor:pointer}output{font-variant-numeric:tabular-nums}#play{min-width:84px}
.metrics{gap:0;background:#153449;color:#fff;border-radius:13px;padding:14px 0}.metrics div{flex:1;text-align:center;font-size:13px;color:#cfe0ea}
strong{display:block;color:white;font-size:21px}footer{font-size:13px;margin:13px 3px;color:#506778}
@media(max-width:740px){.plots{display:block}#side{font-size:22px}section+section{border:0;border-top:1px solid #e0e8ec}
section+section svg{max-width:285px;margin:auto}.legend{gap:3px 10px}.controls{padding:10px}
.decision{grid-template-columns:1fr 1fr;gap:9px 0}.decision div:nth-child(odd){border:0}.decision output{font-size:16px}
.steps{padding:0 10px 10px}.status{gap:3px;padding:10px 14px}.status output{width:100%}
#seek{order:-1;flex-basis:100%}.metrics div{flex:0 0 50%}nav{gap:4px}nav button{padding:7px}.metrics{row-gap:12px}}
</style>
<main><header><h1>손목 카메라로 공 막기</h1><small>+X 기준 합성 시험 · 구동 명령 없음</small></header>
<p>공이 패드 쪽으로 날아오는지 확인한 뒤, 도착 전에 패드 중심을 옮길 수 있을 때만 이동을 계획합니다.</p>
<nav aria-label="실험 선택"><button data-case="release">정지 후 던지기</button>
<button data-case="offset">옆으로 오는 공</button><button data-case="center">정면</button>
<button data-case="outside">범위 밖</button><button data-case="late">시간 부족</button>
<button data-case="still">정지한 공</button><button data-case="carry">등속으로 옮긴 공</button></nav>
<div class="card">
<div class="status"><output id="state"></output><output id="detail"></output></div>
<div class="plots">
<section><h2>옆에서 본 공의 궤적 <small>베이스 X · Z (mm)</small></h2><svg id="side" viewBox="0 0 716 332" role="img" aria-label="공의 이동과 타격면"></svg></section>
<section><h2>패드 작업영역 <small>대기점 기준 ΔY · ΔZ (mm)</small></h2><svg id="face" viewBox="0 0 340 332" role="img" aria-label="패드 중심의 이동 한계와 예측점"></svg></section>
</div><div class="legend"><span><b style="color:#cf6100">●</b> 모의 공</span><span><b style="color:#5076b1">•</b> 관측점</span>
<span><b style="color:#007d74">◯</b> 패드 반경 60 mm</span><span><b style="color:#8436ab">┄ ＋</b> 예상 궤적과 예측점</span><span>◆ 면 도달점</span>
<span><b style="color:#647b8b">┄</b> 이동 한계 @LIMIT@ mm</span><span><b style="color:#6299da">●</b> 판단 시점에 도달 가능한 범위</span></div>
<div class="decision">
<div>판단할 때 남은 시간<output id="remaining"></output></div>
<div>이동 시간 + 여유 @RESERVE@ ms<output id="needed"></output></div>
<div>예측점까지 이동 거리<output id="distance"></output></div>
<div>시간 내 이동 가능 반경<output id="reach"></output></div></div>
<div class="controls"><button id="play">재생</button><select id="speed" aria-label="재생 속도">
<option value=".1">0.1배</option><option value=".2" selected>0.2배</option><option value="1">1배</option></select>
<input type="range" id="seek" min="0" step="any" aria-label="경과 시간"><output id="clock"></output></div>
<div class="steps" id="steps" role="group" aria-label="주요 시점으로 이동"></div></div>
<div class="metrics"><div>이동 시험 통과<strong>@I1@</strong></div><div>보류 시험 통과<strong>@I2@</strong></div>
<div>최대 접촉점 오차<strong>@POS@ mm</strong></div><div>최대 시간 오차<strong>@TIME@ ms</strong></div></div>
<footer>합성 깊이 영상 90 Hz · 패드 계획 100 Hz · 패드 반지름 60 mm · 재생은 시드 7, 통계는 전체 시험 기준입니다.
패드는 베이스 +X 방향을 향합니다. 던진 시각은 합성 장면의 설정값이며 사람과 손은 모델링하지 않았습니다.
보라색 점선은 판단할 때 관측한 공과 예상 접촉 시점의 공을 중력 궤적으로 이은 선입니다.
비행 장면의 마지막 영상 이후에는 중력으로 공의 위치를 보간했습니다.
실제 카메라 지연, 로봇의 이동 가능 여부, 충돌 후 반동은 검증하지 않았습니다.</footer></main>
<script>
const trials=@TRIALS@, el=id=>document.getElementById(id), seek=el('seek');
let d, t, raf, previous;
function sample(points,time,gravity=false){
  const i=points.findIndex(p=>p[0]>=time);
  if(i<1)return i===0?points[0]:points[points.length-1];
  const a=points[i-1],b=points[i],f=(time-a[0])/(b[0]-a[0]);
  const c=a.map((v,k)=>v+(b[k]-v)*f);
  if(gravity)c[3]+=.004905*(time-a[0])*(b[0]-time);
  return c;
}
const circle=(x,y,r,attrs)=>`<circle cx="${x}" cy="${y}" r="${r}" ${attrs}/>`;
function grid(x,y,xt,yt,right){
  let s='<g stroke="#dce6ea" fill="none">';
  for(const v of xt)s+=`<path d="M${x(v)} 18V293"/>`;
  for(const v of yt)s+=`<path d="M44 ${y(v)}H${right}"/>`;
  return s+'</g>'+xt.map(v=>`<text x="${x(v)}" y="317" text-anchor="middle">${v}</text>`).join('')+
    yt.map(v=>`<text x="37" y="${y(v)+5}" text-anchor="end">${v}</text>`).join('');
}
const labels={
  waiting_motion:'접근 대기', observing:'공의 움직임 관측 중', confirming:'예측점과 시각 확인 중',
  non_ballistic:'자유비행 조건 미충족', outside_view:'관측 영역 밖', no_ball:'공 탐색 중',
  uncertain:'예측 불확실', no_intercept:'접촉 경로 없음', ambiguous:'공 후보가 여러 개'
};
const mm=v=>v.toFixed(v<1?2:1)+' mm', ms=v=>v.toFixed(1)+' ms';
function describe(p,pad,decided,done){
  const state=el('state'),detail=el('detail');
  const phase=d.phases.filter(a=>a[0]<=t).at(-1)[1];
  el('remaining').value=decided?ms(d.remaining):'—';
  el('needed').value=decided?ms(d.travel+@RESERVE@):'—';
  el('distance').value=decided?mm(d.distance):'—';
  el('reach').value=decided?mm(d.reach):'—';
  if(!decided){
    const first=d.seen.length&&t===d.seen[0][0];
    state.value=first?'공 후보 첫 검출':labels[phase]||'관측 중';
    if(d.release&&t<=d.release)detail.value=t===d.release?'모의 공이 출발합니다':'정지 중 · 던지기 전';
    else if(phase==='non_ballistic')detail.value='중력 궤적과 맞지 않아 이동을 보류합니다';
    else if(!d.flight)detail.value='이동 계획 없음';
    else detail.value='공의 접근 방향과 중력 궤적을 확인합니다';
  }else if(!d.plan.length){
    state.value=d.state==='outside'?'이동 보류 · 범위 초과':'이동 보류 · 시간 부족';
    detail.value=d.state==='outside'?'예측점이 패드 중심의 이동 한계를 벗어납니다':
      '접촉까지 '+ms(d.travel+@RESERVE@-d.remaining)+' 부족합니다';
  }else if(done){
    state.value='모의 접촉';
    detail.value='공의 접촉점과 패드 중심 거리 '+mm(Math.hypot(p[2]-pad[2],p[3]-pad[3]));
  }else{
    const arrival=d.plan[0][0]+d.travel;
    state.value=t<=d.when?'이동 계획 확정':t<arrival?'패드 이동 중':'패드 도착 · 접촉 대기';
    detail.value=`패드 중심 목표 (X, Y, Z) = (${d.target.slice(1).map(v=>v.toFixed(1)).join(', ')}) mm`;
  }
}
function draw(time){
  t=Math.min(d.end,Math.max(0,time));seek.value=t;
  el('clock').value=Math.round(t)+' / '+Math.round(d.end)+' ms';
  const done=t>=d.end, decided=d.target&&t>=d.when, ready=decided&&d.plan.length;
  const p=sample(d.path,t,d.flight&&t>d.release), pad=ready?sample(d.plan,t):d.start;
  const X=v=>112+(v-d.start[1])*.33, Z=v=>282-(v-240)*.33;
  let side=grid(X,Z,[d.start[1],1000,1500,2000],[300,500,700,900],700);
  const trail=d.path.filter(a=>a[0]<t).concat([p]).map(a=>X(a[1])+','+Z(a[3])).join(' ');
  side+=`<path d="M112 18V293" stroke="#27857e" stroke-dasharray="5 5"/><text x="123" y="28">타격면</text>
    <polyline points="${trail}" stroke="#d77a27" fill="none" stroke-width="2.5"/>
    <path d="M112 ${Z(pad[3])-19.8}v39.6" stroke="#007d74" stroke-width="6"/>`;
  if(decided&&d.seen.length){
    // A quadratic Bézier reproduces the gravity arc between the two centres.
    const last=d.seen.at(-1), x=X(last[1]), z=Z(last[3]), endX=X(d.target[1]+30);
    const controlZ=Z((last[3]+d.target[3])/2+.0024525*d.remaining**2);
    side+=`<path d="M${x} ${z}Q${(x+endX)/2} ${controlZ} ${endX} ${Z(d.target[3])}"
        stroke="#8436ab" stroke-width="2" stroke-dasharray="6 5" fill="none"/>`;
  }
  for(const a of d.seen)if(a[0]<=t)side+=circle(X(a[1]),Z(a[3]),3,'fill="#5076b1"');
  el('side').innerHTML=side+circle(X(p[1]),Z(p[3]),9.9,'fill="#e57b1a" stroke="#934104" stroke-width="1.5"');
  const wide=d.state==='outside',scale=wide ? 0.57 : 1.04, Y=v=>(wide?109:184)+v*scale,H=v=>156-v*scale;
  const ticks=wide?[-100,0,100,200,300]:[-100,-50,0,50,100];
  let face=grid(Y,H,ticks,wide?[-200,-100,0,100,200]:ticks,322);
  const y=a=>Y(a[2]-d.start[2]),z=a=>H(a[3]-d.start[3]);
  if(decided)face+=circle(Y(0),H(0),d.reach*scale,'fill="#73acf2" fill-opacity=".24" stroke="#417dcc" stroke-width="1.5"');
  face+=circle(Y(0),H(0),@LIMIT@*scale,'fill="none" stroke="#60798b" stroke-width="2" stroke-dasharray="5 4"');
  face+=circle(Y(0),H(0),3,'fill="#466179"');
  face+=circle(y(pad),z(pad),60*scale,'fill="#10a699" fill-opacity=".14" stroke="#007d74" stroke-width="3"');
  if(decided)face+=`<path d="M${y(d.target)-10} ${z(d.target)}h20m-10 -10v20" stroke="#8436ab" stroke-width="3"/>`;
  if(done&&d.flight)face+=`<path d="M${y(p)} ${z(p)-5}l5 5 -5 5 -5 -5Z" fill="#142f43"/>`;
  el('face').innerHTML=face;
  describe(p,pad,decided,done);
}
function pause(){cancelAnimationFrame(raf);raf=0;el('play').textContent='재생'}
function tick(now){
  draw(t+(now-previous)*Number(el('speed').value));previous=now;
  if(t>=d.end)pause();else raf=requestAnimationFrame(tick);
}
el('play').onclick=()=>{
  if(raf)return pause();
  if(t>=d.end)draw(0);
  previous=performance.now();el('play').textContent='일시정지';raf=requestAnimationFrame(tick);
};
seek.oninput=()=>{pause();draw(+seek.value)};
function step(label,stamp){
  const button=document.createElement('button');
  button.textContent=label+' '+Math.round(stamp)+' ms';
  button.onclick=()=>{pause();draw(stamp)};
  el('steps').append(button);
}
const buttons=Array.from(document.querySelectorAll('[data-case]')).filter(button=>{
  if(trials[button.dataset.case])return true;
  button.remove();return false;
});
for(const button of buttons)button.onclick=()=>{
  pause();d=trials[button.dataset.case];seek.max=d.end;
  for(const b of buttons)b.setAttribute('aria-pressed',String(b===button));
  el('steps').replaceChildren();
  if(d.seen.length)step('첫 검출',d.seen[0][0]);
  if(d.release){
    step('던지기',d.release);
    const approach=d.phases.find(a=>a[0]>d.release&&a[1]==='observing');
    if(approach)step('접근 관측',approach[0]);
  }
  const held=!d.flight&&d.phases.find(a=>a[1]==='non_ballistic');
  if(held)step('자유비행 검사',held[0]);
  if(d.target)step('판단 시점',d.when);
  if(d.plan.length)step('패드 도착',d.plan[0][0]+d.travel);
  step(d.flight?'면 도달':'관측 끝',d.end);
  draw(held?held[0]:d.when);
};
buttons[0].click();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(build(args.results), encoding="utf-8")
