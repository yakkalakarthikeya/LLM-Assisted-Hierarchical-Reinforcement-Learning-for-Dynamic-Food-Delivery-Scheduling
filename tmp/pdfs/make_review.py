from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path.cwd()
DATA = ROOT / "examples/hyderabad_study"
OUT = ROOT / "output/pdf/hyderabad-dispatch-project-review.pdf"
FONT_DIR = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Segoe", str(FONT_DIR/"segoeui.ttf")))
pdfmetrics.registerFont(TTFont("SegoeBold", str(FONT_DIR/"segoeuib.ttf")))
pdfmetrics.registerFontFamily("Segoe", normal="Segoe", bold="SegoeBold")

W, H = A4
M = 42
WIDTH = W - 2*M
NAVY = HexColor("#16263a")
INK = HexColor("#27384c")
MUTED = HexColor("#52657a")
LINE = HexColor("#dce4ea")
TEAL = HexColor("#065f52")
MINT = HexColor("#eaf5f1")
FAINT = HexColor("#f4f7fa")
BLUE = HexColor("#235682")
AMBER = HexColor("#85551a")
MAROON = HexColor("#803c3c")
STATUS = {"Implemented":TEAL,"Benchmarked":BLUE,"Partly addressed":AMBER,"Targets set":BLUE,"Still open":MAROON}
c = Canvas(str(OUT), pagesize=A4)
c.setTitle("Hyderabad Dispatch Lab | Project review and validation")
c.setSubject("Resolution and validation of 15 project concerns")
c.setAuthor("Dispatch Lab")
c.setCreator("Dispatch Lab")
page_number = 0


def rect(x, top, w, h, fill, radius=0):
    c.setFillColor(fill)
    if radius:
        c.roundRect(x, H-top-h, w, h, radius, stroke=0, fill=1)
    else:
        c.rect(x, H-top-h, w, h, stroke=0, fill=1)


def rule(top, color=LINE):
    c.setStrokeColor(color)
    c.setLineWidth(.65)
    c.line(M,H-top,W-M,H-top)


def label(value, x, top, size=10, color=INK, bold=False):
    c.setFont("SegoeBold" if bold else "Segoe", size)
    c.setFillColor(color)
    c.drawString(x,H-top,value)


def para(value, size=10.4, leading=14.5, color=INK, bold=False):
    return Paragraph(value, ParagraphStyle("body", fontName="SegoeBold" if bold else "Segoe",
                                fontSize=size, leading=leading, textColor=color))


def block(value, x, top, width=WIDTH, **style):
    item=para(value,**style)
    _, height=item.wrap(width,800)
    item.drawOn(c,x,H-top-height)
    return top+height


def page(section):
    global page_number
    page_number += 1
    rect(0,0,W,7,TEAL)
    label("DISPATCH LAB   /   HYDERABAD",M,38,9.5,TEAL,True)
    c.setFont("Segoe",9)
    c.setFillColor(MUTED)
    c.drawRightString(W-M,H-38,section)
    rule(49)
    rule(799)
    label("LLM-assisted hierarchical PPO for food delivery dispatch",M,817,8.5,MUTED)
    c.setFont("SegoeBold",8.5)
    c.setFillColor(TEAL)
    c.drawRightString(W-M,H-817,f"{page_number} / 4")


def section(title, lead):
    label(title,M,88,25,NAVY,True)
    return block(lead,M,101,size=10.5,leading=14.8,color=MUTED)+17


def table(headers, rows, widths, top, vpad=9):
    header=[para(escape(h),9.4,12.3,white,True) for h in headers]
    t=Table([header,*rows],colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),NAVY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[white,FAINT]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LINEBELOW",(0,0),(-1,0),.7,NAVY),
        ("LINEBELOW",(0,1),(-1,-1),.55,LINE),
        ("LEFTPADDING",(0,0),(-1,-1),10),
        ("RIGHTPADDING",(0,0),(-1,-1),10),
        ("TOPPADDING",(0,0),(-1,-1),vpad),
        ("BOTTOMPADDING",(0,0),(-1,-1),vpad),
    ]))
    _, height=t.wrap(WIDTH,H)
    assert top+height<785,(page_number,top, height)
    t.drawOn(c,M,H-top-height)
    return top+height


def issues(entries, top):
    rows=[]
    for number, name, status, evidence in entries:
        rows.append([
            para(f'<font color="#065f52">{number:02d}</font>  {escape(name)}',10.1,13.6,NAVY,True),
            para(status,9.1,12.3,STATUS[status],True),
            para(evidence,10.1,13.7),
        ])
    return table(["Original concern","Current status","What changed and what the evidence shows"],
                 rows,[133,84,WIDTH-217],top,8)


def csv_rows(name):
    with (DATA/name).open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


meta=json.loads((DATA/"metadata.json").read_text(encoding="utf-8"))
episodes=csv_rows("episodes.csv")
contrasts=csv_rows("paired_tests.csv")
summary={r["algorithm"]:float(r["mean"]) for r in csv_rows("summary.csv")
         if r["scenario"]=="overall" and r["metric"]=="on_time_all_percent"}
assert len(episodes)==5400 and sum(float(row["invalid_assignments"]) for row in episodes)==0
cold=meta["llm"]["cold_p95_ms"]/1000

page("Executive summary")
label("Project review",M,108,37,NAVY,True)
label("and validation",M,151,37,NAVY,True)
block("How the Hyderabad food delivery simulator addressed the 15 concerns raised in the original review.",
      M,171,width=460,size=13,leading=18,color=MUTED)
for index,(number,caption) in enumerate([
    (f"{len(episodes):,}","Evaluation episodes"),("5","Independent training seeds"),("20","Held-out test seeds")
]):
    gap=9
    width=(WIDTH-2*gap)/3
    x=M+index*(width+gap)
    rect(x,229,width,64,MINT,8)
    label(number,x+13,259,23,TEAL,True)
    label(caption,x+13,278,9.3,INK)

label("Selected benchmark results",M,331,17,NAVY,True)
block("On-time deliveries as a percentage of all orders offered. Higher is better.",M,341,
      size=10.1,leading=14,color=MUTED)
chart=[
    ("matching","Rolling matching",TEAL),("greedy","Greedy",HexColor("#328c7c")),
    ("keyword","Hierarchical PPO with keywords",HexColor("#49789e")),
    ("numeric","Numerical hierarchical PPO",HexColor("#6083a0")),
    ("single","Single PPO with keywords",HexColor("#7790aa")),
    ("llm","Hierarchical PPO with Qwen",HexColor("#806691")),
]
bar_x=M+190
bar_width=WIDTH-256
for i,(key,caption,color) in enumerate(chart):
    y=378+i*29
    label(caption,M,y+10,9.9,NAVY,key=="matching")
    rect(bar_x,y,bar_width,13,FAINT,3)
    rect(bar_x,y,bar_width*summary[key]/100,13,color,3)
    label(f"{summary[key]:.2f}%",bar_x+bar_width+9,y+10,10,INK,True)

label("What changed",M,581,15,NAVY,True)
tail=block("The project added rider limits, explicit success criteria, corrected paired tests and a "
           "genuine language-model comparison. The simulator logged <b>zero invalid assignments</b> "
           "across nine scenarios and ten scheduling variants.",M,591,size=11,leading=16)
label("What the evidence supports",M,tail+25,15,NAVY,True)
block("Rolling matching led the comparison. The two-actor and language-model variants did not meet "
      "their prespecified improvement targets. The results cover simulated Hyderabad operations. "
      "Performance on real delivery operations still needs field validation.",M,tail+35,size=11,leading=16)
c.showPage()

page("Review matrix")
top=section("Architecture and simulation",
            "Concerns 1-8 cover how dispatch choices are made, how agents share reward, and how the simulator enforces constraints.")
rows=[
    (1,"Two-PPO rationale","Benchmarked",
     "One PPO policy uses two conditional actors and a shared critic. Agent 1 scores orders, then Agent 2 scores riders for that order. "
     "The matched single-actor comparison favored the hierarchy by 6.68 percentage points on average. Its interval crossed zero."),
    (2,"Value of the LLM","Benchmarked",
     "Compared numerical, keyword and real Qwen context. Qwen extracted validated features for 32 note bundles. "
     "The LLM policy achieved 37.68% on-time coverage versus 45.12% with keywords. This study found no LLM advantage."),
    (3,"Agent coordination","Implemented",
     "The second actor receives the chosen order and its rider mask. PPO trains both actors using the pair's joint probability and one shared "
     "reward. A feasible but poor choice affects that reward through downstream delay, travel or failure costs."),
    (4,"Reward definition","Implemented",
     "The ledger has explicit weights for open time (1), queue waiting (0.5), lateness (2), late completion (1), distance (0.35), "
     "unserved orders (12), invalid assignments (5) and workload imbalance (0.3). Time and distance use 15-minute and 5-km scales. PPO divides the transition reward by order count."),
    (5,"Text-to-PPO inputs","Implemented",
     "The validated text output supplies numerical values for urgency, delay risk, pickup disruption, exception flag and confidence. "
     "Both actors can use the order features. The explanation text is available for inspection."),
    (6,"LLM call latency","Partly addressed",
     f"Qwen extraction took {cold:.2f} s at p95 on this CPU. The benchmark generated the note features ahead of time and used a strict cache "
     "during dispatch. The optional synchronous API path can still wait on a cache miss."),
    (7,"Simulator design","Implemented",
     "Seeded orders, demand shifts, deadlines, preparation times and rider outages are explicit. The clock advances through events. "
     "Riders move on OpenStreetMap routes, with simulated traffic and modeled food-ready times."),
    (8,"Feasibility constraints","Implemented",
     "The mask checks availability, existing commitments, the pickup route, readiness and the delivery limit. The study applied a 7 km pickup "
     "limit and an 18-trip rider cap to every scheduler. Each rider handles one active trip at a time."),
]
end=issues(rows,top)
block("PPO = proximal policy optimization. The matching and learning methods use the same simulator and study limits.",
      M,end+12,size=9,leading=13,color=MUTED)
c.showPage()

page("Review matrix")
top=section("Testing and real-world readiness",
            "Concerns 9-15 cover failure handling, fair comparisons, success measures and the scope of the evidence.")
rows=[
    (9,"Empty action set","Implemented",
     "When every order-rider pair is masked, the simulator advances to the next event or scheduled recheck. "
     "Expired orders are recorded as unserved. The policy receives a decision only when at least one pair is feasible."),
    (10,"Research gap","Partly addressed",
     "The study protocol reviews prior work on dynamic meal delivery, matching, RL and language-model rider simulation. "
     "It frames a specific question about the value of text extraction for dispatch. A broad novelty claim still needs a fuller review."),
    (11,"Stronger baselines","Implemented",
     "Compared first-come first-served, earliest deadline, fixed urgency, greedy dispatch and rolling matching. "
     "All methods ran on matched conditions with the same feasibility checks. Rolling matching achieved the best on-time coverage."),
    (12,"Statistical validation","Implemented",
     "Replaced the zero-p-value shortcut with paired sign-flip tests and Holm adjustment. Reported 95% intervals that resample "
     "training and test seeds. The study used five independently trained checkpoints per PPO variant and 20 held-out seeds."),
    (13,"Success criteria","Targets set",
     "The primary metric counts on-time deliveries out of all offered orders. The protocol sets minimum gains versus flat PPO, "
     "alternative context and matching, plus service, distance, workload and latency limits. The tested comparisons did not meet those targets."),
    (14,"Reward hacking risk","Partly addressed",
     "Unserved orders count against coverage. The study audits urgent, tight-deadline and long-distance orders separately. "
     "Keyword PPO exceeded the matching limits on all three groups. LLM PPO exceeded the limit for tight-deadline orders."),
    (15,"Real-world generalization","Still open",
     "Held out demand seeds and tested shifted demand and wording. Roads come from OpenStreetMap. Orders, notes, traffic and preparation "
     "are synthetic. Calibrated delivery records and a field trial are needed to establish real-world performance."),
]
end=issues(rows,top)
block("The verification suite also passed 34 Python tests and three frontend tests.",
      M,end+12,size=9,leading=13,color=MUTED)
c.showPage()

page("Benchmark evidence")
top=section("How success was judged",
            "The primary outcome and practical thresholds were set before reading the new study results.")
end=block("<b>Study design.</b> Each PPO checkpoint trained for 2,048 dispatch steps. Each of the five training seeds "
          "was evaluated on the same 20 held-out test seeds across nine simulated demand and disruption scenarios. "
          "Rule-based methods used the same test conditions.",M,top,size=10.5,leading=14.8)
names={
    "hierarchy":"Keyword hierarchy vs. keyword single PPO",
    "keyword_context":"Keyword hierarchy vs. numerical hierarchy",
    "llm_context":"Qwen hierarchy vs. keyword hierarchy",
    "keyword_vs_matching":"Keyword hierarchy vs. rolling matching",
    "llm_vs_matching":"Qwen hierarchy vs. rolling matching",
}
contrast_rows=[]
for row in contrasts:
    gain, lo, hi=[float(row[k]) for k in ("gain_pp","low_pp","high_pp")]
    cells=[names[row["comparison"]],f"{gain:+.2f}",f"{lo:+.2f} to {hi:+.2f}",f'{float(row["margin_pp"]):.0f}',"No"]
    contrast_rows.append([para(item,9.6,13.3,NAVY if i==0 else INK,i==0) for i,item in enumerate(cells)])
end=table(["Primary comparison","Gain (pp)","95% interval","Target (pp)","Met?"],contrast_rows,
          [WIDTH-268,59,102,54,53],end+18,8)
end=block("pp = percentage points. The 95% interval must clear the minimum gain and the Holm-adjusted paired p-value "
          "must be below 0.05. Paired p-values are conditional on the fitted checkpoints. The intervals also account "
          "for variation across training seeds.",M,end+12,size=9.4,leading=13.2,color=MUTED)
label("Operating limits for comparison with matching",M,end+24,14.5,NAVY,True)
end=block("Zero invalid assignments. At most +1 pp unserved overall, +3 pp unserved in any audited difficult-order group, "
          "+5% rider distance per offered order and +0.10 workload imbalance. The average episode p95 decision time "
          "must be at most 100 ms.",M,end+34,size=10.2,leading=14.4)
label("Evidence and reproduction",M,end+24,14.5,NAVY,True)
evidence=[
    ("Study design and related work","docs/research_study.md"),
    ("Success criteria and seed configuration","config/research_study.yaml"),
    ("Recorded comparisons and guardrails","examples/hyderabad_study/report.md and guardrails.csv"),
    ("Run verification and tests","docs/verification.md"),
]
y=end+35
for left,right in evidence:
    y=block(f"<b>{escape(left)}</b> &nbsp; {escape(right)}",M,y,size=9.5,leading=13.6)+4
y=block("In the React dashboard, open <b>Research</b> and select <b>hyderabad_study</b> to review the results and exports.",
        M,y+7,size=9.6,leading=13.6,color=TEAL)
assert y<781,y
c.showPage()
c.save()
print(OUT)
