"""Regenerate Supplementary Figures S2 and S3 from the seed-block intervals."""
from argparse import ArgumentParser
import csv
from io import BytesIO
from pathlib import Path

import pypdfium2
from reportlab.pdfgen.canvas import Canvas


ORANGE = "#BD4A00"
BLUE = "#006EA6"
DARK = "#23272E"
GRID = "#E8EBEF"
ZERO = "#6C727A"
COMPLETION = "completion_fraction"
WORK = "remaining_work_per_arrived_order"
TARDINESS = "horizon_censored_all_order_tardiness"
COST = "cost_per_completed_work_unit"


def pooled(path, groups):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {
            (*[r[field] for field in groups], r["metric"]):
            tuple(float(r[k]) for k in ("mean_effect", "ci_low", "ci_high"))
            for r in csv.DictReader(file) if r["scope"] == "pooled_focal_cells"
        }


def label(canvas, x, y, value, size=13, anchor="center", bold=False):
    canvas.setFillColor(DARK)
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"center": canvas.drawCentredString, "left": canvas.drawString,
     "right": canvas.drawRightString}[anchor](x, y, value)


def line(canvas, x1, y1, x2, y2, color, width=0.9, dash=()):
    canvas.setStrokeColor(color)
    canvas.setLineWidth(width)
    canvas.setDash(list(dash))
    canvas.line(x1, y1, x2, y2)
    canvas.setDash([])


def marker(canvas, x, y, color, square=False):
    canvas.setFillColor(color)
    if square:
        canvas.rect(x-4.1, y-4.1, 8.2, 8.2, stroke=0, fill=1)
    else:
        canvas.circle(x, y, 4.4, stroke=0, fill=1)


def clearance(canvas, estimates):
    levels = ("base", "extended_20pct", "extended_40pct")
    series = (
        ("failure_minus_online", ORANGE, "Failure-triggered minus Online", False),
        ("transfer_minus_online", BLUE, "Transfer-only minus Online", True),
    )
    bottom, top, width = 70, 371, 447
    for left, field, title, ymin, ymax, ticks in (
        (82, COMPLETION, "Completion fraction", -.10, .12, [-.10, -.05, 0, .05, .10]),
        (612, WORK, "Remaining work per arrived order", -.21, .29, [-.20, -.10, 0, .10, .20]),
    ):
        def y(value):
            return bottom+(top-bottom)*(value-ymin)/(ymax-ymin)

        label(canvas, left+width/2, top+14, title, 17, bold=True)
        for value in ticks:
            line(canvas, left, y(value), left+width, y(value),
                 GRID if value else ZERO, dash=() if value else (4, 3))
            line(canvas, left-5, y(value), left, y(value), DARK)
            label(canvas, left-9, y(value)-4, f"{value:.2f}", anchor="right")
        for x1,y1,x2,y2 in ((left,bottom,left,top), (left,bottom,left+width,bottom)):
            line(canvas,x1,y1,x2,y2,DARK)
        x_values = [left+36, left+width/2, left+width-36]
        for x, name in zip(x_values, ("Base", "+20% H", "+40% H")):
            line(canvas, x, bottom-5, x, bottom, DARK)
            label(canvas, x, bottom-22, name)
        label(canvas, left+width/2, bottom-44, "Post-arrival clearance horizon", 14)
        for comparison,color,_,square in series:
            ys = []
            for level in levels:
                mean, low, high = estimates[comparison,level,field]
                ys.append((y(mean),y(low),y(high)))
            for (x1,(m1,_,_)),(x2,(m2,_,_)) in zip(
                zip(x_values,ys),zip(x_values[1:],ys[1:])
            ):
                line(canvas,x1,m1,x2,m2,color,1.8)
            for x,(m,lo,hi) in zip(x_values,ys):
                line(canvas,x,lo,x,hi,color,1.45)
                for end in (lo,hi):
                    line(canvas,x-5,end,x+5,end,color,1.45)
                marker(canvas,x,m,color,square)
    for (x,(_,color,name,square)) in zip((296,628), series):
        line(canvas,x,414,x+24,414,color,1.8)
        marker(canvas,x+12,414,color,square)
        label(canvas,x+31,409,name,14,anchor="left")


def transfer(canvas, estimates):
    conditions = (
        ("activation_delay_0","Delay 0 epochs"), ("activation_delay_3","Delay 3 epochs"),
        ("capacity_80pct","Capacity 80%"), ("capacity_120pct","Capacity 120%"),
        ("activation_cost_50pct","Activation cost 50%"), ("activation_cost_200pct","Activation cost 200%"),
    )
    bottom, top, width = 67, 392, 342
    for left,field,title,xmin,xmax,ticks,decimals in (
        (152,COMPLETION,"Completion fraction",-.020,.016,[-.02,-.01,0,.01],2),
        (531,TARDINESS,"Tardiness (epochs)",-.90,1.10,[-.75,-.50,-.25,0,.25,.50,.75,1.00],2),
        (910,COST,"Cost per completed work unit",-.026,.043,[-.02,-.01,0,.01,.02,.03,.04],2),
    ):
        def x(value):
            return left+width*(value-xmin)/(xmax-xmin)

        label(canvas,left+width/2,top+14,title,17,bold=True)
        for value in ticks:
            line(canvas,x(value),bottom,x(value),top,GRID if value else ZERO,
                 dash=() if value else (4,3))
            line(canvas,x(value),bottom-5,x(value),bottom,DARK)
            label(canvas,x(value),bottom-23,f"{value:.{decimals}f}")
        for x1,y1,x2,y2 in ((left,bottom,left,top), (left,bottom,left+width,bottom)):
            line(canvas,x1,y1,x2,y2,DARK)
        for i,(key,name) in enumerate(conditions):
            y=top-(top-bottom)*(i+.5)/len(conditions)
            if left==152:
                label(canvas,left-9,y-4,name,14,anchor="right")
            line(canvas,left-5,y,left,y,DARK)
            m,lo,hi=map(x,estimates[key,field])
            line(canvas,lo,y,hi,y,DARK,1.55)
            for end in (lo,hi):
                line(canvas,end,y-5,end,y+5,DARK,1.55)
            marker(canvas,m,y,DARK)
        label(canvas,left+width/2,bottom-45,"Stress setting minus baseline",14)


def render(path, size, plot, data):
    with BytesIO() as buffer:
        canvas = Canvas(buffer, pagesize=size)
        plot(canvas,data)
        canvas.save()
        document = pypdfium2.PdfDocument(buffer.getvalue())
        page = document[0]
        bitmap = page.render(scale=3)
        bitmap.to_pil().save(path,dpi=(300,300))
        bitmap.close()
        page.close()
        document.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    render(args.analysis / "figure_s2.png", (1073,435), clearance,
           pooled(args.analysis / "cluster_clearance_intervals.csv", ("comparison","clearance_level")))
    render(args.analysis / "figure_s3.png", (1272,435), transfer,
           pooled(args.analysis / "cluster_transfer_intervals.csv", ("stress_id",)))


if __name__ == "__main__":
    main()
