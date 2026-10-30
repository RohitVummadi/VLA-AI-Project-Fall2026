"""Create equal-scale, meter-labeled trajectory figures and a reasoning gallery."""
import argparse
import html
import io
import json
import os
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling.common import validate_row


def figure(row):
    validate_row(row)
    # Keep Matplotlib's font/cache writes in the run workspace on the cluster.
    os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('HF_HOME', '/tmp'))/'student-a-mpl'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(6, 5), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = [0.] + [p[0] for p in row['trajectory']]
    y = [0.] + [p[1] for p in row['trajectory']]
    ax.plot(x,y,color='#187d92',linewidth=1.6,label='Predicted trajectory')
    ax.scatter(x[1:],y[1:],c=[(i+1)*0.1 for i in range(64)],cmap='viridis',s=10,zorder=3)
    ax.scatter([0],[0],color='#c43b30',marker='x',s=65,zorder=4,label='Ego at t0')
    ax.scatter([x[-1]],[y[-1]],facecolors='none',edgecolors='#202020',s=65,zorder=4,label='6.4 s endpoint')
    ax.set(xlabel='Ego x (forward, m)',ylabel='Ego y (m)',
           title=f"{row['clip_id']}\nSample {row['sample_id']} · future 0.1–6.4 s")
    ax.set_aspect('equal',adjustable='datalim')
    ax.margins(.15)
    ax.grid(True,color='#dddddd',linewidth=.6)
    ax.legend(loc='best',fontsize=8)
    if row['model']=='fixture-only':
        fig.text(.5,.5,'SYNTHETIC TEST FIXTURE',ha='center',va='center',rotation=25,
                 color='red',alpha=.35,fontsize=19)
    return fig


def trajectory_svg(row):
    buf = io.StringIO()
    figure(row).savefig(buf,format='svg',metadata={'Date':None})
    return buf.getvalue()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--count',type=int,choices=[2,3],default=3)
    a = p.parse_args(argv)
    selected,seen = [],set()
    with a.input.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = validate_row(json.loads(line))
            if row['clip_id'] not in seen:
                selected.append(row)
                seen.add(row['clip_id'])
            if len(selected)==a.count:
                break
    if len(selected)!=a.count:
        raise ValueError(f'Need {a.count} distinct clips')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    names = [a.output_dir/f'example_{i+1}.{ext}' for i in range(a.count) for ext in ['svg','png']]
    if any(p.exists() for p in names+[a.output_dir/'examples.html']):
        raise FileExistsError('Example artifacts already exist; use a fresh output directory')
    sections = []
    for index,row in enumerate(selected):
        name = f'example_{index+1}'
        fig = figure(row)
        fig.savefig(a.output_dir/f'{name}.svg',metadata={'Date':None})
        fig.savefig(a.output_dir/f'{name}.png',dpi=180)
        fig.clear()
        sections.append(f'<section><h2>{html.escape(row["clip_id"])}</h2>'
            f'<p>Sample {row["sample_id"]} · {html.escape(row["model"])} · seed {row["seed"]}</p>'
            f'<p>{html.escape(row["reasoning_text"])}</p><img src="{name}.svg" alt="Trajectory in ego-frame meters"/></section>')
    (a.output_dir/'examples.html').write_text('<!doctype html><meta charset="utf-8">'
        '<title>Student A reasoning and trajectories</title>'
        '<style>body{font:16px system-ui;max-width:850px;margin:40px auto;padding:0 20px}p{white-space:pre-wrap}img{max-width:100%}</style>'
        +''.join(sections))

if __name__=='__main__':
    main()
