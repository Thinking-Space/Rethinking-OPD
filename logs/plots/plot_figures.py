"""Replot the arXiv v3 panels supported by the OPD single-table archive."""
from __future__ import annotations

import argparse
import ast
import csv
from functools import cache
import math
from pathlib import Path, PurePosixPath
from statistics import mean
import zipfile

HERE = Path(__file__).resolve().parent
CURRENT_DATA = 'logs'
F11_SOURCE = HERE / 'notebook_source' / 'cell25_F11_draw_6_1_response_summary.py'
FIGURES = {2: 'Thinking-pattern compatibility', 5: 'Reverse distillation',
           6: 'Successful vs. failing OPD',
           8: 'Cold-start distillation', 9: 'Teacher-aligned prompt template',
           11: 'Response length and teacher continuation (notebook plotting inputs)',
           12: 'Training dynamics by maximum response length',
           13: 'Student entropy by output position', 16: 'Top-k training dynamics',
           17: 'Thinking-pattern compatibility: benchmark breakdown',
           19: 'Auxiliary optimization diagnostics',
           20: 'Cross-model comparison with a 7B student',
           21: 'Cold-start distillation: overlap probability mass',
           22: 'Prompt template: benchmark breakdown',
           23: 'Teacher entropy by output position'}
BENCHMARKS = ('AIME 2024', 'AIME 2025', 'AMC 2023')
ACC = tuple(f'val-core/{b}/acc/mean@16' for b in ('AIME24', 'AIME25', 'AMC23'))
OVER = 'val-topk/overlap_ratio'
ADV = 'val-topk/adv_intersection'
EA, ET = 'actor/entropy', 'teacher/entropy'
GAP = 'val-topk/entropy_gap'
GRAD = 'actor/grad_norm'
AVG = 'paper/mean_accuracy_three_benchmarks'
F09_PRE = 'F07_F09_F22/'

# Display constants read from the dashed lines and axes in arXiv:2604.13016v3
# Fig. 22. They reproduce the published graphic, not an independent evaluation.
# Benchmark: (JustRL-1.5B teacher accuracy, published y-axis limits, major ticks)
F22_TEACHER_REFERENCE = {
    'AIME 2024': (0.5416, (0.247600, 0.573100), (0.30, 0.36, 0.42, 0.48, 0.54)),
    'AIME 2025': (0.3687, (0.207756, 0.385944), (0.21, 0.24, 0.27, 0.30, 0.33, 0.36)),
    'AMC 2023':  (0.8230, (0.603704, 0.846496), (0.65, 0.70, 0.75, 0.80)),
}
PAIR = ('#4C1D95', '#F28E2B')
PROMPT = ('#3f5873', '#e08c47')
COLD = ('#4C1D95', '#F28E2B')
CROSS = ('#003f75', '#a6192e')
DYNAMICS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#7B2D8E', '#D4A017')

THINKING = (('Qwen3-4B-Base-GRPO', 'pskn0w11xe69d8kinxfrs'),
            ('Qwen3-4B (Non-thinking)', 'u3ce5tq0gtlhf6r0fdivj'))
REVERSE = (('R1-Distill-1.5B as teacher', 'ga537g0ixaouih5m98i8l'),
           ('R1-Distill-7B as teacher', 'qpyj61fx9fkcojzsilaid'))
SFT = (('Qwen3-1.7B-SFT (SFT + OPD)', 'paper-qwen-sft-cold-start'),
       ('Qwen3-1.7B-Base (OPD only)', 'fogqiot3ult14mb5h0oe2'))
TEMPLATE = (('Original DAPO template', 'paper-justrl-dapo-student-topk'),
            ('Teacher-aligned template', 'paper-justrl-teacher-template'))
LENGTHS = (('0.5K', 'xaoq77zowqfgnrl0qm4zv'), ('1K', 'hp8w4gu1c9145yfsun5fi'),
           ('3K', 'ujxtkrjcdf4icca2pupmf'), ('7K', 'j84wabhuopr14m0i8m0a1'),
           ('10K', 'e4gd8j9emzd18j93ul059'), ('15K', 'tbkb5iqmjtf7qx82irgdv'))
TOPK = (('Top-1', 'jnexh2839e3xqxr9wjaqb'), ('Top-4', 'n03ekna9gbfcmrusxx86g'),
        ('Top-16', 'j84wabhuopr14m0i8m0a1'), ('Top-64', '4f4mgde15pwpnt50wsedy'))
CROSSRUN = (('Skywork-OR1-Math-7B as teacher', 'paper-skywork-7b-student'),
            ('R1-Distill-14B as teacher', 'o4jmv1yqieq683xfcs2ra'))

class Data:
    """Read the same files from an extracted directory or an intact ZIP."""
    def __init__(self, target: Path):
        self.target = target.resolve()
        self.zf = None
        self.prefix = ''
        if self.target.is_file() and zipfile.is_zipfile(self.target):
            self.zf = zipfile.ZipFile(self.target)
            candidates = [s for s in self.zf.namelist() if PurePosixPath(s).name == 'runs.csv']
            if len(candidates) != 1:
                self.zf.close()
                raise ValueError(f'{self.target}: expected exactly one runs.csv')
            self.prefix = candidates[0][:-len('runs.csv')]
        elif not self.target.is_dir():
            raise FileNotFoundError(self.target)
        try:
            entries = csv.DictReader(self.read('runs.csv').splitlines())
            self.index = {r['run_id']: r['metrics_file'] for r in entries}
        except BaseException:
            self.close()
            raise
    def close(self):
        if self.zf is not None:
            self.zf.close()
    def read(self, rel: str):
        pp = PurePosixPath(rel)
        if pp.is_absolute() or '..' in pp.parts or any(':' in p or chr(92) in p for p in pp.parts):
            raise ValueError(f'Invalid relative input path: {rel!r}')
        if self.zf is not None:
            raw = self.zf.read(self.prefix+str(pp))
        else:
            p = (self.target / Path(*pp.parts)).resolve()
            if not p.is_relative_to(self.target):
                raise ValueError(f'Input path outside archive: {rel!r}')
            raw = p.read_bytes()
        try:
            return raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            if pp != PurePosixPath('runs.csv'):
                raise
            return raw.decode('gb18030')

    @cache
    def run(self, run_id):
        if run_id not in self.index:
            raise ValueError(f'{run_id} is not in runs.csv; use the latest single-table archive.')
        table = csv.DictReader(self.read(self.index[run_id]).splitlines())
        if 'step' not in (table.fieldnames or ()):
            raise ValueError(f'No step field in {run_id}')
        data = {}
        for row in table:
            step = int(row.pop('step'))
            if step in data:
                raise ValueError(f'{run_id}: duplicate step {step}')
            data[step] = {k: float(v) for k,v in row.items() if v}
        return data

def read_series(data, run, metric, max_step, min_step=0, expected_positive=None):
    records = data.run(run)
    def value(row):
        if isinstance(metric, tuple):
            op, *keys = metric
            if op == 'mean' and AVG in row:
                return row[AVG]
            if any(k not in row for k in keys):
                return None
            if op == 'mean':
                return mean(row[k] for k in keys)
            if op == 'gap':
                return abs(row[keys[0]] - row[keys[1]])
            raise ValueError(f'Unknown metric op {op}')
        return row.get(metric)
    pairs = [(s, v) for s,row in sorted(records.items()) if min_step <= s <= max_step
             and (v := value(row)) is not None and math.isfinite(v)]
    if not pairs:
        raise ValueError(f'{run}: no data for {metric!r} in step {min_step}–{max_step}')
    if expected_positive is not None and sum(s>0 for s,_ in pairs) != expected_positive:
        raise ValueError(f'{run}: incomplete data for {metric!r}; expected {expected_positive} nonzero steps')
    return list(zip(*pairs))

def panels(plt, fig_id, shape):
    nrows,ncols = shape
    fig, axs = plt.subplots(nrows, ncols, squeeze=False, figsize=(4.15*ncols, 3.0*nrows+.75))
    fig.subplots_adjust(left=.11 if ncols==2 else .075, right=.98, top=.76 if nrows==1 else .82,
                        bottom=.20 if nrows==1 else .12, wspace=.35, hspace=.48)
    fig.suptitle(f'Figure {fig_id} | {FIGURES[fig_id]}', y=.982, fontsize=13, fontweight='bold')
    return fig,list(axs.flat)

def panel_lines(plt,data,fig_id,shape,groups,colors,items,max_step,min_step=0):
    # items: (title, one metric per group, use evaluation markers, expected positive point count)
    fig, axes = panels(plt,fig_id,shape)
    for ax,(title,metrics,markers,expected) in zip(axes,items,strict=True):
        for i,((label,rid),metric) in enumerate(zip(groups,metrics,strict=True)):
            xx,yy = read_series(data,rid,metric,max_step,min_step,expected)
            ax.plot(xx,yy,label=label,color=colors[i],lw=1.65,
                    marker='o' if markers else None,ms=3.7,mfc='white',mew=.9)
        if markers:
            from matplotlib.ticker import PercentFormatter
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlim=(0,max_step), xlabel='Training step', title=title)
        ax.grid(axis='y',ls='--',lw=.65,color='#cbd5e1',alpha=.8)
        ax.set_axisbelow(True)
    if fig_id == 22:
        for ax, benchmark in zip(axes, BENCHMARKS, strict=True):
            reference, limits, ticks = F22_TEACHER_REFERENCE[benchmark]
            ax.axhline(reference, color='black', linestyle='--', linewidth=1.25,
                       label='JustRL-1.5B Teacher Accuracy')
            ax.set_yticks(ticks)
            ax.set_ylim(*limits)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),frameon=False,
               ncols=min(6,len(handles)),fontsize=8.2)
    return fig

def acc_items(prefix=('', ''),expected=10):
    return [(title+' (avg@16)', [p+k for p in prefix],True,expected)
            for title,k in zip(BENCHMARKS,ACC)]

def dynamic_items(groups,max_step):
    return [(title,[m]*len(groups),False,max_step) for title,m in
            (('Overlap ratio',OVER),('Student entropy',EA),('Gradient norm',GRAD))]

def figure(plt,data,fig_id):
    if fig_id==2:
        yield panel_lines(plt,data,fig_id,(1,2),THINKING,PAIR,
             [('Mean validation accuracy', [('mean',*ACC)]*2,True,10),
              ('Overlap ratio',[OVER]*2,False,200)],200)
    elif fig_id==5:
        yield panel_lines(plt,data,fig_id,(1,3),REVERSE,PAIR,acc_items(expected=31),620)
    elif fig_id==6:
        yield success_failure_dynamics(plt,data)
    elif fig_id in (8,20):
        groups,colors=(SFT,COLD) if fig_id==8 else (CROSSRUN,CROSS)
        gap=[GAP,('gap',EA,ET)] if fig_id==8 else [('gap',EA,ET)]*2
        items=acc_items()+[('Overlap ratio',[OVER]*2,False,200),
                           ('Overlap-token advantage',[ADV]*2,False,200),
                           ('Absolute entropy gap',gap,False,200)]
        yield panel_lines(plt,data,fig_id,(2,3),groups,colors,items,200)
    elif fig_id==9:
        yield panel_lines(plt,data,fig_id,(1,2),TEMPLATE,PROMPT,
             [('Mean validation accuracy',[('mean',*(F09_PRE+k for k in ACC)),('mean',*ACC)],True,10),
              ('Overlap ratio',[F09_PRE+OVER,'opd/overlap_ratio'],False,200)],200)
    elif fig_id==11:
        yield response_summary(plt)
    elif fig_id==12:
        yield panel_lines(plt,data,fig_id,(1,3),LENGTHS,DYNAMICS,dynamic_items(LENGTHS,260),260,1)
    elif fig_id in (13,23):
        yield entropy_heatmap(plt,data,fig_id)
    elif fig_id==16:
        yield panel_lines(plt,data,fig_id,(1,3),TOPK,DYNAMICS[:4],dynamic_items(TOPK,260),260,1)
    elif fig_id==17:
        yield panel_lines(plt,data,fig_id,(1,3),THINKING,PAIR,acc_items(),200)
    elif fig_id==19:
        yield auxiliary_dynamics(plt, data)
    elif fig_id==21:
        yield panel_lines(plt,data,fig_id,(1,2),SFT,COLD,
             [('Student overlap mass',['val-topk/student_p_sum_intersection']*2,False,200),
              ('Teacher overlap mass',['val-topk/teacher_p_sum_intersection']*2,False,200)],200)
    elif fig_id==22:
        yield panel_lines(plt,data,fig_id,(1,3),TEMPLATE,PROMPT,acc_items((F09_PRE,'')),200)
    else:
        raise ValueError(fig_id)


def success_failure_dynamics(plt, data):
    """F06: consolidated teacher-group tables, never positional CSV indices."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    teachers = (
        ('JustRL-1.5B as Teacher', 'paper-justrl-1.5b-dapo-teacher', '#003f75',
         (.5416, .3687, .8230)),
        ('R1-Distill-7B as Teacher', 'paper-r1-7b-dapo-teacher', '#a6192e',
         (.5520, .4083, .8375)),
    )
    # Step-0 student scores and the six teacher scores above are archived
    # plotting constants, not measurements taken from the training tables.
    baseline = (.2791, .2250, .6272)
    # Reproduce the display scales of the v3 vector artwork.
    limits = ((.26597496, .58937502), (.20927251, .43445780), (.61668497, .86652136),
              (.70607179, .93344184), (-.006146344, .000027094), (-.00541831, .12920359))
    ticks = ((.30, .36, .42, .48, .54), (.24, .28, .32, .36, .40),
             (.65, .70, .75, .80, .85), (.72, .76, .80, .84, .88, .92),
             (-.006, -.0045, -.003, -.0015, 0), (0, .025, .05, .075, .10, .125))
    metrics = (*('F06/'+k for k in ACC), OVER, ADV, 'F06/abs_entropy_gap')
    titles = (*(b+' (avg@16)' for b in BENCHMARKS), 'Overlap ratio',
              'Overlap-token advantage', 'Absolute entropy gap')
    fig, axes = panels(plt, 6, (2,3))
    for j,(ax,metric,title,ys,yt) in enumerate(zip(axes,metrics,titles,limits,ticks,strict=True)):
        for label,rid,color,refs in teachers:
            x,y = read_series(data, rid, metric, 200, min_step=1,
                              expected_positive=10 if j<3 else 200)
            if j < 3:
                x,y = (0,*x), (baseline[j],*y)
            ax.plot(x,y,color=color,label=label,lw=1.65,
                    marker='o' if j<3 else None,ms=3.7,mfc='white',mew=.9)
            if j < 3:
                ax.axhline(refs[j],color=color,ls='--',lw=1.15,alpha=.9,label='_nolegend_')
        if j < 3:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(title=title,xlabel='Training step',xlim=(0,200),xticks=range(0,201,20))
        ax.set_yticks(yt)
        ax.set_ylim(*ys)
        ax.grid(axis='y',ls='--',lw=.65,color='#cbd5e1',alpha=.8)
        ax.set_axisbelow(True)
    handles,labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0],[0],color='black',ls='--',lw=1.15))
    labels.append('Teacher Accuracy')
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),
               frameon=False,ncols=3,fontsize=8.2)
    return fig


def auxiliary_dynamics(plt, data):
    """Plot the three diagnostic panels of Figure 19."""
    teachers = (
        ('JustRL-1.5B as Teacher', 'paper-justrl-1.5b-dapo-teacher', '#003f75'),
        ('R1-Distill-7B as Teacher', 'paper-r1-7b-dapo-teacher', '#a6192e'),
    )
    panel_specs = (
        ('PG Loss', 'actor/pg_loss', [.004,.008,.012,.016,.020]),
        ('Grad Norm', GRAD, [0,.4,.8,1.2,1.6,2.0]),
        ('|Adv| Token Prob Diff', 'val-extrema/min_adv_probability_difference',
         [.02,.04,.06,.08,.10,.12]),
    )
    with plt.rc_context({'font.family':'DejaVu Serif', 'axes.spines.top':True,
                         'axes.spines.right':True, 'axes.linewidth':.65}):
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
        fig.subplots_adjust(left=.057, right=.985, bottom=.16, top=.74, wspace=.27)
        for ax, (title, metric, yticks) in zip(axes, panel_specs, strict=True):
            for label, run_id, color in teachers:
                x, y = read_series(data, run_id, metric,
                                   max_step=200, min_step=1, expected_positive=200)
                ax.plot(x, y, label=label, color=color, linewidth=1.55)
            ax.set(xlim=(0,200), xticks=range(0,201,20), yticks=yticks,
                   title=title, xlabel='Training Step')
            ax.title.set_fontsize(13)
            ax.xaxis.label.set_fontsize(11)
            ax.grid(True, color='#ced2d5', linestyle='--', linewidth=.5, alpha=.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.98),
                   ncols=2, frameon=True, prop={'family':'DejaVu Serif','size':11,'weight':'bold'})
    return fig

def response_summary(plt):
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    wanted = {'BENCHMARKS','RESPONSE_LENGTHS','RESPONSE_VALUES','LENGTH_COLORS',
              'TRUNCATION_LABELS','IMPROVEMENTS','CONTINUATION_COLOR'}
    # Extract constants from the archived cell; do not execute its notebook code.
    literal = {}
    for a in ast.parse(F11_SOURCE.read_text(encoding='utf-8')).body:
        if isinstance(a,ast.Assign) and len(a.targets)==1 and isinstance(a.targets[0],ast.Name):
            name=a.targets[0].id
            if name in wanted:
                literal[name] = ast.literal_eval(a.value)
    if set(literal)!=wanted:
        raise ValueError('F11 archived notebook cell is missing plotting constants.')
    fig,(a,b)=panels(plt,11,(1,2))
    names=literal['BENCHMARKS']
    centers=np.arange(len(names))*1.32
    for i,(label,c,dx) in enumerate(zip(literal['RESPONSE_LENGTHS'],literal['LENGTH_COLORS'],
                                        np.linspace(-.34,.34,len(literal['RESPONSE_LENGTHS'])),strict=True)):
        heights=[literal['RESPONSE_VALUES'][name][i] for name in names]
        a.bar(centers+dx,heights,width=.115,color=c,label=label)
    a.set(ylim=(.18,.86),title='(a) Accuracy vs. response length',xlim=(-.56,centers[-1]+.56))
    a.set_xticks(centers,names)
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    x=np.arange(len(literal['TRUNCATION_LABELS']))
    bars=b.bar(x,literal['IMPROVEMENTS'],width=.38,color=literal['CONTINUATION_COLOR'])
    b.bar_label(bars,labels=[f'+{v:.2%}' for v in literal['IMPROVEMENTS']],padding=3,fontsize=8)
    b.set_xticks(x,literal['TRUNCATION_LABELS'])
    b.set(title='(b) Gain from teacher continuation',xlabel='Student prefix truncation length',ylim=(0,.42))
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for ax in (a,b):
        ax.grid(axis='y',lw=.65,color='#d4dce6');ax.set_axisbelow(True)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),
               frameon=False,ncols=6,fontsize=8.2)
    return fig

def entropy_heatmap(plt,data,fig_id):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    steps=list(range(180,251,10))
    bins,width=32,480
    col='avg_entropy' if fig_id==13 else 'avg_teacher_entropy'
    matr=[]
    for s in steps:
        r=csv.DictReader(data.read(f'figures/F{fig_id:02d}/position_entropy/step_{s}.csv').splitlines())
        weight=np.zeros(bins)
        sums=np.zeros(bins)
        for q in r:
            pos=int(q['position']); count=int(q['count']); value=float(q[col])
            if not 0<=pos<bins*width:
                raise ValueError(f'F{fig_id} step {s}: unexpected position {pos}')
            if count>0 and math.isfinite(value):
                j=pos//width
                weight[j]+=count;sums[j]+=count*value
        if not weight.any():
            raise ValueError(f'F{fig_id} step {s}: no entropy data')
        matr.append(np.divide(sums,weight,out=np.full(bins,np.nan),where=weight>0))
    m=np.asarray(matr)
    vmin,vmax=np.nanpercentile(m,[5,99])
    if not vmax>vmin: vmax=vmin+1e-9
    cm=LinearSegmentedColormap.from_list('entropy_heat',
         ['#e8eef6','#bfd3ea','#7fa8d5','#3f87d8','#f3a11f','#f57f2a','#e74c45'])
    cm.set_bad('#d5d9e1')
    fig,ax=plt.subplots(figsize=(10.3,3.75),layout='constrained')
    im=ax.imshow(m,aspect='auto',interpolation='nearest',cmap=cm,vmin=vmin,vmax=vmax)
    ax.set_xticks(np.arange(0,15001,3000)/width-.5,[f'{x}K' for x in range(0,16,3)])
    ax.set_yticks(np.arange(len(steps)),[f'Step {s}' for s in steps])
    ax.set(title=f'Figure {fig_id} | {FIGURES[fig_id]}',xlabel='Output position')
    cb=fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.47,aspect=34,pad=.13)
    cb.set_label('Mean entropy (count weighted)',fontsize=8)
    return fig

def pick(tokens, parser):
    nums = [q.strip().lower() for t in tokens for q in t.split(',') if q.strip()]
    if nums == ['all']:
        return list(FIGURES)
    if not nums:
        parser.error('--figs needs at least one figure number')
    out=[]
    for q in nums:
        try: x=int(q.removeprefix('f'))
        except ValueError: parser.error(f'Invalid figure number: {q}')
        if x not in FIGURES:
            parser.error(f'F{x:02} is not supported by this script; use --list')
        if x not in out: out.append(x)
    return out

def default_data():
    for parent in (HERE.parent,Path.cwd()):
        for name in (CURRENT_DATA,CURRENT_DATA+'.zip','github-logs'):
            p=parent/name
            if p.is_file() or (p/'runs.csv').is_file(): return p
        if (parent/'runs.csv').is_file(): return parent
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--logs',type=Path,help='input archive directory or ZIP')
    p.add_argument('--out',type=Path,default=Path('rendered-plots'),help='separate output directory (default: ./rendered-plots)')
    p.add_argument('--figs',nargs='+',default=['all'],metavar='FIG',help='all, or e.g. 5 11 16 / F05,F11,F16')
    p.add_argument('--formats',nargs='+',choices=['pdf','png','svg'],default=['pdf'])
    p.add_argument('--list',action='store_true',help='show supported figures without loading Matplotlib')
    args=p.parse_args()
    if args.list:
        for fid,title in FIGURES.items(): print(f'F{fid:02} {title}')
        return
    selected=pick(args.figs,p)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':9,'axes.titlesize':10,
                         'axes.titleweight':'bold','xtick.labelsize':8,'ytick.labelsize':8,
                         'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False})
    data=None
    target=args.logs if args.logs is not None else default_data()
    if any(f!=11 for f in selected):
        if target is None: p.error('Supply --logs with the current single-table archive directory or ZIP.')
        data=Data(target)
    try:
        output=args.out.resolve()
        if data is not None and data.target.is_dir() and output.is_relative_to(data.target):
            p.error('Choose --out outside the input archive.')
        output.mkdir(parents=True,exist_ok=True)
        for f in selected:
            for fig in figure(plt,data,f):
                try:
                    for fmt in dict.fromkeys(args.formats):
                        path=output/f'F{f:02d}.{fmt}'
                        fig.savefig(path,dpi=200)
                        print(f'F{f:02d}: {path}')
                finally:
                    plt.close(fig)
    finally:
        if data is not None: data.close()

if __name__=='__main__':
    main()
