"""Build report-sized figures from frozen test JSON and render Report.md.

Requires the project Python environment, Pandoc and XeLaTeX. It never trains,
selects or scores a model. PDF figures are public; PNG previews/TeX stay in data/.
"""
import json
from pathlib import Path
import re
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'data/report_build'
FIGURES = ROOT / 'results/figures'
COLORS = ['#14698A', '#B65122', '#586671', '#76488C']
MARKERS = ['o', 's', '^', 'D']
LINESTYLES = ['-', '--', ':', '-.']
BUDGET_TICKS = [0.1, 0.5, 1, 2]


def read(name):
    return json.loads((ROOT / 'results/tables' / (name + '.json')).read_text())


def budget(metric, fraction=.01):
    return next(r for r in metric['budgets'] if r['review_fraction'] == fraction)


def finish(fig, name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.spines[['left', 'bottom']].set_color('#68737D')
    fig.tight_layout(pad=.95, w_pad=1.8)
    fig.savefig(FIGURES / (name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(BUILD / (name + '.png'), dpi=300)
    plt.close(fig)


def study_pipeline():
    """Summarize how each dataset informs a review decision."""
    fig, ax = plt.subplots(figsize=(6.6, 1.55))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    cards = [
        ('01 / ULB', 'Set capacity', 'Which ranking fits\nour review budget?', COLORS[0]),
        ('02 / HANDBOOK', 'Test added data', 'Do history and feedback\nimprove the list?', '#007364'),
        ('03 / CARD + MOBILE', 'Audit and retest', 'What gets missed?\nDoes the choice transfer?', COLORS[3]),
    ]
    for i, (label, title, question, color) in enumerate(cards):
        x = .012 + i * .332
        ax.add_patch(FancyBboxPatch((x, .13), .292, .72,
                     boxstyle='round,pad=.006,rounding_size=.021',
                     facecolor='#F4F7FA', edgecolor='#D4DEE6', linewidth=.85))
        ax.text(x + .021, .70, label, color=color, fontsize=8, weight='bold', va='center')
        ax.text(x + .021, .53, title, fontsize=10.5, weight='bold', va='center')
        ax.text(x + .021, .32, question, fontsize=8.2, va='center', linespacing=1.24)
        if i < 2:
            ax.annotate('', xy=(x + .325, .51), xytext=(x + .304, .51),
                        arrowprops={'arrowstyle': '->', 'color': '#546A7C', 'lw': 1.15})
    fig.subplots_adjust(left=.005,right=.995,bottom=.015,top=.98)
    finish(fig,'report_pipeline')


def mechanism_coverage():
    """Show shortlist detection and offline rule coverage on a common scale."""
    data=[row for row in read('handbook_d_test')['mechanisms'] if row['frauds']]
    labels = {1: 'High amount', 2: 'Compromised terminal', 3: 'Leaked credentials'}
    methods = (('LR', COLORS[0]), ('IF', COLORS[1]), ('Rules', '#007364'))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.85), sharey=True)
    for ax, row in zip(axes, data, strict=True):
        total = row['frauds']
        counts = (row['models']['classifier']['TP'], row['models']['IF']['TP'], row['rule_covered_frauds'])
        for y, (count, (_, color)) in enumerate(zip(counts, methods, strict=True)):
            ax.barh(y, 100, height=.40, color='#E5EBEF')
            ax.barh(y, 100*count/total, height=.40, color=color)
            ax.text(108, y, f'{count}/{total}', va='center', fontsize=7.7, color='#253442')
        ax.set_title(labels[row['scenario']], fontsize=8.4, loc='left')
        ax.set(xlim=(0, 149), xticks=[0, 50, 100], ylim=(2.62, -.62))
        ax.set_yticks(range(3), [name for name, _ in methods])
        ax.tick_params(axis='y', length=0)
        ax.grid(visible=False)
        ax.spines[['left', 'bottom']].set_visible(False)
        ax.grid(axis='x', visible=True)
    fig.supxlabel('Fraud detected or flagged (%)', fontsize=8.6, y=.035)
    finish(fig, 'report_mechanisms')


def paysim_tradeoff():
    """Show the observed non-dominated methods using AP, value and detections."""
    report=read('review_policy_comparison')['paysim']['test']
    hashes=[('gaussian_nb','Gaussian NB'),('weighted_lr','Weighted LR'),
            ('amount','Amount'),('fixed_if','IF256'),('random_forest','Random forest')]
    points=[]
    for key,label in hashes:
        r=report[key]
        points.append((label,r['AP'],100*r['fraud_amount_coverage'],r['frauds_found']))
    frontier=sorted((p for p in points if not any(
        all(a>=b for a,b in zip(q[1:],p[1:],strict=True)) and q[1:]!=p[1:] for q in points
    )),key=lambda p:p[1])
    fig,ax=plt.subplots(figsize=(6.6,2.35))
    ax.plot([p[1] for p in frontier],[p[2] for p in frontier],ls='--',color='#68737D',lw=1,
            label='Non-dominated methods')
    offsets=[(7,3),(-4,-13),(-4,12),(5,12),(5,-13)]
    for i,(label,ap,value,tp) in enumerate(points):
        on_frontier=any(label==p[0] for p in frontier)
        ax.scatter(ap,value,s=tp*1.05, marker=('o' if on_frontier else 's'), color=COLORS[0] if on_frontier else '#586671',
                   edgecolor='white',linewidth=.8,zorder=3)
        dx,dy=offsets[i]
        ax.annotate(f'{label} · {tp}',(ap,value),xytext=(dx,dy),
                    textcoords='offset points',ha='right' if dx<0 else 'left',
                    fontsize=7.9,color='#253442',va='center')
    ax.set(xlim=(.026,.115),ylim=(0,100),xlabel='Average precision (AP)',
           ylabel='Fraud amount covered (%)')
    ax.legend(loc='lower right')
    finish(fig,'report_paysim_tradeoff')


def cross_dataset_budget():
    """Compare fixed rankings at the same three budgets on both simulators."""
    report = read('review_policy_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.42))
    panels = (
        ('handbook', 'a  Handbook', [('lr_transaction_only', 'Current-payment LR', COLORS[0], 'o', '-'),
          ('lr_both_history', 'Customer + terminal LR', COLORS[1], 's', '--')]),
        ('paysim', 'b  PaySim', [('random_forest', 'Random forest', COLORS[3], 'D', '-'),
          ('fixed_if', 'IF256', COLORS[0], 'o', '--'), ('amount', 'Amount', COLORS[2], '^', ':'),
          ('weighted_lr', 'Weighted LR', COLORS[1], 's', '-.')]),
    )
    fractions = ('0.005', '0.01', '0.02')
    for ax, (dataset, title, methods) in zip(axes, panels, strict=True):
        for key, label, color, marker, line in methods:
            points = [report[dataset]['budget_sweep'][fraction][key]['frauds_found'] for fraction in fractions]
            ax.plot([.5, 1, 2], points, marker=marker, linestyle=line, color=color,
                    label=label, markerfacecolor='white' if key == 'random_forest' else color, zorder=3)
        ax.set_title(title, loc='left')
        ax.set(xlabel='Review budget (%)', ylabel='Frauds detected', xticks=[.5, 1, 2], xlim=(.42, 2.08))
        ax.set_ylim((270, 375) if dataset == 'handbook' else (0, 165))
        ax.legend(loc='lower right', fontsize=7.2)
    finish(fig, 'report_cross_budget')


def figures():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 10,
        'axes.titleweight': 'bold',
        'legend.fontsize': 8,
        'legend.frameon': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'grid.color': '#DCE2E8',
        'grid.linewidth': .55,
        'axes.labelcolor': '#18232C',
        'text.color': '#18232C',
        'xtick.color': '#34414A',
        'ytick.color': '#34414A',
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'lines.linewidth': 1.65,
        'lines.markersize': 4.4,
        'pdf.fonttype': 42,
        'savefig.facecolor': 'white',
    })
    u, b, c, h = (read(n) for n in ['ulb_test', 'b_extensions_test', 'c_extensions_test', 'handbook_test'])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    for i, (name, label) in enumerate([('logistic_regression_class_weight', 'Weighted LR'),
                                       ('if_sample4096', 'IF4096'), ('km_base_raw', 'Centroid distance'),
                                       ('random_forest_original', 'Random forest')]):
        values = u['metrics'][name]['budgets']
        for ax, key in zip(axes, ['recall_at_k', 'precision_at_k']):
            ax.plot([r['review_fraction']*100 for r in values], [r[key]*100 for r in values],
                    marker=MARKERS[i], linestyle=LINESTYLES[i], color=COLORS[i], label=label,
                    markerfacecolor='white' if i in (2,3) else COLORS[i],
                    markersize=6 if i in (2,3) else 4.4)
            ax.set(xlabel='Review budget (%)', ylabel=key.split('_')[0].title()+' (%)', ylim=(0,100))
    for ax, title in zip(axes, ['a  Fraud recall', 'b  Review precision']):
        ax.set_title(title, loc='left')
        ax.set_xticks(BUDGET_TICKS, ['0.1', '0.5', '1', '2'])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 2.06)
    axes[0].legend(loc='lower right', ncol=2, fontsize=6.5)
    inset = axes[1].inset_axes([.42, .43, .54, .47])
    for name, i in [('if_sample4096', 1), ('km_base_raw', 2)]:
        values = u['metrics'][name]['budgets']
        inset.plot([row['review_fraction']*100 for row in values],
                   [row['precision_at_k']*100 for row in values],
                   marker=MARKERS[i], linestyle=LINESTYLES[i], color=COLORS[i],
                   markerfacecolor='white' if i==2 else COLORS[i], markersize=4)
    inset.set(xlim=(0, 2.06), ylim=(0, 12), xticks=[.5, 1, 2], yticks=[0, 6, 12])
    inset.set_title('Anomaly baselines (%)', fontsize=7)
    inset.tick_params(labelsize=6, pad=1)
    finish(fig, 'report_budget')

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    fractions = b['E03']['fractions']
    for i, (key, label) in enumerate([('AP','AP'), ('recall','Recall at 1%')]):
        values = [[r['metrics']['AP'] if key=='AP' else budget(r['metrics'])['recall_at_k']
                   for r in b['E03']['conditions'] if r['fraction']==f] for f in fractions]
        values = [np.asarray(v)*100 for v in values]
        x = np.array(fractions)*100
        axes[0].plot(x, [np.mean(v) for v in values], marker=MARKERS[i], linestyle=LINESTYLES[i], color=COLORS[i], label=label)
        axes[0].fill_between(x, [min(v) for v in values], [max(v) for v in values], color=COLORS[i], alpha=.12)
    axes[0].axhline(b['E03']['IF_reference']['metrics']['AP']*100, color=COLORS[2], ls=':', label='Fixed IF256 AP')
    axes[0].set(xlabel='Labeled training rows (%)', ylabel='Test metric (%)', ylim=(0,100));axes[0].legend(loc='lower right')
    rows=sorted(b['E05']['importances'], key=lambda r:-r['mean'])[:8][::-1]
    axes[1].barh([r['feature'] for r in rows], [r['mean'] for r in rows], xerr=[r['std'] for r in rows], color=COLORS[0], capsize=2)
    axes[1].set(xlabel='AP decrease after shuffling')
    axes[0].set_title('a  Label availability', loc='left')
    axes[0].set_xticks([5, 10, 25, 50, 100])
    axes[0].set_xlim(0, 105)
    for label, alignment in zip(axes[0].get_xticklabels()[:2], ['right', 'left']):
        label.set_horizontalalignment(alignment)
    axes[1].set_title('b  Feature importance', loc='left')
    axes[1].grid(axis='y', visible=False)
    axes[1].grid(axis='x', visible=True)
    axes[1].axvline(0, color='#68737D', lw=.7)
    finish(fig, 'report_supervision')

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    names=['logistic_regression_class_weight','if_sample4096','km_base_raw','amount_descending']
    labels=['LR','IF4096','Centroid','Amount'];x=np.arange(4)
    axes[0].bar(x-.17,[budget(c['metrics'][n])['recall_at_k']*100 for n in names], .34,label='Fraud count',color=COLORS[0])
    axes[0].bar(x+.17,[budget(c['metrics'][n])['amount_coverage']*100 for n in names],.34,label='Fraud amount',color=COLORS[1],hatch='//',edgecolor='white',linewidth=.5)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Coverage at 1% (%)',ylim=(0,100));axes[0].legend()
    lr_budgets = u['metrics']['logistic_regression_class_weight']['budgets']
    for i,ratio in enumerate((20,50,100)):
        x_values=[r['review_fraction']*100 for r in lr_budgets]
        losses=[r['FP']+ratio*r['FN'] for r in lr_budgets]
        ax=axes[1]
        ax.plot(x_values,losses,marker=MARKERS[i],linestyle=LINESTYLES[i],color=COLORS[i],
                label=f'r = {ratio}')
        low=min(range(len(losses)),key=losses.__getitem__)
        ax.scatter(x_values[low],losses[low],marker='*',s=92,color=COLORS[i],
                   edgecolor='white',linewidth=.55,zorder=4)
    axes[1].set(xlabel='Review budget (%)',ylabel='Hypothetical loss')
    axes[1].legend(loc='upper center',ncol=3,fontsize=7)
    axes[0].set_title('a  Count and value', loc='left')
    axes[1].set_title('b  Loss by review budget', loc='left')
    axes[1].set_xticks(BUDGET_TICKS, ['0.1', '0.5', '1', '2'])
    axes[1].set_xlim(0, 2.06)
    axes[1].set_ylim(top=2750)
    finish(fig,'report_amount')

    fig,axes=plt.subplots(1,2,figsize=(6.6,2.65));views=['transaction_only','customer_history','terminal_history','both_history','both_history_graph'];x=np.arange(5)
    for i,family in enumerate(['lr','if']):
        for ax,key in zip(axes,['AP','recall']):
            vals=[h['metrics'][family+'_'+v]['AP'] if key=='AP' else budget(h['metrics'][family+'_'+v])['recall_at_k'] for v in views]
            if key=='recall':
                vals=np.asarray(vals)*100
            ax.bar(x+(i-.5)*.36,vals,.36,color=COLORS[i],label=family.upper(), hatch='//' if i else None, edgecolor='white', linewidth=.5)
            ax.set(xticks=x,xticklabels=['Current','Customer','Terminal','Both','+Relation'],ylabel='AP' if key=='AP' else 'Recall at 1% (%)',ylim=(0,.35 if key=='AP' else 35))
            ax.tick_params(axis='x',rotation=0, labelsize=7)
    axes[0].set_title('a  Overall ranking', loc='left')
    axes[1].set_title('b  Recall at fixed capacity', loc='left')
    axes[0].legend(loc='upper right', ncol=2)
    finish(fig,'report_context')

    fig,axes=plt.subplots(1,2,figsize=(6.6,2.65));rates=h['history_missing']['rates']
    for i,name in enumerate(['lr_both_history','if_both_history']):
        for ax,key in zip(axes,['AP','recall']):
            values=[[r['metrics'][name]['AP'] if key=='AP' else budget(r['metrics'][name])['recall_at_k'] for r in h['history_missing']['records'] if r['missing_fraction']==rate] for rate in rates]
            if key=='recall':
                values=np.asarray(values)*100
            x=np.array(rates)*100;ax.plot(x,[np.mean(v) for v in values],marker=MARKERS[i], linestyle=LINESTYLES[i],color=COLORS[i],label=['LR','IF'][i])
            ax.fill_between(x,[min(v) for v in values],[max(v) for v in values],color=COLORS[i],alpha=.14)
            ax.set(xlabel='History events omitted (%)',ylabel='AP' if key=='AP' else 'Recall at 1% (%)',ylim=(0,.30 if key=='AP' else 30))
    for ax, title in zip(axes, ['a  Overall ranking', 'b  Recall at fixed capacity']):
        ax.set_title(title, loc='left')
        ax.set_xticks([0, 10, 30])
        ax.set_xlim(-1, 31)
    axes[0].legend(loc='upper right')
    finish(fig,'report_stress')

    study_pipeline()
    mechanism_coverage()
    paysim_tradeoff()
    cross_dataset_budget()


def audit_tables():
    """Check every numerical report table against canonical experiment outputs."""
    tables = {}
    current = None
    for line in (ROOT / 'report/Report.md').read_text().splitlines():
        if not line.startswith('|'):
            current = None
            continue
        cells = [v.strip() for v in line.strip('|').split('|')]
        if all(re.fullmatch(r':?-+:?', v) for v in cells):
            continue
        if current is None:
            current = tuple(cells)
            tables[current] = []
        else:
            tables[current].append(cells)
    checked = []

    def check(name, expected, second_header=None):
        expected = [[str(v) for v in row] for row in expected]
        def normalized(rows):
            return [[v.replace(',', '') if re.fullmatch(r'\d{1,3}(?:,\d{3})+', v) else v
                     for v in row] for row in rows]
        expected = normalized(expected)
        matches = [normalized(rows) for header, rows in tables.items()
                   if header[0] == name and
                   (second_header is None or header[1] == second_header)]
        if expected not in matches:
            raise ValueError('Report numerical table differs from source: ' + name)
        checked.append(name if second_header is None else name + ' / ' + second_header)

    u, e, h, d, p = (read(n) for n in [
        'ulb_test', 'c_extensions_test', 'handbook_test', 'handbook_d_test', 'paysim_test'])
    if any(v['phase'] != 'test' for v in [u, e, h, d, p]):
        raise ValueError('Report figures/tables require formal test results')
    freeze = read('group_freeze')
    rows = []
    questions = {
        'ULB': 'How should we rank transactions and set review capacity?',
        'Handbook': 'Which histories and feedback help, and what gets missed?',
        'PaySim': 'Does the ranking change in mobile payments?',
    }
    for key, label in [('ulb', 'ULB'), ('handbook', 'Handbook'), ('paysim', 'PaySim')]:
        parts = freeze['data'][key]['partitions']
        test = parts['test']
        slots = (test['rows'] + 99) // 100
        splits = [f"{parts[n]['rows']:,} / {parts[n]['frauds']:,}" for n in ['train', 'validation', 'test']]
        rows.append([label, *splits, f"{slots:,} ({test['frauds']/test['rows']:.2%})", questions[label]])
    check('Dataset', rows)
    model_names = [('logistic_regression_original','LR'),('decision_tree_original','Decision tree'),
                   ('gaussian_nb_original','Gaussian NB'),('random_forest_original','Random forest'),
                   ('logistic_regression_class_weight','Weighted LR (selected)'),
                   ('logistic_regression_random_undersample','Undersampled LR'),
                   ('km_base_raw','Centroid distance'),('if_sample4096','IF4096 (selected)')]
    rows = []
    for name, label in model_names:
        m = u['metrics'][name]; q = budget(m)
        rows.append([label, f"{m['AP']:.4f}", q['TP'], q['FP'],
                     f"{q['recall_at_k']*100:.2f}", f"{q['precision_at_k']*100:.2f}"])
    check('Method', rows)
    rows=[]
    for scheme,label in [('paired_rows','Paired rows (500)'),('paired_time_blocks','Time blocks (200)')]:
        z=e['uncertainty']['schemes'][scheme]['differences']['logistic_regression_class_weight minus if_sample4096']
        rows.append([label,f"{z['AP']['point']:.4f}",f"[{z['AP']['lower']:.4f}, {z['AP']['upper']:.4f}]",
                     f"{z['recall']['point']*100:.2f}",f"[{z['recall']['lower']*100:.2f}, {z['recall']['upper']*100:.2f}]"])
    check('Resampling',rows)
    rows=[]
    for v,label in zip(['transaction_only','customer_history','terminal_history','both_history','both_history_graph'],
                       ['Current transaction','+ Customer history','+ Terminal history','+ Both histories','Both + relations']):
        l,r=h['metrics']['lr_'+v],h['metrics']['if_'+v]
        rows.append([label,f"{l['AP']:.4f}",budget(l)['TP'],f"{r['AP']:.4f}",budget(r)['TP']])
    check('Input view',rows)
    rows=[]
    for name,label in [('rolling_static','Static'),('rolling_weekly_delay_0d','Weekly, 0 days'),
                       ('rolling_weekly_delay_1d','Weekly, 1 day'),('rolling_weekly_delay_7d','Weekly, 7 days')]:
        m=h['metrics'][name];q=budget(m)
        rows.append([label,f"{m['AP']:.4f}",q['TP'],f"{q['recall_at_k']*100:.2f}"])
    check('History LR snapshot',rows)
    mechanisms = {1: 'High amount', 2: 'Terminal compromise', 3: 'Leaked credentials'}
    check('Fraud mechanism',[[mechanisms[int(r['scenario'])],r['frauds'],r['models']['classifier']['TP'],r['models']['IF']['TP'],r['rule_covered_frauds']]
                            for r in d['mechanisms'] if r['frauds']])
    rows=[]
    for name,label in [('amount','Amount'),('weighted_lr','Weighted LR'),('fixed_if','IF256')]:
        m=p['metrics'][name];q=budget(m)
        rows.append([label,f"{m['AP']:.4f}",q['TP'],f"{q['precision_at_k']*100:.2f}",f"{q['recall_at_k']*100:.2f}"])
    extra = read('review_policy_comparison')['paysim']['test']
    for name, label in [('random_forest', 'Random forest'), ('gaussian_nb', 'Gaussian NB')]:
        result = extra[name]
        tp = result['frauds_found']
        rows.insert(-1, [label, f"{result['AP']:.4f}", tp,
                         f"{100*tp/result['reviews']:.2f}",
                         f"{100*tp/(tp+result['frauds_missed']):.2f}"])
    check('PaySim method', rows)
    supplement = read('review_supplement')
    def span(records, field):
        values = [record[field] for record in records]
        low, high = min(values), max(values)
        return str(low) if low == high else f'{low}–{high}'

    feedback = supplement['review_feedback']['runs']
    rows = []
    for policy, label in [('static', 'Static ranking'), ('top_risk', 'Risk-only updates'),
                          ('random', 'Risk + random'), ('uncertainty', 'Risk + uncertainty')]:
        records = [run['test_totals'] for run in feedback if run['policy'] == policy]
        rows.append([label, records[0]['reviews'], span(records, 'policy_found'),
                     span(records, 'ranking_found')])
    check('Feedback policy', rows)
    groups = supplement['probabilistic_groups']['groups']
    fields = ('rows', 'frauds', 'reviews', 'found')
    check('GMM group', [[f'Component {i}', *[groups[f'component_{i}'][field]
                                             for field in fields]] for i in range(1, 4)])
    methods = supplement['context_anomaly']['methods']
    check('Ranking', [[label, methods[name]['reviews'], methods[name]['found'], f"{methods[name]['AP']:.4f}"]
                      for name, label in [('amount', 'Absolute amount'),
                                          ('customer_ratio', 'Customer-relative amount')]])
    sweep_keys = (
        ('handbook', 'Handbook', [('lr_transaction_only', 'Current-payment LR'),
         ('lr_customer_history', 'Customer LR'), ('lr_terminal_history', 'Terminal LR'),
         ('lr_both_history', 'Customer + terminal LR')]),
        ('paysim', 'PaySim', [('weighted_lr', 'Weighted LR'), ('amount', 'Amount'),
         ('random_forest', 'Random forest'), ('fixed_if', 'IF256')]),
    )
    policy = read('review_policy_comparison')
    rows = []
    for dataset, label, methods in sweep_keys:
        for key, method in methods:
            values = [policy[dataset]['budget_sweep'][f][key] for f in ('0.005', '0.01', '0.02')]
            rows.append([f'{label} · {method}', *[
                f"{r['frauds_found']} / {100*r['fraud_amount_coverage']:.1f}" for r in values]])
    check('Budget comparison', rows)
    return checked


def main():
    BUILD.mkdir(parents=True,exist_ok=True);FIGURES.mkdir(parents=True,exist_ok=True)
    checked_tables = audit_tables()
    figures()
    for executable in ['pandoc','xelatex']:
        if shutil.which(executable) is None:raise RuntimeError('Install '+executable+' to build the PDF')
    tex=BUILD/'Report.tex'
    subprocess.run(['pandoc',str(ROOT/'report/Report.md'),'--standalone','--resource-path='+str(ROOT/'report')+':'+str(ROOT),'-o',str(tex)],check=True,cwd=ROOT)
    for _ in range(2):
        subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(BUILD),str(tex)],check=True,cwd=ROOT/'report',stdout=subprocess.DEVNULL)
    aux=(BUILD/'Report.aux').read_text();match=re.search(r'\\newlabel\{maintextend\}\{\{[^}]*\}\{(\d+)\}',aux)
    if match is None:raise RuntimeError('Missing main-text pagination label')
    pages=int(match.group(1))
    if not 6<=pages<=10:raise RuntimeError(f'Main text has {pages} pages; required 6-10')
    shutil.copyfile(BUILD/'Report.pdf',ROOT/'report/Report.pdf')
    print(json.dumps({'output':'report/Report.pdf','main_text_pages':pages,'source':'report/Report.md','model_training_or_scoring':False,'numeric_tables_checked':len(checked_tables)}))


if __name__=='__main__':main()
