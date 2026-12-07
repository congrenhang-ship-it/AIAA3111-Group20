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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'data/report_build'
FIGURES = ROOT / 'results/figures'
COLORS = ['#0072B2', '#D55E00', '#555555', '#7B3294']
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
    fig.tight_layout(pad=.65, w_pad=1.55)
    fig.savefig(FIGURES / (name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(BUILD / (name + '.png'), dpi=300)
    plt.close(fig)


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
    axes[1].set(xlabel='Test AP decrease after permutation')
    axes[0].set_title('a  Label availability', loc='left')
    axes[0].set_xticks([5, 10, 25, 50, 100])
    axes[0].set_xlim(0, 105)
    for label, alignment in zip(axes[0].get_xticklabels()[:2], ['right', 'left']):
        label.set_horizontalalignment(alignment)
    axes[1].set_title('b  Permutation importance', loc='left')
    axes[1].grid(axis='y', visible=False)
    axes[1].grid(axis='x', visible=True)
    axes[1].axvline(0, color='#68737D', lw=.7)
    finish(fig, 'report_supervision')

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    names=['logistic_regression_class_weight','if_sample4096','km_base_raw','amount_descending']
    labels=['LR','IF4096','Centroid\ndistance','Amount'];x=np.arange(4)
    axes[0].bar(x-.17,[budget(c['metrics'][n])['recall_at_k']*100 for n in names], .34,label='Fraud count',color=COLORS[0])
    axes[0].bar(x+.17,[budget(c['metrics'][n])['amount_coverage']*100 for n in names],.34,label='Fraud amount',color=COLORS[1],hatch='//',edgecolor='white',linewidth=.5)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Coverage at 1% (%)',ylim=(0,100));axes[0].legend()
    for i,n in enumerate(names[:2]):
        rows=[r for r in c['cost_sensitivity'] if r['method']==n and r['c_FN']==50]
        axes[1].plot([r['review_fraction']*100 for r in rows],[r['hypothetical_loss'] for r in rows],marker=MARKERS[i], linestyle=LINESTYLES[i],color=COLORS[i],label=['LR','IF4096'][i])
    axes[1].set(xlabel='Review budget (%)',ylabel='Hypothetical loss');axes[1].legend()
    axes[0].set_title('a  Count vs. amount coverage', loc='left')
    axes[1].set_title('b  Loss at 50:1 FN:FP cost', loc='left')
    axes[1].set_xticks(BUDGET_TICKS, ['0.1', '0.5', '1', '2'])
    axes[1].set_xlim(0, 2.06)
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
    axes[1].set_title('b  Fixed review capacity', loc='left')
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
    for ax, title in zip(axes, ['a  Overall ranking', 'b  Fixed review capacity']):
        ax.set_title(title, loc='left')
        ax.set_xticks([0, 10, 30])
        ax.set_xlim(-1, 31)
    axes[0].legend(loc='upper right')
    finish(fig,'report_stress')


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

    u, c, b, e, h, d, p = (read(n) for n in [
        'ulb_test', 'c_test', 'b_extensions_test', 'c_extensions_test',
        'handbook_test', 'handbook_d_test', 'paysim_test'])
    if any(v['phase'] != 'test' for v in [u, c, b, e, h, d, p]):
        raise ValueError('Report figures/tables require formal test results')
    freeze = read('group_freeze')
    rows = []
    for key, label in [('ulb','ULB, cleaned'),('handbook','Handbook'),('paysim','PaySim sample')]:
        parts = freeze['data'][key]['partitions']
        rows.append([label, *[f"{parts[n]['rows']:,} / {parts[n]['frauds']:,}" for n in ['train','validation','test']]])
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
    rows = []
    for lr, iff in zip(c['groups']['logistic_regression_class_weight']['groups'],
                       c['groups']['if_sample4096']['groups']):
        a, z = lr['global_budget_allocation'][2], iff['global_budget_allocation'][2]
        rows.append([lr['cluster_id'],lr['within_group']['n_samples'],lr['within_group']['n_positive'],
                     f"{a['reviewed_in_group']} / {a['frauds_detected_in_group']}",
                     f"{z['reviewed_in_group']} / {z['frauds_detected_in_group']}"])
    check('Cluster',rows)
    rows=[]
    for f in b['E03']['fractions']:
        ms=[r['metrics'] for r in b['E03']['conditions'] if r['fraction']==f]
        aps=[r['AP'] for r in ms];tps=[budget(r)['TP'] for r in ms]
        rows.append([f'{100*f:g}%',f'{np.mean(aps):.4f}',f'{min(aps):.4f}–{max(aps):.4f}',f'{min(tps)}–{max(tps)}'])
    check('Labels visible',rows)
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
    check('Budget', [
        [f"{100*r['budget']:g}%", r['reviews'], r['found'], r['normal_reviews'],
         f"{100*r['amount_coverage']:.2f}",
         '—' if i == 0 else f"+{r['extra_frauds']} / +{r['extra_normal_reviews']}"]
        for i, r in enumerate(supplement['ulb_workload'])
    ])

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
    sequence = supplement['sequence']['results']
    rows = []
    for name, label in [('history', 'Existing histories'),
                        ('unordered', 'History + count'),
                        ('ordered', 'History + order')]:
        result = sequence[name]
        rows.append([label, result['reviews'], result['found'], f"{result['AP']:.4f}"])
    check('History features', rows)

    groups = supplement['probabilistic_groups']['groups']
    fields = ('rows', 'frauds', 'reviews', 'found')
    check('GMM group', [[f'Component {i}', *[groups[f'component_{i}'][field]
                                             for field in fields]] for i in range(1, 4)])
    methods = supplement['context_anomaly']['methods']
    check('Ranking', [[label, methods[name]['reviews'], methods[name]['found'], f"{methods[name]['AP']:.4f}"]
                      for name, label in [('amount', 'Absolute amount'),
                                          ('customer_ratio', 'Customer-relative amount')]])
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
