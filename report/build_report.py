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
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'data/report_build'
FIGURES = ROOT / 'results/figures'
COLORS = ['#14698A', '#B65122', '#586671', '#76488C']
MARKERS = ['o', 's', '^', 'D']
LINESTYLES = ['-', '--', ':', '-.']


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
    fig, ax = plt.subplots(figsize=(6.6, 1.47))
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


REVIEW_COLORS = {'LR': '#1B4F72', 'RF': '#993E39', 'IF': '#087768', 'base': '#66727B'}
GMM_COLORS = ['#993E39', '#BCCAD3', '#E6EDF1']


def mechanism_coverage():
    """Pair mechanism detection and offline coverage with group allocation."""
    rows = [row for row in read('handbook_d_test')['mechanisms'] if row['frauds']]
    labels = {1: 'High amount', 2: 'Terminal breach', 3: 'Credential theft'}
    fig, (mechanism, allocation) = plt.subplots(1, 2, figsize=(6.6, 2.43),
                                               gridspec_kw={'width_ratios': [1.27, 1]})
    mechanism.set_title('a  Mechanism coverage', loc='left')
    methods = (('LR', REVIEW_COLORS['LR']), ('IF', REVIEW_COLORS['IF']), ('Rules*', '#848D94'))
    columns = (1.59, 2.54, 3.49)
    for (name, color), x in zip(methods, columns, strict=True):
        mechanism.text(x + .38, .22, name, ha='center', va='center',
                       fontsize=8.4, fontweight='bold', color=color)
    for y, row in enumerate(rows, start=1):
        total = row['frauds']
        counts = (row['models']['classifier']['TP'], row['models']['IF']['TP'], row['rule_covered_frauds'])
        mechanism.text(0, y, labels[row['scenario']], fontsize=7.9, va='center', fontweight='bold')
        mechanism.text(0, y + .28, f'{total} frauds', fontsize=7.1, color='#59636D', va='center')
        for j, ((name, color), count, x) in enumerate(zip(methods, counts, columns, strict=True)):
            mechanism.barh(y, .76, height=.24, left=x, color='#EDF0F2')
            mechanism.barh(y, .76 * count / total, height=.24, left=x, color=color,
                           hatch='///' if j == 2 else None,
                           edgecolor='white' if j == 2 else color, linewidth=.35)
            mechanism.text(x + .38, y + .27, str(count), va='center', ha='center', fontsize=8)
    mechanism.text(0, 3.81, '* Rules flag cases for offline review.', fontsize=7.1, color='#59636D')
    mechanism.set(xlim=(0, 4.29), ylim=(4.02, -.15))
    mechanism.set_axis_off()

    groups = read('review_supplement')['probabilistic_groups']['groups']
    group_rows = [groups[f'component_{i}'] for i in range(1, 4)]
    labels = ('All transactions', 'Review slots', 'Actual frauds')
    for y, key in enumerate(('rows', 'reviews', 'frauds')):
        counts = [row[key] for row in group_rows]
        shares = 100 * np.array(counts) / sum(counts)
        left = 0
        for share, color in zip(shares, GMM_COLORS, strict=True):
            allocation.barh(y, share, left=left, height=.38, color=color, zorder=3)
            left += share
        allocation.text(0, y - .25, labels[y], fontsize=8, fontweight='bold', va='bottom')
        first = shares[0]
        if key == 'reviews':
            allocation.annotate(f'{first:.2f}% ({counts[0]:,}/{sum(counts):,})',
                                (first, y), xytext=(11, y + .38), fontsize=7.5,
                                color=REVIEW_COLORS['RF'], fontweight='bold', va='center',
                                arrowprops={'arrowstyle': '-', 'color': REVIEW_COLORS['RF'], 'lw': .8})
        else:
            allocation.text(100, y - .25, f'Low {first:.2f}%', color=REVIEW_COLORS['RF'],
                            ha='right', va='bottom', fontsize=7.5, fontweight='bold')
    allocation.text(0, 2.61, f"Low-amount group: {group_rows[0]['found']}/{group_rows[0]['frauds']} frauds detected",
                    color=REVIEW_COLORS['RF'], fontsize=8, fontweight='bold')
    allocation.legend(handles=[Patch(color=c, label=s) for c, s in
                      zip(GMM_COLORS, ('Low', 'Middle', 'High'), strict=True)],
                      loc='lower left', bbox_to_anchor=(0, -.1), ncol=3, borderaxespad=0,
                      handlelength=.85, columnspacing=1, fontsize=7.1)
    allocation.set_title('b  How review slots are allocated', loc='left')
    allocation.set(xlim=(0, 100), ylim=(3.07, -.6), xticks=[], yticks=[])
    allocation.grid(False)
    allocation.spines[['left', 'bottom']].set_visible(False)
    finish(fig, 'report_mechanisms')


def paysim_tradeoff():
    """Show non-dominated methods and transaction types at fixed capacity."""
    report = read('review_policy_comparison')['paysim']['test']
    methods = {'gaussian_nb': ('Gaussian NB', REVIEW_COLORS['base']),
               'weighted_lr': ('Weighted LR', REVIEW_COLORS['LR']),
               'amount': ('Amount', '#485660'),
               'fixed_if': ('IF256', REVIEW_COLORS['IF']),
               'random_forest': ('Random forest', REVIEW_COLORS['RF'])}
    points = {key: (report[key]['AP'], 100 * report[key]['fraud_amount_coverage'], report[key]['frauds_found'])
              for key in methods}
    frontier = {key for key, p in points.items() if not any(
        all(a >= b for a, b in zip(q, p, strict=True)) and q != p for q in points.values())}
    matched = ('fixed_if', 'random_forest')
    fig, (ax, types) = plt.subplots(1, 2, figsize=(6.6, 2.34),
                                   gridspec_kw={'width_ratios': [1.17, 1]})
    bounds = [points[key][:2] for key in matched]
    left = .025
    # A point inside a rectangle is weakly dominated on AP and amount at 102 detections.
    for ap, amount in sorted(bounds, reverse=True):
        ax.fill_between([left, ap], 0, amount, color='#F0F2F4', zorder=0)
    ax.text(.032, 35, 'Dominated at\n102 detections', color='#59636D', fontsize=7)
    offsets = {'gaussian_nb': (5, -3), 'weighted_lr': (-6, -10), 'amount': (5, 5),
               'fixed_if': (-1, 10), 'random_forest': (24, -16)}
    for key, (ap, amount, count) in points.items():
        name, color = methods[key]
        selected = key in frontier
        ax.scatter(ap, amount, s=13 + .39 * count, marker='o' if selected else 's',
                   facecolor=color if selected else 'white', edgecolor=color,
                   linewidth=1, zorder=3)
        ax.annotate(f'{name} · {count}', (ap, amount), xytext=offsets[key],
                    textcoords='offset points', fontsize=7, color=color, va='center',
                    ha='right' if key in ('random_forest', 'weighted_lr') else 'left')
    ax.set_title('a  AP and fraud value at 1%', loc='left')
    ax.set(xlim=(left, .112), ylim=(0, 100), xticks=[.03, .05, .07, .09, .11],
           xlabel='Average precision (AP)', ylabel='Fraud amount covered (%)')

    categories = ('TRANSFER', 'CASH_OUT')
    category_colors = ('#1B4F72', '#DCE7EC')
    for y, key in enumerate(matched):
        total = points[key][2]
        counts = [report[key]['by_type'][name]['frauds_found'] for name in categories]
        lower = 0
        for i, (count, color) in enumerate(zip(counts, category_colors, strict=True)):
            types.barh(y, count, height=.39, left=lower, color=color)
            types.text(lower + count / 2, y, str(count), ha='center', va='center',
                       color='white' if i == 0 else '#243543', fontsize=8, fontweight='bold')
            lower += count
        name, color = methods[key]
        types.text(0, y - .26, f'{name} · {total}', fontsize=8, color=color,
                   fontweight='bold', va='bottom')
    types.set_title('b  Fraud types at the tie', loc='left')
    types.set(xlim=(0, points[matched[0]][2]), ylim=(1.63, -.63), xticks=[], yticks=[])
    types.grid(False)
    types.spines[['left', 'bottom']].set_visible(False)
    types.legend(handles=[Patch(color=c, label=s) for c, s in zip(
                 category_colors, ('Transfer', 'Cash-out'), strict=True)],
                 loc='lower left', bbox_to_anchor=(0, -.03), ncol=2, borderaxespad=0, fontsize=7.1,
                 handlelength=1, columnspacing=1)
    finish(fig, 'report_paysim_tradeoff')


def budget_panel(ax, fractions, rows, total, frauds, title, *, metric='recall', annotation=None):
    """Show tested cutoffs and exact endpoint labels on a log budget axis."""
    x = 100 * np.array(fractions)
    faint = '#737C85'
    ax.axvline(1, color='#9FA7AD', lw=.8, ls=':', zorder=1)
    labels = []
    if metric == 'recall':
        reviews = np.array(rows[0][1])
        for name, rates, style, shift in [
            ('Oracle', 100 * np.minimum(reviews, frauds) / frauds, '-.', -7),
            ('Random', 100 * reviews / total, ':', 2),
        ]:
            ax.plot(x, rates, color=faint, ls=style, lw=.9)
            labels.append((name, rates[-1], faint, shift))
    for name, _, values, color, marker, shift in rows:
        ax.plot(x, values, color=color, marker=marker, ms=4.2, lw=1.3,
                markerfacecolor='white' if marker == 'D' else color, zorder=3)
        if metric == 'recall':
            labels.append((name, values[-1], color, shift))
    # Distribute direct labels vertically when several methods end near one another.
    ordered = sorted(labels, key=lambda item: item[1] + .6 * item[3])
    targets = []
    for _, value, _, shift in ordered:
        previous = targets[-1] if targets else -5
        targets.append(max(1, value + .6 * shift, previous + 7))
    for i in range(len(targets) - 1, -1, -1):
        upper = targets[i + 1] - 7 if i + 1 < len(targets) else 101
        targets[i] = min(targets[i], upper)
    x_label = x[-1] * 1.1
    for (name, y, color, _), target in zip(ordered, targets, strict=True):
        ax.plot([x[-1], x_label * .98], [y, target], color=color, lw=.55, alpha=.65)
        ax.text(x_label, target, name, color=color, fontsize=7.0, va='center')
    if annotation is not None:
        text, xy, offset = annotation
        ax.annotate(text, xy=xy, xytext=offset, textcoords='offset points',
                    fontsize=7, color='#4C5862', va='center',
                    arrowprops={'arrowstyle': '-', 'color': '#87919A', 'lw': .65})
    ax.set_title(title, loc='left')
    ax.set_xscale('log')
    ax.set(xlim=(x[0] * .9, x[-1] * (2.25 if metric == 'recall' else 1.13)), ylim=(-4, 104),
           xlabel='Review budget (%)', ylabel=f'{metric.title()} (%)')
    ax.set_xticks(x, [f'{value:g}' for value in x])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 25, 50, 75, 100])


def ulb_budget(results):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.40))
    methods = (
        ('Weighted LR', 'logistic_regression_class_weight', REVIEW_COLORS['LR'], 'o', 5, 6),
        ('Random forest', 'random_forest_original', REVIEW_COLORS['RF'], 'D', -7, -5),
        ('IF4096', 'if_sample4096', REVIEW_COLORS['IF'], 's', 0, 6),
        ('Centroid', 'km_base_raw', REVIEW_COLORS['base'], '^', -1, -4),
    )
    budgets = [results['metrics'][method[1]]['budgets'] for method in methods]
    fractions = [row['review_fraction'] for row in budgets[0]]
    frauds = budgets[0][0]['TP'] + budgets[0][0]['FN']
    total = results['partition']['rows']
    for i, metric in enumerate(('recall', 'precision')):
        curves = [(name, [x['K'] for x in rows], [100*x[f'{metric}_at_k'] for x in rows],
                   color, marker, (recall_shift, precision_shift)[i])
                  for (name, _, color, marker, recall_shift, precision_shift), rows in zip(methods, budgets, strict=True)]
        markup = (f'RF {budgets[1][0]["TP"]} vs LR {budgets[0][0]["TP"]}',
                  (100*fractions[0], curves[1][2][0]), (12, -15)) if i == 0 else None
        budget_panel(axes[i], fractions, curves, total, frauds, ('a  Recall by review budget',
                      'b  Precision by review budget')[i],
                     metric=metric, annotation=markup)
    finish(fig, 'report_budget')


def cross_dataset_budget():
    """Show the two comparisons discussed in the text at readable recall scales."""
    sweeps = read('review_policy_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.42))
    panels = (
        ('handbook', 'a  Handbook', [
            ('Current-payment LR', 'lr_transaction_only', REVIEW_COLORS['LR'], 'o', 1),
            ('History LR', 'lr_both_history', REVIEW_COLORS['IF'], 's', -1)],
         (21.5, 31.7), [22, 24, 26, 28, 30]),
        ('paysim', 'b  PaySim', [
            ('Random forest', 'random_forest', REVIEW_COLORS['RF'], 'D', 1),
            ('IF256', 'fixed_if', REVIEW_COLORS['IF'], 'o', -1)],
         (2, 44), [5, 15, 25, 35]),
    )
    for ax, (dataset, title, methods, limits, ticks) in zip(axes, panels, strict=True):
        sweep = sweeps[dataset]['budget_sweep']
        fractions = sorted(sweep, key=float)
        x = np.array([100 * float(f) for f in fractions])
        ax.axvline(1, color='#737D86', lw=.9, ls=':', zorder=1)
        for name, key, color, marker, direction in methods:
            rows = [sweep[f][key] for f in fractions]
            counts = [row['frauds_found'] for row in rows]
            frauds = rows[0]['frauds_found'] + rows[0]['frauds_missed']
            recall = [100 * count / frauds for count in counts]
            ax.plot(x, recall, color=color, linewidth=2, marker=marker,
                    markersize=5.4, markeredgewidth=1.15, label=name,
                    markerfacecolor='white' if direction < 0 else color,
                    linestyle='-' if direction > 0 else '--', zorder=3 if direction > 0 else 4)
            for index, (q, y, count) in enumerate(zip(x, recall, counts, strict=True)):
                if dataset == 'paysim' and index == 1:
                    if direction < 0:
                        continue
                    label = f'{count} each'
                    offset = 9
                    label_color = '#293946'
                else:
                    label = str(count)
                    offset = 6 * (-direction if dataset == 'paysim' and index == 2 else direction)
                    label_color = color
                ax.annotate(label, (q, y), xytext=(0, offset), textcoords='offset points',
                            va='bottom' if offset > 0 else 'top', ha='center', color=label_color,
                            fontweight='bold', fontsize=9, zorder=6)
        ax.set_title(title, loc='left')
        ax.set_xscale('log')
        ax.set(xlim=(.42, 2.38), ylim=limits, yticks=ticks,
               xlabel='Review budget', ylabel='Recall (%)')
        ax.set_xticks(x, [f'{q:g}%' for q in x])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(loc='upper left', ncol=2, fontsize=7.8, handlelength=1.5,
                  columnspacing=1.1, borderpad=.25, labelspacing=.5)
    finish(fig, 'report_cross_budget')


def decision_regimes(ax, budgets):
    """Draw the exact lower-cost envelope for the tested weighted LR budgets."""
    start, end = 10, 400
    fp = np.array([row['FP'] for row in budgets])
    fn = np.array([row['FN'] for row in budgets])
    base = next(i for i, row in enumerate(budgets) if row['review_fraction'] == .005)
    def savings_at(ratio):
        return fp[base] - fp + ratio * (fn[base] - fn)
    intersections = {
        ratio for i in range(len(budgets)) for j in range(i)
        if fn[i] != fn[j] and start < (ratio := (fp[j] - fp[i]) / (fn[i] - fn[j])) < end
    }
    boundaries = [start, *sorted(intersections), end]
    segments = []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        winner = int(np.argmax(savings_at((left + right) / 2)))
        if segments and segments[-1][2] == winner:
            segments[-1] = (segments[-1][0], right, winner)
        else:
            segments.append((left, right, winner))
    colors = [REVIEW_COLORS['RF'], REVIEW_COLORS['LR'], REVIEW_COLORS['IF'], REVIEW_COLORS['base']]
    ax.axhline(0, color='#8C959D', ls=':', lw=.75)
    for left, right, i in segments:
        color = colors[i]
        ax.axvspan(left, right, color=color, alpha=.09, lw=0)
        ratios = np.geomspace(left, right, 80)
        savings = fp[base] - fp[i] + ratios * (fn[base] - fn[i])
        ax.plot(ratios, savings, color=color, lw=2)
        budget_pct = f"{100 * budgets[i]['review_fraction']:g}%"
        ax.text(np.sqrt(left * right), .89, budget_pct, transform=ax.get_xaxis_transform(),
                ha='center', va='center', color=color, fontsize=8, fontweight='bold')
        if left != start:
            y = savings_at(left)[i]
            ax.axvline(left, color='#727D86', ls=':', lw=.8)
            ax.scatter(left, y, s=13, color='#34424C', zorder=4)
            label = f'{left:.2f}'.rstrip('0').rstrip('.')
            ax.annotate(f'{label}:1', (left, y), xytext=(8, 14 if left < 30 else 12),
                        textcoords='offset points', color='#49545D', fontsize=7.4, va='center')
    ax.set_title('b  Lowest cost by cost ratio', loc='left')
    ax.set_xscale('log')
    ax.set(xlim=(start, end), ylim=(-17, 144),
           xlabel='Miss cost / normal review cost (log scale)', ylabel='Net savings vs. 0.5%')
    ticks = [10, 20, 50, 100, 200, 400]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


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
        'grid.linestyle': '--',
        'grid.alpha': .75,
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
    ulb_budget(u)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.44))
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
    amount_drop = next(row['mean'] for row in rows if row['feature'] == 'Amount')
    axes[1].annotate(f'−{100*amount_drop:.1f} AP points', (amount_drop, 'Amount'),
                     xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
                     color='white', fontsize=7.2, fontweight='bold')
    axes[1].axvline(0, color='#68737D', lw=.7)
    finish(fig, 'report_supervision')

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.44))
    names=['logistic_regression_class_weight','if_sample4096','km_base_raw','amount_descending']
    labels=['LR','IF4096','Centroid','Amount'];x=np.arange(4)
    axes[0].bar(x-.17,[budget(c['metrics'][n])['recall_at_k']*100 for n in names], .34,label='Fraud count',color=COLORS[0])
    axes[0].bar(x+.17,[budget(c['metrics'][n])['amount_coverage']*100 for n in names],.34,label='Fraud amount',color=COLORS[1],hatch='//',edgecolor='white',linewidth=.5)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Coverage at 1% (%)',ylim=(0,100));axes[0].legend()
    axes[0].set_title('a  Count and value at 1%', loc='left')
    decision_regimes(axes[1], u['metrics']['logistic_regression_class_weight']['budgets'])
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

    fig,axes=plt.subplots(1,2,figsize=(6.6,2.12));rates=h['history_missing']['rates']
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

    u, e, h = (read(n) for n in ['ulb_test', 'c_extensions_test', 'handbook_test'])
    if any(v['phase'] != 'test' for v in [u, e, h]):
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
