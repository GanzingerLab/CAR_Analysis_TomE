import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from itertools import combinations
from scipy import stats
from .statistics import (bootstrap_ci_median, geometric_mean_confidence_interval, signflip_permutation_pvalue,
                         permutation_test_between_groups, format_p, add_bracket_with_p)


def _summary(values, method):
    if method == 'geometric':
        return geometric_mean_confidence_interval(values)
    if method == 'log_median':
        return tuple(np.exp(bootstrap_ci_median(np.log(values))))
    return bootstrap_ci_median(values)


def _between(a, b, method):
    if min(len(a), len(b)) < 2:
        return np.nan
    if method == 'geometric':
        return stats.ttest_ind(np.log(a), np.log(b), equal_var=False).pvalue
    if method == 'log_median':
        a, b = np.log(a), np.log(b)
    return permutation_test_between_groups(a, b)


def _within(values, method, alternative):
    if method == 'geometric':
        return stats.ttest_1samp(np.log(values), 0).pvalue if len(values) >= 2 else np.nan
    if method == 'log_median':
        return signflip_permutation_pvalue(np.log(values), sides='two-sided') if len(values) >= 2 else np.nan
    return signflip_permutation_pvalue(values, sides=alternative)


def _clean(df, measurement, positive=False):
    data = df.dropna(subset=['CAR', 'expression', measurement]).copy()
    data = data[np.isfinite(data[measurement])]
    if positive:
        data = data[data[measurement] > 0]
    return data


def plot_summary(df, measurement, order, stage='timing', method='geometric', ylabel=None, compare=True, reference=None, within=False, alternative='two-sided', color='#2ecc71'):
    """Point estimates, original confidence intervals and numerical p-values, per expression."""
    data = _clean(df, measurement, positive=method in ('geometric', 'log_median'))
    data = data[data[stage].isin(order)]
    if data.empty:
        raise ValueError(f'No valid observations for {measurement}')
    cars = sorted(data.CAR.unique())
    expressions = sorted(data.expression.unique())
    markers = ['s', 'o', '^', 'D', 'v', 'P', 'X']
    fig, axes = plt.subplots(1, len(expressions), figsize=(5.2 * len(expressions), 3.8), sharey=True, squeeze=False)
    axes = axes.ravel()
    summaries, tests = [], []
    x_base = {t: i * 0.55 for i, t in enumerate(order)}
    for ax, expression in zip(axes, expressions):
        panel = data[data.expression == expression]
        positions, samples = {}, {}
        for (t, car), group in panel.groupby([stage, 'CAR']):
            values = group[measurement].to_numpy(float)
            y, lo, hi = _summary(values, method)
            x = x_base[t] + (cars.index(car) - (len(cars)-1)/2) * min(0.18, 0.45/max(1,len(cars)))
            positions[t, car] = x
            samples[t, car] = values
            ax.plot(x, y, marker=markers[cars.index(car) % len(markers)], linestyle='None', color=color, markersize=7)
            if np.isfinite([lo, hi]).all():
                ax.errorbar(x, y, yerr=[[max(0,y-lo)], [max(0,hi-y)]], fmt='none', ecolor='black', elinewidth=1, capsize=3)
            p = _within(values, method, alternative) if within else np.nan
            summaries.append({'expression': expression, stage: t, 'CAR': car, 'n': len(values), 'estimate': y, 'ci_low': lo, 'ci_high': hi, 'p_within': p})
        rows = [r for r in summaries if r['expression'] == expression]
        bounds = [v for r in rows for v in (r['estimate'], r['ci_low'], r['ci_high']) if np.isfinite(v)]
        if reference is not None:
            bounds.append(reference)
            ax.axhline(reference, color='gray', linestyle='--', linewidth=1)
        low, high = min(bounds), max(bounds)
        span = max(high-low, abs(high)*0.1, 0.1)
        for r in rows:
            if within:
                top = r['ci_high'] if np.isfinite(r['ci_high']) else r['estimate']
                ax.text(positions[r[stage],r['CAR']], top+0.08*span, format_p(r['p_within']), ha='center', va='bottom', fontsize=9)
        yb = high + (0.28 if within else 0.10)*span
        if compare:
            for t in order:
                for a,b in combinations(cars,2):
                    if (t,a) not in samples or (t,b) not in samples:
                        continue
                    p = _between(samples[t,a], samples[t,b], method)
                    tests.append({'expression':expression, stage:t,'CAR1':a,'CAR2':b,'p_value':p})
                    add_bracket_with_p(ax, positions[t,a], positions[t,b], yb, 0.05*span, format_p(p))
                    yb += 0.20*span
        ax.set_ylim(low-0.12*span, yb+0.15*span)
        ax.set_xticks(list(x_base.values()), order)
        ax.set_xlim(-0.5, x_base[order[-1]]+0.5)
        ax.set_title(f'{expression} expression')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel(ylabel or measurement)
    axes[-1].legend(handles=[Line2D([0],[0],marker=markers[i%len(markers)],linestyle='None',color=color,label=c,markersize=7) for i,c in enumerate(cars)], title='CAR',frameon=False)
    fig.tight_layout()
    return fig, pd.DataFrame(summaries), pd.DataFrame(tests)


def paired_change(df, measurement, stage='timing', before='pre', during='during', difference=False):
    data = _clean(df, measurement, positive=not difference)
    keys = ['run', 'colocID', 'CAR', 'expression']
    wide = data[data[stage].isin([before,during])].pivot_table(index=keys, columns=stage, values=measurement, aggfunc='first').reindex(columns=[before,during]).dropna().reset_index()
    wide['change'] = wide[during]-wide[before] if difference else wide[during]/wide[before]
    wide['comparison'] = 'During - before' if difference else 'During / before'
    return wide


def intensity_ratio(df):
    keys = ['run','cell_id','colocID','timing','CAR','expression']
    wide = df[df.particle.isin(['Zap70','CD19']) & df.timing.isin(['pre','during'])].pivot_table(index=keys, columns='particle', values='median_intensity', aggfunc='first').reindex(columns=['Zap70','CD19']).dropna().reset_index()
    wide = wide[wide.CD19 > 0].copy()
    wide['ratio'] = wide.Zap70 / wide.CD19
    return wide


def plot_whole_synapse(df, measurement='total_mean_zap'):
    """Original box-and-dot style, geometric summaries and Welch tests on logs."""
    data = _clean(df, measurement, positive=True)
    if measurement == 'total_mean_ratio':
        data = data[data.total_mean_cd > 20]
    if data.empty:
        raise ValueError(f'No valid observations for {measurement}')
    cars = sorted(data.CAR.unique())
    expressions = sorted(data.expression.unique())
    palette = dict(zip(expressions, ['#b23a8a','#1A7A42'] if len(expressions)==2 else plt.cm.tab10.colors))
    # Preserve original magenta/green style, now representing expression rather than maturation.
    fig, ax = plt.subplots(figsize=(6.5,4.8))
    positions, samples, summaries, tests = {}, {}, [], []
    step = min(0.25,0.75/len(expressions))
    for (car, expression), group in data.groupby(['CAR','expression']):
        values = group[measurement].to_numpy(float)
        x = cars.index(car)+(expressions.index(expression)-(len(expressions)-1)/2)*step
        positions[car,expression] = x
        samples[car,expression] = values
        bp = ax.boxplot(values, positions=[x], widths=step*0.72, patch_artist=True, showfliers=False)
        for box in bp['boxes']:
            box.set(facecolor=palette[expression],alpha=0.6)
        for element in ['whiskers','caps','medians']:
            for item in bp[element]:
                item.set(color='black')
        ax.scatter(x+np.random.normal(0,0.02,len(values)),values,color='black',s=15,alpha=0.4,zorder=3)
        gm,lo,hi = _summary(values,'geometric')
        summaries.append(dict(CAR=car,expression=expression,n=len(values),gmean=gm,ci_low=lo,ci_high=hi))
    high = data[measurement].max()
    span = max(high,0.1)
    yb = high+0.05*span
    pairs = [((c,a),(c,b)) for c in cars for a,b in combinations(expressions,2)]
    pairs += [((a,e),(b,e)) for e in expressions for a,b in combinations(cars,2)]
    for a,b in pairs:
        if a not in samples or b not in samples:
            continue
        p = _between(samples[a],samples[b],'geometric')
        tests.append(dict(CAR1=a[0],expression1=a[1],CAR2=b[0],expression2=b[1],p_value=p))
        add_bracket_with_p(ax,positions[a],positions[b],yb,0.02*span,format_p(p))
        yb += 0.08*span
    ax.set_xticks(range(len(cars)),cars)
    ax.set_ylim(0,yb+0.08*span)
    ax.set_ylabel(measurement)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(facecolor=palette[e],alpha=0.6,label=e) for e in expressions],title='Expression',frameon=False)
    fig.tight_layout()
    return fig,pd.DataFrame(summaries),pd.DataFrame(tests)
