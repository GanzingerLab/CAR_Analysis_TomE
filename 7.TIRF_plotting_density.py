#%% Imports and data
import os
import pandas as pd
import matplotlib.pyplot as plt
import settings as cfg
from analysis.metadata import add_metadata
from analysis.plotting import plot_summary, paired_change, intensity_ratio, plot_whole_synapse

tracks = add_metadata(pd.read_csv(os.path.join(cfg.ANALYSIS_FOLDER, 'all_cotracks_radial_velocity_intensity_stats.csv')))
directionalities = add_metadata(pd.read_csv(os.path.join(cfg.ANALYSIS_FOLDER, 'long_term_directionality.csv')))
intensities = add_metadata(pd.read_csv(os.path.join(cfg.ANALYSIS_FOLDER, 'whole_synapse_integrated_intensity.csv')))

#%% Velocity by phase: geometric mean, 95% CI, Welch test on log velocities
particle = 'CD19'
data = tracks[tracks.particle == particle]
fig, summary, pvals = plot_summary(data, 'avg_speed', ['pre','during'], ylabel='Velocity (nm/s; GM and 95% CI)')
plt.show()

#%% Paired velocity fold change: one-sample t-test and between-CAR Welch test on logs
particle = 'CD19'
wide = paired_change(tracks[tracks.particle == particle], 'avg_speed')
fig, summary, pvals = plot_summary(wide, 'change', ['During / before'], stage='comparison', reference=1, within=True, ylabel='Velocity fold change (GM and 95% CI)')
plt.show()

#%% Small-cluster intensity: median, bootstrap CI and permutation test
particle = 'Zap70'
data = tracks[tracks.particle == particle]
fig, summary, pvals = plot_summary(data, 'median_intensity', ['pre','during'], method='median', ylabel='Normalized intensity (median and 95% bootstrap CI)')
plt.show()

#%% Paired small-cluster intensity fold change: bootstrap and permutation tests on logs
particle = 'CD19'
wide = paired_change(tracks[tracks.particle == particle], 'median_intensity')
fig, summary, pvals = plot_summary(wide, 'change', ['During / before'], stage='comparison', method='log_median', reference=1, within=True, ylabel='Intensity fold change (median and 95% bootstrap CI)')
plt.show()

#%% ZAP70/CD19 small-cluster intensity ratio
ratios = intensity_ratio(tracks)
fig, summary, pvals = plot_summary(ratios, 'ratio', ['pre','during'], ylabel='ZAP70/CD19 ratio (GM and 95% CI)')
plt.show()

#%% Paired ratio of ratios: t-tests on log changes
wide = paired_change(intensity_ratio(tracks), 'ratio')
fig, summary, pvals = plot_summary(wide, 'change', ['During / before'], stage='comparison', reference=1, within=True, ylabel='Ratio of ratios (GM and 95% CI)')
plt.show()

#%% Long-term directionality: median and bootstrap CI
reference = 'final'
fig, summary, pvals = plot_summary(directionalities, f'directionality_{reference}', ['loc0-loc1','loc1-loc2'], stage='transition', method='median', compare=False, reference=0, ylabel='Directionality (median and 95% bootstrap CI)')
plt.show()

#%% Paired change in long-term directionality: one-sided sign-flip test
reference = 'final'
wide = paired_change(directionalities, f'directionality_{reference}', stage='transition', before='loc0-loc1', during='loc1-loc2', difference=True)
fig, summary, pvals = plot_summary(wide, 'change', ['During - before'], stage='comparison', method='median', compare=False, reference=0, within=True, alternative='one-sided', ylabel='Change in directionality (median and 95% bootstrap CI)')
plt.show()

#%% Whole-synapse integrated intensity: original box-and-dot style with log-Welch tests
measurement = 'total_mean_zap'
fig, summary, pvals = plot_whole_synapse(intensities, measurement)
plt.show()
