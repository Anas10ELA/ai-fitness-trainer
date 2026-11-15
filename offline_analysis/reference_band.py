"""Spread between several cycles of ONE reference clip, used to scale deviations.

A single reference cycle cannot separate a real difference from the ordinary
variation between two good repetitions. With three or more cycles we pick the
medoid as the template (a cycle that was actually observed, never a synthetic
average) and measure how far the other reference cycles sit from it after the
same phase-wise DTW used for the athlete. A user deviation is then reported in
units of that spread.

The spread is descriptive. Its floors and the 1x / 2x labels are engineering
choices, not calibrated accuracy, safety or form-quality thresholds.
"""
from dataclasses import asdict, dataclass

import numpy as np

from offline_analysis.matching import AlignmentPolicy, compare_repetition


PHASES = ('departure', 'turn', 'return')


@dataclass(frozen=True)
class BandPolicy:
    min_cycles: int = 3
    max_cycles: int = 8
    min_samples: int = 5
    # Below this the spread is indistinguishable from pose-estimator noise and
    # would turn tiny differences into huge ratios.
    floor_degrees: float = 3.
    floor_torso_lengths: float = .03
    outside: float = 1.
    far_outside: float = 2.


POLICY = BandPolicy()
VERSION = 'reference_spread_v1'


def _floor(unit, policy):
    return policy.floor_degrees if unit == 'degrees' else policy.floor_torso_lengths


def build_band(series, cycle_bounds, context, *, diagnostic, policy=POLICY, alignment=AlignmentPolicy()):
    """Return the spread description, or None when fewer than min_cycles agree."""
    count = len(cycle_bounds)
    if count > policy.max_cycles:
        raise ValueError(f'At most {policy.max_cycles} reference cycles are supported')
    if count < policy.min_cycles:
        return None
    pairs = {}
    for template in range(count):
        for other in range(count):
            if other == template:
                continue
            try:
                compared = compare_repetition(series, series, cycle_bounds[other], cycle_bounds[template],
                                              context, context, diagnostic=diagnostic, policy=alignment)
            except ValueError:
                continue
            if compared['status'] == 'compared':
                pairs[template, other] = compared['phases']

    def partners(template):
        return [other for other in range(count) if (template, other) in pairs]

    def rank(template):
        costs = [phase['accumulated_cost']/len(phase['path'])
                 for other in partners(template) for phase in pairs[template, other]]
        # Most comparable partners first, then the smallest mean alignment cost.
        return (-len(partners(template)), float(np.mean(costs)) if costs else np.inf, template)

    template = min(range(count), key=rank)
    used = partners(template)
    if len(used) + 1 < policy.min_cycles:
        return None
    spread = {}
    for index, phase in enumerate(PHASES):
        spread[phase] = {}
        for name, unit in zip(series.names, series.units):
            values = np.array([row['signed_deviations'][name] for other in used
                               for row in pairs[template, other][index]['aligned_samples']
                               if row['signed_deviations'][name] is not None], dtype=float)
            if len(values) < policy.min_samples:
                spread[phase][name] = dict(status='insufficient_samples', unit=unit, samples=len(values),
                                           rms=None, sigma=None, floor_applied=None)
                continue
            rms, floor = float(np.sqrt(np.mean(values**2))), _floor(unit, policy)
            spread[phase][name] = dict(status='measured', unit=unit, samples=len(values), rms=rms,
                                       sigma=max(rms, floor), floor_applied=bool(rms < floor))
    return dict(version=VERSION, template_cycle=template, cycles_listed=count, cycles_used=len(used)+1,
                partner_cycles=used, spread=spread, policy=asdict(policy),
                basis='rms_difference_of_other_reference_cycles_from_the_medoid_cycle_after_phase_dtw',
                interpretation='descriptive_spread_of_one_clip_not_a_tolerance_or_form_standard')


def label(ratio, policy=POLICY):
    if ratio < policy.outside:
        return 'within_reference_spread'
    return 'outside_reference_spread' if ratio < policy.far_outside else 'far_outside_reference_spread'


JOINT_CHANNELS = ('elbow_deg', 'shoulder_deg', 'hip_deg')


def joint_band_timeline(seconds, compared_cycles, band, *, window=5, policy=POLICY):
    """Per-sample band code for each angle channel, for drawing on the video.

    compared_cycles: the 'phases' lists returned by compare_repetition, with
    aligned_samples. Codes: -1 not assessed, 0 within, 1 outside, 2 far outside
    the reference spread. The ratio is a centred moving mean over `window`
    samples of one cycle, because a single-frame difference is mostly noise;
    it is never carried across cycles or into frames that were not compared.
    """
    seconds = np.asarray(seconds, dtype=float)
    ratios = np.full((len(seconds), len(JOINT_CHANNELS)), np.nan)
    for phases in compared_cycles:
        cycle = np.full_like(ratios, np.nan)
        for phase in phases:
            if phase['status'] != 'matched':
                continue
            for row in phase['aligned_samples']:
                index = int(np.argmin(np.abs(seconds - row['user_seconds'])))
                for k, name in enumerate(JOINT_CHANNELS):
                    deviation, reference = row['signed_deviations'].get(name), band['spread'][phase['phase']][name]
                    if deviation is not None and reference['status'] == 'measured':
                        cycle[index, k] = abs(deviation)/reference['sigma']
        rows = np.flatnonzero(np.isfinite(cycle).any(axis=1))
        for k in range(len(JOINT_CHANNELS)):
            for i in rows:
                if np.isfinite(cycle[i, k]):
                    near = cycle[max(rows[0], i-window//2):min(rows[-1], i+window//2)+1, k]
                    ratios[i, k] = np.nanmean(near)
    codes = np.full(ratios.shape, -1, dtype=np.int8)
    known = np.isfinite(ratios)
    codes[known] = (ratios[known] >= policy.outside).astype(np.int8) + (ratios[known] >= policy.far_outside)
    return ratios, codes


def annotate_phase(phase, band, policy=POLICY):
    """Add spread ratios to one matched phase from compare_repetition (in place)."""
    for name, metric in phase.get('metrics', {}).items():
        reference = band['spread'][phase['phase']].get(name)
        if metric['status'] != 'measured' or not reference or reference['status'] != 'measured':
            metric.update(reference_sigma=None, spread_ratio=None, signed_spread_ratio=None, band='not_assessed')
            continue
        ratio = metric['mae']/reference['sigma']
        metric.update(reference_sigma=reference['sigma'], spread_ratio=ratio,
                      signed_spread_ratio=metric['signed_mean']/reference['sigma'], band=label(ratio, policy))
    return phase
