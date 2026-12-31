"""Plan inverse-design candidates using independent-proposal Metropolis–Hastings."""

import math

import numpy as np

from plane_cut_bayesian_optimization_proposals import _seed, fit_final_bo


_SCALE_POINTS = 1024
_PROPOSALS_PER_EVALUATION = 64


def _uniform_proposal(coords, random):
    # The forward and reverse uniform proposal densities are equal on the box.
    return random.uniform(size=coords.shape), np.zeros(len(coords))


def _mean_rms(gp, points):
    mean, _ = gp.posterior(points)
    rms = -np.asarray(mean, dtype=np.float64)
    if rms.shape != (len(points),) or not np.isfinite(rms).all():
        raise ValueError("MH requires finite GP prediction means")
    return rms


def plan_mh(geometry, settings, observations, prior_proposals, gp, *, stop_event):
    """Collect distinct newly visited planes without changing or refitting the BO GP."""
    options = settings["mh"]
    budget = options["max_attempts"]
    starts = sorted(observations, key=lambda row: (row["normalized_rms"], row["trial_number"]))
    starts = starts[:options["top_start_points"]]
    result = {"proposals": [], "reason": None, "start_trial_numbers": [row["trial_number"] for row in starts],
              "rms_scale": None, "rms_center": None, "proposed_transitions": 0, "accepted_transitions": 0}
    if not starts or gp is None:
        return {**result, "reason": "no_valid_rms" if not starts else "gp_unavailable"}
    if stop_event.is_set():
        raise KeyboardInterrupt

    from emcee import EnsembleSampler
    from emcee.moves import MHMove

    initial = np.asarray([row["unit"] for row in starts], dtype=np.float64)
    chain_count, dimensions = initial.shape
    scale_rng = np.random.default_rng(_seed(settings["seed"], "mh-scale"))
    reference = _mean_rms(gp, scale_rng.uniform(size=(_SCALE_POINTS, dimensions)))
    center = float(reference.mean())
    scale = float(reference.std())
    if not math.isfinite(center) or not math.isfinite(scale):
        raise ValueError("MH GP mean scale is nonfinite")
    flat = scale <= np.finfo(np.float64).eps * np.abs(reference).max()
    result["rms_scale"] = 0.0 if flat else scale
    result["rms_center"] = center

    def log_prob(points):
        if flat:
            return np.zeros(len(points))
        return (center - _mean_rms(gp, points)) / scale

    sampler = EnsembleSampler(chain_count, dimensions, log_prob, moves=MHMove(_uniform_proposal),
                              vectorize=True)
    sampler.random_state = np.random.RandomState(_seed(settings["seed"], "mh-chain")).get_state()
    prior = list(prior_proposals)
    seen = {tuple(point) for point in initial}
    previous = initial
    # Bound GP-only work if the target is concentrated or valid cuts are scarce.
    max_steps = math.ceil(max(_SCALE_POINTS, _PROPOSALS_PER_EVALUATION * budget) / chain_count)
    result["transition_limit"] = max_steps * chain_count
    proposals = result["proposals"]
    # Independent moves can explore the full box from any starting point, including a single chain.
    for step, state in enumerate(sampler.sample(initial, iterations=max_steps, store=False,
                                                skip_initial_state_check=True), 1):
        if stop_event.is_set():
            raise KeyboardInterrupt
        changed = np.flatnonzero(np.any(state.coords != previous, axis=1))
        previous = state.coords.copy()
        result["proposed_transitions"] += chain_count
        result["accepted_transitions"] += len(changed)
        for chain in changed:
            point = state.coords[chain].tolist()
            key = tuple(point)
            if key in seen:
                continue
            seen.add(key)
            plane = geometry.from_unit(point)
            if plane["geometry_status"] != "ready" or geometry.duplicate(plane, prior) is not None:
                continue
            proposal = {"plane": plane, "proposal_source": "mh", "mh_step": step,
                        "mh_start_trial": starts[chain]["trial_number"]}
            prior.append({**proposal, "trial_number": len(prior) + 1})
            proposals.append(proposal)
            if len(proposals) == budget:
                return result
    return {**result, "reason": "transition_limit_reached"}


def plan_mh_stage(geometry, settings, observations, prior_proposals, *, stop_event):
    gp, fit = fit_final_bo(settings, observations, through_trial=len(prior_proposals),
                           plan_file="mh_plan.json")
    return {**plan_mh(geometry, settings, observations, prior_proposals, gp, stop_event=stop_event),
            "final_fit": fit}
