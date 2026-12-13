"""Experimental batched GPU match orchestration."""

import sys

import torch

from gpu_decision_step import decision_step
from gpu_game import complete_round
from gpu_observation import observation_extents, observation_limits
from gpu_round_rules import round_winners


def _match_status(state, stages, trait_slots=None):
    """Reduce per-game status to five rows while retaining phase masks on device."""
    dtype = state["stage"].dtype
    active = ((state["stage"].unsqueeze(-1) == stages) &
              ~(state["game_finished"] | state["error"]).unsqueeze(-1))
    extents = torch.stack(observation_extents(state), dim=-1)
    phase_extents = torch.where(active.unsqueeze(-1), extents.unsqueeze(1),
                                torch.zeros_like(extents).unsqueeze(1)).amax(dim=0)
    phases = torch.cat((active.any(dim=0).to(dtype).unsqueeze(-1), phase_extents), dim=-1)
    zero = stages[1]
    trait_extent = zero
    if trait_slots is not None:
        occupied = (state["trait_ids"] != 0).flatten(0, 2).any(dim=0)
        trait_extent = torch.where(occupied, trait_slots, 0).amax()
    overall = torch.stack((state["error"].any().to(dtype),
                           state["game_finished"].all().to(dtype), trait_extent, zero))
    return torch.cat((overall.unsqueeze(0), phases), dim=0), active


@torch.no_grad()
def play_games(state, catalog, model, max_steps, sample=False, recorder=None):
    """Run initialized games to completion using one compact status sync per step."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if recorder is not None:
        invalid_recording = state["game_finished"] | (state["round"] != 1)
        if invalid_recording.any().item():
            raise ValueError("recording requires unfinished games from their first round")
    device = state["animal_mask"].device
    batch = state["passed"].shape[0]
    stages = torch.tensor((2, 0, 1, 4), dtype=state["stage"].dtype, device=device)
    trait_slots = (torch.arange(1, state["trait_ids"].shape[-1] + 1,
                                dtype=stages.dtype, device=device)
                   if recorder is not None else None)
    winners = round_winners(state["scores"], state["discard_mask"])
    winners = winners & state["game_finished"].unsqueeze(-1)

    def read_status():
        summary, active = _match_status(state, stages, trait_slots)
        return summary.cpu().tolist(), active

    for step in range(max_steps):
        status, active = read_status()
        if status[0][0]:
            raise RuntimeError("GPU match contains an invalid state or failed transition")
        if status[0][1]:
            return state, winners
        if status[1][0]:
            ending = active[:, 0]
            state, current, _, _ = complete_round(state, catalog, ending)
            if recorder is not None:
                recorder.round(state, ending)
            winners = winners | current
            continue
        for position, phase in enumerate(("development", "feeding", "defense"), start=1):
            phase_status = status[position + 1]
            if not phase_status[0]:
                continue
            limits = observation_limits(state, phase_status[1:])
            # New phase entrants wait for the next snapshot with matching limits.
            enabled = active[:, position]
            dice = (torch.randint(1, 7, (batch, 2), device=device).to(torch.float32)
                    if phase == "development" else None)
            roll = (torch.randint(1, 7, (batch,), device=device).to(torch.float32)
                    if phase == "defense" else None)
            before = state
            try:
                state, _, _, error, _, choice = decision_step(
                    state, model, phase, enabled, dice, roll, sample=sample, limits=limits,
                    pair_limit=int(phase_status[3]))
            except UnicodeDecodeError as exc:
                players = state["animal_mask"].shape[1]
                exc.add_note(f"GPU match: players={players}, batch={batch}, "
                             f"step={step + 1}, phase={phase}, limits={limits}")
                if sys.platform == "win32" and device.type == "privateuseone":
                    exc.add_note("DirectML native message: " +
                                 exc.object.decode("mbcs", errors="backslashreplace"))
                raise
            if recorder is not None:
                recorder.decision(before, phase, enabled, choice, limits,
                                  trait_extent=int(status[0][2]))
    final_status, active = read_status()
    if final_status[0][0]:
        raise RuntimeError("GPU match contains an invalid state or failed transition")
    if final_status[0][1]:
        return state, winners
    if final_status[1][0]:
        ending = active[:, 0]
        state, current, _, _ = complete_round(state, catalog, ending)
        if recorder is not None:
            recorder.round(state, ending)
        winners = winners | current
        final_status, _ = read_status()
        if final_status[0][0]:
            raise RuntimeError("GPU match contains an invalid state or failed transition")
        if final_status[0][1]:
            return state, winners
    raise RuntimeError(f"GPU match did not finish within {max_steps} steps")
