"""
coarse_step_train.py
====================
Does the gated > vanilla RNN gap come from SEQUENCE LENGTH? One model step is
~3.79 ms, so a reach is 89 steps and a 50 ms delay 13 steps -- long for a tanh
RNN to carry information through. Here every network is retrained with a time
step K times coarser: inputs and muscle targets subsampled by K, the prep period
and go cue rescaled to the same physical length (PREP 20 -> 20 // K steps), and
the delay converted with the new step (50 ms = 7 steps at K=2 (53 ms), 3 steps
at K=4 (45 ms)).

Everything else is arch_cue_train.py unchanged (split, scaler, widths, optimiser,
LR schedule, clipping, early stopping, seeds): this script patches its globals
and runs its main().

Outputs: arch_{fb50only,cue}_dt{K}_{tag}_seed{N}.pt, arch_{...}_dt{K}_seeds.json
Run:     cd scripts/mouse_data && conda run -n myosuite python coarse_step_train.py --factor 4
             --n-seeds 20 [--delay-ms 50 --no-cue] [--archs ...]   (other flags as arch_cue_train.py)
"""
from __future__ import annotations

import sys

import arch_cue_train as act

FINE = dict(PREP=act.PREP, GO_WIDTH=act.GO_WIDTH, STEP_MS=act.STEP_MS)


def coarsen(k):
    """Patch arch_cue_train for a K-times coarser time step."""
    act.PREP = FINE["PREP"] // k
    act.GO_WIDTH = max(1, round(FINE["GO_WIDTH"] / k))
    act.STEP_MS = FINE["STEP_MS"] * k
    load = act.load_reaches_by_mouse
    act.load_reaches_by_mouse = lambda **kw: {
        m: {g: tuple(a[::k] for a in v) for g, v in d.items()} for m, d in load(**kw).items()}
    tag_of = act.tag_of
    act.tag_of = lambda delay_ms, no_cue=False: f"{tag_of(delay_ms, no_cue)}_dt{k}"


if __name__ == "__main__":
    i = sys.argv.index("--factor")
    k = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    coarsen(k)
    print(f"time step x{k}: {act.STEP_MS:.2f} ms, prep {act.PREP} steps, go {act.GO_WIDTH} steps")
    act.main()
