"""One color per run name, the same in every figure."""

COLORS = {"ppo": "C0", "td3": "C1", "td3_big": "C2", "bptt_h10": "C3", "bptt_h5": "C4", "bptt_h25": "C5", "bptt_h50": "C6"}


def color(run, i=0):
    return COLORS.get(run, f"C{7 + i % 3}")
