"""Repeat the D2 solo measurement to a new file, keeping all four D2 budgets fixed."""
import builtins
import run_timing as timer


def block_progress(*args, **kwargs):
    builtins.print(*args, **kwargs)
    if args and str(args[0]).startswith("timing block "):
        print("HUB_PROGRESS", args[0].split()[-1], "D3 timing blocks", flush=True)


if __name__ == "__main__":
    timer.solo()
    calibration = timer.verify()
    assert calibration["cpu"] == sorted(timer.os.sched_getaffinity(0))
    timer.PATH = timer.d.HERE / "d3_timing.json"
    timer.print = block_progress
    timer.measure()
    result = timer.verify()
    assert (result["warm"], result["width"], result["blocks"]) == (20, 200, 5)
    print("HUB_PROGRESS 1/1 Verified D3 timing. Budgets remain in timing_v2.json.")

