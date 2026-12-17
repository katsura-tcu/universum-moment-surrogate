"""Pause the normal --full budget run *between* complete draws on a limited work shift.

All 520 keys remain in the original manifest, order and timing rules. No partial
averages are computed. Resume with the unchanged run_budget.py --full.
"""
import argparse
import sys
import run_budget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through-draw", type=int, choices=range(7,27), required=True)
    last = p.parse_args().through_draw
    standard_job = run_budget.jobs.guarded
    root = run_budget.d.HERE / "budget" / "runs"
    expected = (last-6)*26

    def boundary(job):
        _, args, _ = job
        draw = args[4]
        if draw > last:
            saved = len(list(root.glob("*.json")))
            assert saved == expected
            print(f"Paused between draws at {saved}/520. No group estimates. Resume with run_budget.py --full.",flush=True)
            raise SystemExit(0)
        return standard_job(job)

    sys.argv = ["run_budget.py","--full"]
    run_budget.jobs.guarded = boundary
    run_budget.main()


if __name__=="__main__":
    main()

