from pathlib import Path

import numpy as np

for name in ("cascade", "soft"):
    path = Path(__file__).parent / "results" / name / "metrics.npz"
    if not path.exists():
        print(f"[{name}] no metrics.npz - test hasn't been run yet (python test_model.py)")
        continue
    data = np.load(path)
    errors = data["errors"]
    solve_times = data["solve_times"]
    n_mpc = int(data["mpc_steps"])
    print(
        f"[{name}] steps: {len(errors)}, final error: {errors[-1]:.3f} m, "
        f"max error: {np.max(errors):.3f} m, mean error: {np.mean(errors):.3f} m, "
        f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, "
        f"max: {1000 * np.max(solve_times):.1f} ms "
        f"(pure solve, over {n_mpc}/{len(errors)} MPC steps)"
    )
