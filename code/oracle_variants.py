"""Oracle variants for the team project (the original oracle.py is imported unchanged).

  plain  same as oracle.py (control group, new layout seeds)
  B1     corrective alignment (DART-style): near the grasp the executed arm targets get a smooth TCP
         offset (up to noise_mm); the recorded action stays the clean oracle target, so it corrects the offset
  B2     recovery: an unrecorded missed grasp (empty close next to the object, then a random part of the
         lift/carry) comes first; recording starts in that state and shows open, return, re-grasp
  W      same as plain; the collector widens the task-object layout ranges (training demos only)
  A      larger goal margins: T4 pulls the drawer further, T2 pinches deeper

All randomness comes from numpy default_rng([seed, 7, task number]); one layout seed gives one demonstration.
"""
import numpy as np
import pinocchio as pin

import oracle as O

B2_TASKS = ("T1", "T2", "T3", "T8", "T9", "T10")   # plans that begin with a grasp of a free object
A_TASKS = ("T2", "T4")
CARRY_GOAL = {"T1": "plate", "T2": "plate", "T3": "basket", "T8": "back_bowl", "T10": "basket"}


class VariantOracle(O.Oracle):
    def __init__(self, env, variant, seed, noise_mm=30.0):
        self.variant, self.noise_m = variant, noise_mm / 1000.0
        self.rng = np.random.default_rng([seed, 7, int(env.task[1:])])
        self.recording = variant != "B2"      # B2 starts recording after the missed grasp
        self.move_goal, self.amp, self.offset_dir, self.offset_stage = None, 0.0, np.zeros(3), None
        self.missed = None
        super().__init__(env)
        if variant == "B2":
            if env.task not in B2_TASKS:
                raise ValueError(f"B2 is not defined for {env.task}")
            self.plan = self._with_miss(O.PLANS[env.task])
        elif variant == "A":
            if env.task not in A_TASKS:
                raise ValueError(f"A is not defined for {env.task}")
            self.plan = {"T2": plan_T2_deep, "T4": plan_T4_far}[env.task](self)

    def move(self, side, p, R=None, **kw):
        self.move_goal = (side, np.asarray(p, dtype=float))
        yield from super().move(side, p, R, **kw)

    def tcp(self, side):
        """Arrival checks ignore the injected offset, so B1 keeps the timing of the plain oracle."""
        p, R = super().tcp(side)
        if self.variant == "B1" and self.move_goal is not None and self.move_goal[0] == side:
            p = p - self.amp * self.offset_dir
        return p, R

    # ------------------------------------------------------------------ B1
    def execution_noise(self, q):
        """Joint offset (18,) added to the executed command only. Needs fk(q) of this step (Jacobian)."""
        out = np.zeros(len(self.env.names))
        if self.variant != "B1" or self.move_goal is None:
            return out
        side, goal = self.move_goal
        stage = self.stage
        left = float(np.linalg.norm(self.desired[side][0] - goal))  # commanded path still to go
        if stage.endswith("approach") and left < 0.15:
            want = 1.0
            if self.offset_stage != stage:  # new offset for each grasp
                self.offset_stage = stage
                th, m = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(0.3, 1.0) * self.noise_m
                self.offset_dir = np.array([m * np.cos(th), m * np.sin(th), self.rng.uniform(-0.2, 0.2) * m])
        elif stage.endswith("pregrasp") and left > 0.04:
            want = 1.0
        else:
            want = 0.0  # last 4 cm of the descent and everything after: no offset
        self.amp += 0.25 * (want - self.amp)
        if self.amp < 0.02 and want == 0.0:
            self.amp = 0.0
            return out
        ids = self.env.arms[side]
        J = pin.getFrameJacobian(self.env.model.model, self.env.model.data, self.env.model.frame[side],
                                 pin.LOCAL_WORLD_ALIGNED)[:, self.env.qidx[ids]]
        v = np.r_[self.amp * self.offset_dir, 0, 0, 0]
        out[ids] = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), v)
        return out

    # ------------------------------------------------------------------ B2
    def _with_miss(self, plan):
        side = "left"
        obj = {"T1": "bowl", "T2": "bowl", "T3": "ketchup", "T8": "middle_bowl", "T9": "bowl", "T10": "alphabet_soup"}[self.task]
        c = self.env.object_center(obj)
        R = O.ready_R(self, side) if self.task == "T2" else O.vertical(self, side, [1.0, 0.0, 0.0])
        # hover beside/above the object: fingers close on air, the object stays (mostly) untouched
        th, r, dz = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(0.0, 0.03), self.rng.uniform(0.02, 0.05)
        base = np.array([c[0] - (0.085 if obj in ("bowl", "middle_bowl") and self.task != "T10" else 0.0), c[1], c[3]])
        miss = base + np.array([r * np.cos(th), r * np.sin(th), dz])
        yield from self.move(side, miss + 0.08 * O.UP, R, stage="miss:approach")
        yield from self.move(side, miss, R, speed=0.08, stage="miss:descend")
        yield from self.grip(side, True, 0.8, stage="miss:close")
        yield from self.move(side, miss + 0.12 * O.UP, R, speed=0.10, stage="miss:lift")
        frac = float(self.rng.uniform(0.0, 1.0))
        goal = CARRY_GOAL.get(self.task)
        g_xy = self.env.object_center(goal)[:2] if goal else np.array([0.50, 0.12])  # T9: in front of the cabinet
        here = self.desired[side][0]
        there = np.r_[here[:2] + frac * (g_xy - here[:2]), here[2] + 0.05]
        yield from self.move(side, there, R, stage="miss:carry")
        self.missed = {"offset": (miss - base).round(4).tolist(), "carry_fraction": round(frac, 3)}
        self.recording = True
        yield from self.grip(side, False, 0.6, stage="recover:open")
        yield from plan(self)


def make(env, variant, seed, noise_mm=30.0):
    return VariantOracle(env, variant, seed, noise_mm)


# ------------------------------------------------------------------ A
A_PULL, A_DEPTH = 0.17, 0.012   # oracle.py: T4 pull 0.14 m, T2 pinch depth 0.003 m


def plan_T4_far(o):
    yield from O.pull_drawer(o, "left", "Drawer001", pull=A_PULL)
    yield from o.home("left")


def plan_T2_deep(o):
    plate, bowl = o.env.object_center("plate"), o.env.object_center("bowl")
    rim = O.size_of(o, "bowl")[0] / 2 - 0.006
    rest = np.array([plate[0], plate[1], plate[3] + (bowl[3] - bowl[2])])
    yield from O.pinch_rim_plan(o, "left", "bowl", rest, rim=rim, depth=A_DEPTH)
    yield from o.home("left")
