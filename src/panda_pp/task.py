"""Pick-and-place state machine with retries.

    HOME -> PLAN -> PREGRASP -> APPROACH -> CLOSE -> LIFT -> TRANSPORT -> LOWER
         -> RELEASE -> RETREAT -> RETURN -> DONE

Every state has one handler that returns the next state. A handler that cannot continue
raises AttemptFailure: no plan, nothing between the fingers, or object lost on the way. The
task then opens the gripper, moves up, reads the object pose again and plans anew with the
next grasp candidate, at most max_retries times.

The whole cycle is planned before the arm moves, so a grasp is only chosen if the object can
also be placed with it.
"""

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import ik
from .collision import FINGER_FINGER, FINGER_OBJECT, OBJECT_TABLE, CollisionChecker
from .grasp import Grasp, fits_gripper, grasp_candidates, top_grasp
from .planning import PlanResult, Trajectory
from .planning.cartesian import plan_line
from .planning.free_motion import plan_free_motion
from .planning.time_param import LinePath, parametrize
from .scene import build_model

# Contacts each phase needs. Everything else is recorded as unexpected and fails the run.
# Fingers that close on nothing meet each other; that is an empty grasp, not a collision.
ALLOWED = {
    "HOME": {OBJECT_TABLE},
    "PREGRASP": {OBJECT_TABLE},
    "APPROACH": {OBJECT_TABLE, FINGER_OBJECT},
    "CLOSE": {OBJECT_TABLE, FINGER_OBJECT, FINGER_FINGER},
    "LIFT": {OBJECT_TABLE, FINGER_OBJECT},
    "TRANSPORT": {FINGER_OBJECT},
    "LOWER": {OBJECT_TABLE, FINGER_OBJECT},
    "RELEASE": {OBJECT_TABLE, FINGER_OBJECT},
    "RETREAT": {OBJECT_TABLE, FINGER_OBJECT},
    "RETURN": {OBJECT_TABLE},
    "RECOVER": {OBJECT_TABLE, FINGER_OBJECT, FINGER_FINGER},
}
FREE_MOTIONS = ("PREGRASP", "TRANSPORT", "RETURN")
UP = np.array([0.0, 0.0, 1.0])
TABLE_SIZE, TABLE_POS = (1.3, 1.4, 0.05), (0.35, 0.0, -0.025)  # as in models/scene.xml


def box_row(size, pos, yaw):
    """A standing box as the trajectory optimiser wants it."""
    return np.array([*pos, np.cos(yaw), np.sin(yaw), *(np.asarray(size) / 2)])


class AttemptFailure(Exception):
    pass


@dataclass
class TaskResult:
    seed: int
    success: bool
    reason: str
    failed_in: str
    metrics: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)  # (state, reason) of every failed attempt


@dataclass
class Candidate:
    """A grasp for which all straight segments of the cycle exist."""
    grasp: Grasp
    lines: dict[str, Trajectory]
    cost: float


class PickPlaceTask:
    def __init__(self, sim, robot, scene, cfg, stage=1, method="A+", optimizer=None):
        """method: how the motions to the object and to the target are planned, see
        planning/free_motion.py. The way home always uses A+."""
        self.sim, self.robot, self.scene, self.cfg = sim, robot, scene, cfg
        self.settings = cfg["stages"][stage]
        self.method, self.optimizer = method, optimizer
        self.checker = CollisionChecker(
            build_model(scene, cfg, cfg["collision"]["model_margin"]), robot, cfg, scene.size)
        self.rng = np.random.default_rng(scene.seed)
        self.plans: dict[str, Trajectory] = {}
        self.grasp = None
        self.tried = set()
        self.failed_attempts = []
        self.grasp_time = self.motion_time = 0.0
        self.motion_info = {}
        self.state = "HOME"
        self.handlers = {
            "HOME": self._home, "PLAN": self._plan, "PREGRASP": self._pregrasp,
            "APPROACH": self._approach, "CLOSE": self._close, "LIFT": self._lift,
            "TRANSPORT": self._transport, "LOWER": self._lower, "RELEASE": self._release,
            "RETREAT": self._retreat, "RETURN": self._return,
        }

    def run(self) -> TaskResult:
        reason = failed_in = ""
        while self.state != "DONE":
            try:
                self.state = self.handlers[self.state]()
            except AttemptFailure as e:
                self.failed_attempts.append((self.state, str(e)))
                if len(self.failed_attempts) > self.settings["max_retries"]:
                    reason, failed_in = str(e), self.state
                    break
                self._recover()
                self.state = "PLAN"
        if not reason:
            reason = self._verdict()
            failed_in = "FINAL CHECK" if reason else ""
        if self.sim.unexpected:
            contacts = ", ".join(f"{pair} in {phase}" for phase, pair in self.sim.unexpected)
            reason = "; ".join(filter(None, [reason, f"unexpected contact: {contacts}"]))
            failed_in = failed_in or next(iter(self.sim.unexpected))[0]
        return TaskResult(self.scene.seed, not reason, reason, failed_in, self._metrics(),
                          self.failed_attempts)

    # --- planning ---

    def _limits(self, carrying):
        scale = self.cfg["motion"]["scale_carry" if carrying else "scale_free"]
        return scale * self.robot.v_max, scale * self.robot.a_max

    def _plan(self):
        start = time.perf_counter()
        obj_pos, obj_R = self.sim.object_pose()
        try:
            candidate = self._choose_grasp(obj_pos, obj_R)
        finally:
            self.grasp_time += time.perf_counter() - start
        self.tried.add(candidate.grasp.name)
        self.grasp = candidate.grasp
        self.plans = dict(candidate.lines)
        start = time.perf_counter()
        try:
            self._plan_free_motions(obj_pos, obj_R)
        finally:
            self.motion_time += time.perf_counter() - start
        return "PREGRASP"

    def _choose_grasp(self, obj_pos, obj_R) -> Candidate:
        """Feasible untried candidate with the lowest cost."""
        if np.degrees(np.arccos(np.clip(obj_R[2, 2], -1, 1))) > self.cfg["success"]["max_tilt_deg"]:
            raise AttemptFailure("object has fallen over")
        size = self.scene.size
        grasps = grasp_candidates(size, self.cfg) if self.settings["all_grasps"] else [top_grasp(size)]
        if all(g.name in self.tried for g in grasps):
            self.tried.clear()
        feasible, rejected = [], Counter()
        for grasp in grasps:
            if grasp.name in self.tried:
                continue
            try:
                feasible.append(self._evaluate(grasp, obj_pos, obj_R))
            except AttemptFailure as e:
                rejected[str(e)] += 1
        if not feasible:
            raise AttemptFailure("no feasible grasp: " + ", ".join(
                f"{reason} ({n}x)" for reason, n in rejected.most_common()))
        return min(feasible, key=lambda c: c.cost)

    def _evaluate(self, grasp, obj_pos, obj_R) -> Candidate:
        """Find IK solutions and straight segments for the pick and the place.

        cost = joint distance of the two large motions
             + limit_weight * (how close the four key poses come to a joint limit, 0 to 1)
        """
        if not fits_gripper(grasp, self.cfg):
            raise AttemptFailure("object too wide")
        m, checker = self.cfg["motion"], self.checker
        up = m["pregrasp_height"] * UP
        q_now = self.sim.q_des

        def stand():
            checker.set_object_pose(obj_pos, obj_R)

        def hold():
            checker.attach_object(*grasp.object_in_tcp(), grasp.width)

        stand()
        p, R = grasp.tcp_pose(obj_pos, obj_R)
        q_pre, approach = self._reach_down("pregrasp", p + up, R, q_now, False)
        hold()
        lift = self._line("lift", approach.q[-1], up, True)
        target = self.scene.target_pos + m["place_clearance"] * UP
        p, R = grasp.tcp_pose(target, self.scene.target_R)
        q_place, lower = self._reach_down("pre-place", p + up, R, lift.q[-1], True)
        checker.set_object_pose(self.scene.target_pos, self.scene.target_R)
        retreat = self._line("retreat", lower.q[-1], up, False)

        robot = self.robot
        middle, half = (robot.q_max + robot.q_min) / 2, (robot.q_max - robot.q_min) / 2
        key_poses = np.array([q_pre, approach.q[-1], q_place, lower.q[-1]])
        limit_use = np.abs((key_poses - middle) / half).max()
        cost = (np.linalg.norm(q_pre - q_now) + np.linalg.norm(q_place - lift.q[-1])
                + self.cfg["grasp"]["limit_weight"] * limit_use)
        lines = {"APPROACH": approach, "LIFT": lift, "LOWER": lower, "RETREAT": retreat}
        return Candidate(grasp, lines, float(cost))

    def _reach_down(self, name, p, R, q_from, carrying):
        """Configuration at pose (p, R), close to q_from, with a valid straight descent."""
        c, reason = self.cfg["grasp"], f"{name}: no collision-free IK"
        down = -self.cfg["motion"]["pregrasp_height"] * UP
        for _ in range(c["ik_rounds"]):  # new random seeds in every round
            solutions = ik.solve_multi(self.robot, p, R, q_from, self.cfg, self.rng,
                                       is_valid=self.checker.is_free)
            for q in solutions[:c["ik_solutions"]]:
                try:
                    return q, self._line(f"{name} descent", q, down, carrying)
                except AttemptFailure as e:
                    reason = str(e)
        raise AttemptFailure(reason)

    def _line(self, name, q, displacement, carrying):
        res = plan_line(self.robot, q, displacement, *self._limits(carrying), self.sim.dt, self.cfg)
        if not res.success:
            raise AttemptFailure(f"{name}: {res.reason.split(' at ')[0]}")
        if self.checker.trajectory_collisions(res.trajectory, "line", stride=10):
            raise AttemptFailure(f"{name}: collision")
        return res.trajectory

    def _plan_free_motions(self, obj_pos, obj_R):
        """The object counts as a further obstacle while it stands somewhere."""
        p, checker = self.plans, self.checker
        self.motion_info = {}
        boxes = [box_row(b.size, b.pos, b.yaw) for b in self.scene.obstacles]
        boxes.append(box_row(TABLE_SIZE, TABLE_POS, 0.0))
        yaw = np.arctan2(obj_R[1, 0], obj_R[0, 0])
        checker.set_object_pose(obj_pos, obj_R)
        p["PREGRASP"] = self._free_motion("PREGRASP", self.sim.q_des, p["APPROACH"].q[0], False,
                                          [*boxes, box_row(self.scene.size, obj_pos, yaw)])
        checker.attach_object(*self.grasp.object_in_tcp(), self.grasp.width)
        p["TRANSPORT"] = self._free_motion("TRANSPORT", p["LIFT"].q[-1], p["LOWER"].q[0], True, boxes)
        checker.set_object_pose(self.scene.target_pos, self.scene.target_R)
        p["RETURN"] = self._free_motion("RETURN", p["RETREAT"].q[-1], self.robot.home_q, False)

    def _free_motion(self, phase, q0, q1, carrying, boxes=()):
        limits = self._limits(carrying)
        if self.settings["planner"] == "direct":
            hit = self.checker.path_collisions([q0, q1])
            res = (PlanResult(False, reason=f"direct motion too close ({', '.join(sorted(hit))})")
                   if hit else
                   PlanResult(True, parametrize(LinePath(q0, q1), *limits, self.sim.dt)))
        else:
            payload = ((self.scene.mass, self.grasp.object_in_tcp()[0]) if carrying
                       else (0.0, np.zeros(3)))
            res = plan_free_motion(self.checker, self.robot, q0, q1, *limits, self.sim.dt,
                                   self.rng, self.cfg, "A+" if phase == "RETURN" else self.method,
                                   self.optimizer, np.array(boxes), payload)
            res.info["planning_time"] = res.planning_time
        self.motion_info[phase] = res.info
        if not res.success:
            raise AttemptFailure(f"{phase}: {res.reason}")
        return res.trajectory

    # --- execution ---

    def _follow(self, phase):
        self.sim.follow(self.plans[phase], phase, ALLOWED[phase])
        self.sim.hold(self.cfg["motion"]["settle_time"], phase, ALLOWED[phase])

    def _check_held(self):
        """The object is lost if the fingers closed further or it moved in the TCP frame."""
        width_ok = self.sim.gripper.grasp_state(self.sim.width, self.grasp.width) == "held"
        shift = np.linalg.norm(self.sim.object_in_tcp() - self.held_at)
        if not width_ok or shift > self.cfg["success"]["drop_distance"]:
            raise AttemptFailure(f"object lost (width {self.sim.width * 1e3:.1f} mm, "
                                 f"moved {shift * 1e3:.1f} mm in the gripper)")

    def _recover(self):
        """Back to a state from which planning can start: gripper open, hand above the table."""
        if self.state in ("HOME", "PLAN"):
            return  # the arm has not moved
        allowed = ALLOWED["RECOVER"]
        self.sim.open_gripper("RECOVER", allowed)
        if self.state in ("APPROACH", "CLOSE", "LOWER"):
            up = self.cfg["motion"]["pregrasp_height"] * UP
            res = plan_line(self.robot, self.sim.q_des, up, *self._limits(False), self.sim.dt, self.cfg)
            if res.success:
                self.sim.follow(res.trajectory, "RECOVER", allowed)
        self.sim.hold(self.cfg["motion"]["settle_time"], "RECOVER", allowed)

    def _home(self):
        self.sim.hold(self.cfg["motion"]["settle_time"], "HOME", ALLOWED["HOME"])
        return "PLAN"

    def _pregrasp(self):
        self._follow("PREGRASP")
        return "APPROACH"

    def _approach(self):
        self._follow("APPROACH")
        return "CLOSE"

    def _close(self):
        self.sim.close_gripper("CLOSE", ALLOWED["CLOSE"])
        state = self.sim.gripper.grasp_state(self.sim.width, self.grasp.width)
        if state != "held":
            raise AttemptFailure(f"grasp {state} (width {self.sim.width * 1e3:.1f} mm)")
        self.held_at = self.sim.object_in_tcp()
        return "LIFT"

    def _lift(self):
        self._follow("LIFT")
        self._check_held()
        return "TRANSPORT"

    def _transport(self):
        self._follow("TRANSPORT")
        self._check_held()
        return "LOWER"

    def _lower(self):
        self._follow("LOWER")
        return "RELEASE"

    def _release(self):
        self.sim.open_gripper("RELEASE", ALLOWED["RELEASE"])
        return "RETREAT"

    def _retreat(self):
        self._follow("RETREAT")
        return "RETURN"

    def _return(self):
        self._follow("RETURN")
        return "DONE"

    # --- evaluation ---

    def _comparison(self):
        """Totals over the motions to the object and to the target, which the methods plan."""
        info = [self.motion_info.get(p, {}) for p in ("PREGRASP", "TRANSPORT")]
        if not all("duration" in i for i in info):
            return {}
        out = {f"compared_{k}": float(sum(i[k] for i in info))
               for k in ("length", "duration", "smoothness", "planning_time")}
        # Known before any method starts: grasp, IK and obstacles decide it, not the method
        out["compared_blocked"] = sum(not i["direct"] for i in info)
        optimised = {p: i["trajopt"] for p, i in self.motion_info.items() if "trajopt" in i}
        if optimised:
            out["optimised"] = sum(not t["failure"] for t in optimised.values())
            out["fallbacks"] = "; ".join(f"{p}: {t['failure']}" for p, t in optimised.items()
                                         if t["failure"])
        return out

    def _placement(self):
        pos, R = self.sim.object_pose()
        error = float(np.linalg.norm((pos - self.scene.target_pos)[:2]))
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        return error, tilt

    def _verdict(self):
        """Empty string if the placement meets every success criterion, else the reason."""
        c = self.cfg["success"]
        error, tilt = self._placement()
        problems = []
        if self.sim.object_speed() > c["max_speed"]:
            problems.append("object still moving")
        if error > c["max_position_error"]:
            problems.append(f"placed {error * 1e3:.1f} mm off target")
        if tilt > c["max_tilt_deg"]:
            problems.append(f"object tilted by {tilt:.0f} deg")
        return "; ".join(problems)

    def _metrics(self):
        error, tilt = self._placement()
        tr = self.sim.tracking()
        free = np.isin(tr["phase"], FREE_MOTIONS)
        dev = tr["arm_dev"][np.isin(tr["arm_dev_phase"], FREE_MOTIONS)]
        states = zip(*(tr[k][free][::10] for k in ("q", "fingers", "object")))
        clearance = (min((self.checker.obstacle_clearance(*state) for state in states),
                         default=np.inf) if self.scene.obstacles else np.inf)
        info = [self.motion_info[p] for p in FREE_MOTIONS if self.motion_info.get(p)]
        return {
            "place_error_mm": error * 1e3,
            "tilt_deg": tilt,
            "attempts": len(self.failed_attempts) + (self.state == "DONE"),
            "grasp": self.grasp.name if self.grasp else "",
            "grasp_time_s": self.grasp_time,
            "motion_time_s": self.motion_time,
            "planning_time_s": self.grasp_time + self.motion_time,
            "blocked_motions": sum(not i["direct"] for i in info),
            "rrt_iterations": sum(i["iterations"] for i in info),
            "corners": sum(i.get("corners", 0) for i in info),
            "stops": sum(i.get("stops", 0) for i in info),
            "hit_time_limit": any(i["hit_time_limit"] for i in info),
            **self._comparison(),
            "min_clearance_mm": clearance * 1e3,  # measured; 200 means 20 cm or more
            "task_time_s": float(tr["t"][-1]),
            "max_tcp_error_free_mm": float(tr["tcp_err"][free].max() * 1e3) if free.any() else 0.0,
            "max_tcp_error_line_mm": float(tr["tcp_err"][~free].max() * 1e3),
            "max_arm_deviation_free_mm": float(dev.max() * 1e3) if dev.size else 0.0,
            "max_joint_error_mrad": (np.abs(tr["q_err"]).max(0) * 1e3).tolist(),
            "max_torque_ratio": float((np.abs(tr["tau"]) / self.robot.tau_max).max()),
        }
