"""D-GARA-style single overlay injection on the current, live MobileGym screen."""
from pathlib import Path
from bench_env.env.base import Action, ActionType as A
from parl.uitars_gigpo.state_gt import SPEC, DISMISS, CRASH

OVERLAY = Path(__file__).with_name("overlay.js").read_text()


class Intervention:
    def __init__(self, kind, variant, *, verified=False, witness_origin=False):
        self.verified = verified
        self.witness_origin = witness_origin
        self.kind = kind
        spec = SPEC["types"][kind]
        self.args = dict(kind=kind, buttons=list(spec["buttons"]), variant=spec["variants"][variant],
                         dismiss=DISMISS.get(kind))
        self.trace = None
        self.stage = None

    async def inject(self, env):
        origin = await env.get_route()
        if self.witness_origin:
            active = await env.page.evaluate("window.__OS__.getState().activeAppId ?? null")
        if self.kind == CRASH and not origin.get("app"):
            return None
        if not await env.page.evaluate(OVERLAY, self.args):
            return None
        self.stage = "dialog"
        self.trace = dict(origin=origin, events=[])
        if self.witness_origin:
            self.trace["origin_active"] = active
        obs = await env._get_observation(include_state=False)
        if not await env.page.evaluate("window.__parl.visible()"):
            return None
        return obs

    @staticmethod
    async def _marker(env):
        return await env.page.evaluate("""() => {
            const p = window.__SIM__.getState().os.preferences;
            const k = 'os_recents_closed_app';
            return [Object.hasOwn(p, k), p[k] ?? null];
        }""")

    async def step(self, env, action, step):
        if not self.stage:
            return await env.step(action)
        before = self.stage
        witness = self.verified and self.kind == CRASH and before == "dialog"
        if witness:
            prior = await self._marker(env)
        kind = action.action_type
        executed = action
        if before != "closed":
            status = await env.page.evaluate("() => { __parl.begin(); return __parl.state.stage }")
            if status == "closed":
                # A simulated update may have completed while vLLM was decoding.
                executed = Action(A.NOOP, {})
            elif kind == A.CLICK:
                # The simulator tap helper targets the shadow host. Native browser hit-testing
                # dispatches to the visible button inside our modal.
                point = action.data.get("point")
                if point is not None:
                    x, y = env._p2c(*env._parse_point(point))
                    await env.page.touchscreen.tap(x, y)
                executed = Action(A.NOOP, {})
            elif kind == A.BACK:
                await env.page.evaluate("__parl.back()")
                executed = Action(A.NOOP, {})
            elif kind == A.HOME:
                await env.page.evaluate("__parl.home()")
            elif kind not in (A.WAIT, A.CLICK, A.ANSWER, A.COMPLETE, A.ABORT, A.INFO):
                # Block keyboard, navigation and gestures that would otherwise bypass the modal.
                executed = Action(A.NOOP, {})
        result = await env.step(executed)
        if before == "closed":
            event = dict(stage="closed", event="outside", button=None)
        else:
            event = await env.page.evaluate("window.__parl.state")
        if witness and event["event"] == "crash":
            event["marker_before"] = prior
            event["marker_after"] = await self._marker(env)
        self.stage = event.pop("stage")
        active = await env.page.evaluate("window.__OS__.getState().activeAppId ?? null")
        self.trace["events"].append(dict(step=step, before=before, after=self.stage,
                                         action=kind.value, active_app=active,
                                         route=result.observation.route, **event))
        return result
