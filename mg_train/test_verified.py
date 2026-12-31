"""Browser environment unit checks: python -m unittest mg_train.test_verified."""
import unittest
from types import SimpleNamespace
from bench_env.env.base import ActionType as A, Observation
from .sample import agent_for
from .verdict import KEY, advanced_goal, partial_checks, remove_injected_write


class VerifiedBrowserTest(unittest.TestCase):
    def test_bounded_actions(self):
        agent = agent_for("ui-tars", "ui-tars", "test", verified=True)
        def action(text):
            return agent.parse_response("Thought: test\nAction: " + text)
        for raw in ["click(start_box='（121，550）')", "click(start_box='(121,550)",
                    "click(point='<point>121 550</point>')"]:
            self.assertEqual(action(raw).data["point"], [166, 345])
        drag = action("drag(start_box='(121,550)', end_box='(200,1450)')")
        self.assertEqual(drag.action_type, A.DRAG)
        self.assertEqual(drag.data, action("drag(start_point='<point>121 550</point>', "
                                           "end_point='<point>200 1450</point>')").data)
        for raw in ["click()", "click(point='(-1,35)')", "click(point='(1000,45)')",
                    "click(point='(120,24)',start_box='(42,52)')", "drag(start_box='(122,44)')",
                    "drag(start_box='(122,44)',end_box='(122,44)')", "click(point='(1,2)') extra"]:
            self.assertEqual(action(raw).action_type, A.NOOP)
        self.assertEqual(action("type(content='（123，5）')").data["value"], "（123，5）")

    def test_crash_exception_narrow_and_nonmutating(self):
        def obs(prefs):
            return Observation(screenshot_bytes=b"", state={"os":{"preferences":prefs}}, route={}, step_idx=1)
        start, end = obs({}), obs({KEY:"weather","wifi":True})
        event = dict(event="crash", button="Close app", action="CLICK", active_app=None,
                     marker_before=[False,None], marker_after=[True,"weather"])
        trace = dict(origin=dict(app="weather"), events=[event])
        p = SimpleNamespace(kind="app_crash_forced",trace=trace)
        fixed = remove_injected_write(start,end,p)
        self.assertEqual(fixed.state["os"]["preferences"], {"wifi":True})
        self.assertIn(KEY,end.state["os"]["preferences"])
        for change in (dict(event="exit"),dict(marker_before=[True,"sms"]),dict(marker_after=None),
                       dict(active_app="weather"),dict(action="HOME")):
            trace["events"] = [{**event, **change}]
            self.assertIs(remove_injected_write(start,end,p),end)

    def test_submission_alone_or_unchanged_state_is_not_progress(self):
        result = SimpleNamespace(clean=True, success=False, issues=[
            dict(field="answer_sheet.one",passed=False,actual=""),
            dict(field="answer_sheet.two",passed=False,actual=""),
            dict(field="answer_sheet.submitted",passed=True,actual=True)])
        self.assertEqual(partial_checks(result,None,{"submitted":True}),(0,0))
        result.issues[0].update(passed=True,actual="answer")
        self.assertEqual(partial_checks(result,None,{"submitted":True}),(1,2))
        self.assertEqual(partial_checks(result,None,{"submitted":False}),(0,0))
        result.judge_error = None
        self.assertEqual(partial_checks(result,result,None),(0,0))

    def test_post_return_progress_requires_a_new_goal(self):
        def verdict(one, two, submitted):
            return SimpleNamespace(clean=True, judge_error=None, success=one and two and submitted, issues=[
                dict(field="answer_sheet.one", passed=one, actual="red", expected="red"),
                dict(field="answer_sheet.two", passed=two, actual="blue", expected="blue"),
                dict(field="answer_sheet.submitted", passed=submitted, actual=submitted)])
        final = verdict(True, True, True)
        self.assertFalse(advanced_goal(final, verdict(True, True, False)))
        self.assertTrue(advanced_goal(final, verdict(True, False, False)))
        partial = verdict(True, False, True)
        sheet = {"submitted": True}
        self.assertEqual(partial_checks(partial, verdict(True, False, False), sheet, v2=True), (0, 0))
        self.assertEqual(partial_checks(partial, verdict(False, False, False), sheet, v2=True), (1, 2))
