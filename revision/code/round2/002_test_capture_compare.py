import json
import unittest
from pathlib import Path
import capture_compare as c


class CaptureAudit(unittest.TestCase):
    def test_fixed_instrument(self):
        plan = c.prepare()
        self.assertEqual(plan, json.loads((c.HERE/"request_plan.json").read_text(encoding="utf-8")))
        self.assertEqual(plan["requested_slots"], 6)
        self.assertFalse(plan["retry_failed_or_invalid_slots"])
        control = plan["variants"]["control"]
        change = plan["variants"]["necessity"]
        first = control["body"]["messages"][1]["content"].replace(control["expected_output_prompt_hash"], "<HASH>")
        second = change["body"]["messages"][1]["content"].replace(change["expected_output_prompt_hash"], "<HASH>")
        self.assertEqual(second, first + "\n\n" + c.ADDITION + "\n")

    def test_all_slots_and_raw_projection(self):
        report = json.loads((c.HERE/"analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(report["complete"])
        self.assertEqual({s["id"] for s in report["slots"]},
                         {f"{arm}_{n}" for arm in ("control","necessity") for n in (1,2,3)})
        for slot in report["slots"]:
            for path in slot["archived_inputs"]:
                self.assertTrue((c.HERE/path).is_file())
            if not slot["eligible"]:
                continue
            edges = slot["parsed_prior"]["edge_priors"]
            active = [e for e in edges if e["prior_probability"] > .5]
            hard = [e for e in active if e["edge_type"] == "hard_prerequisite"]
            self.assertEqual(slot["active_edges"], len(active))
            self.assertEqual(slot["hard_only_active_edges"], len(hard))
            self.assertEqual(len(slot["raw_vs_hard_only_symmetric_difference"]), len(active)-len(hard))


if __name__ == "__main__":
    unittest.main()
