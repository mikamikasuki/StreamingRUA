import json
import unittest
from pathlib import Path

from measured import records
from revision import aggregate, evaluate

from examples import cases, switched


class Tests(unittest.TestCase):
    def test_history(self):
        data = list(cases())
        self.assertEqual(aggregate(data)["assignments"], 8)
        x = evaluate(data[0])
        a = x["immediate"]["updates"][-1]
        self.assertEqual((a["turn"], a["turn_delay_sim"]), ("reversal", 35))
        self.assertEqual(a["capture_to_usable_wall"], 46)
        b = x["defer"]["updates"][-1]
        self.assertEqual((b["turn"], b["restart_delay_sim"]), ("restart", 4))
        self.assertIsNone(b["turn_delay_sim"])
        self.assertTrue(b["eligible_at_cut"])
        self.assertFalse(b["applied_before_cut"])
        for r in data[1:5]:
            d = evaluate(r)["immediate"]["updates"][-1]
            self.assertFalse(d["usable"])
            self.assertFalse(d["correct"])
        bad = evaluate(data[5])["immediate"]
        self.assertFalse(bad["updates"][-1]["correct"])
        self.assertEqual(bad["score"], 0.25)
        self.assertTrue(evaluate(data[6])["immediate"]["updates"][-1]["correct"])
        final = evaluate(data[7])["immediate"]
        self.assertEqual(len(final["updates"]), 3)
        self.assertIsNone(final["score"])

    def test_invalid_transitions(self):
        for mod in [
            {"ack": "rejected"},
            {"ack_wall": 140},
            {"reply_wall": 141},
            {"status": "invalid"},
            {"answer": 0},
            {"eligible_sim": 130},
            {"reply_wall": float("nan")},
            {"reply_wall": -1},
        ]:
            r = switched()
            r["updates"][1].update(mod)
            with self.assertRaises(ValueError, msg=str(mod)):
                evaluate(r)
        for mod in [
            {"apply_sim": 125},
            {"motion_sim": 70},
            {"motor_sim": 150},
            {"permission_sim": 130},
            {"through_sim": 155},
            {"origin": None},
            {"velocity": [[125, 0], [161, 2]]},
        ]:
            r = switched()
            r["receivers"][0]["events"][1].update(mod)
            with self.assertRaises(ValueError, msg=str(mod)):
                evaluate(r)
        with self.assertRaises(ValueError):
            aggregate([switched(), switched()])

    def test_dispatch_censoring(self):
        row = json.loads(Path("synthetic.jsonl").read_text().splitlines()[0])
        first = row["receivers"][0]["events"][0]
        first.update(through_sim=125, motor_sim=127, motion_sim=132)
        with self.assertRaises(ValueError):
            evaluate(row)
        for end, breach in [(125, 126), (300, 127), (None, 127)]:
            for key in ("motor_sim", "motion_sim"):
                with self.subTest(horizon=end, field=key):
                    trial = switched()
                    ev = trial["receivers"][0]["events"][0]
                    if end is not None:
                        ev["through_sim"] = end
                    ev.pop("motion_sim")
                    ev.pop("motor_sim")
                    ev[key] = breach
                    with self.assertRaises(ValueError):
                        evaluate(trial)

    def test_dispatch_horizon_inclusive(self):
        row = switched()
        ev = row["receivers"][0]["events"][0]
        ev.update(through_sim=125, motor_sim=124, motion_sim=125)
        self.assertTrue(evaluate(row)["immediate"]["updates"][0]["motion_before_cut"])
        ev.update(through_sim=300, motion_sim=126)
        self.assertTrue(evaluate(row)["immediate"]["updates"][0]["motion_before_cut"])

    def test_censor_only_at_actual_dispatch(self):
        row = switched()
        # An ignored update at 80 ms does not censor the previous action.
        row["updates"].insert(
            1,
            dict(
                kind="keep",
                truth=-1,
                answer=None,
                status="missing",
                ack="missing",
                capture_sim=80,
                capture_wall=80,
            ),
        )
        for arm in row["receivers"]:
            arm["events"].insert(1, dict(permission_sim=80))
        first = row["receivers"][0]["events"][0]
        first.update(motor_sim=88, motion_sim=110)
        self.assertTrue(evaluate(row)["immediate"]["updates"][0]["motion_before_cut"])
        first["motion_sim"] = 132
        with self.assertRaises(ValueError):
            evaluate(row)

    def test_velocity_after_replacement(self):
        row = switched()
        ev = row["receivers"][0]["events"][0]
        ev.update(old=1, origin="external", velocity=[[40, 17], [127, -6]])
        with self.assertRaises(ValueError):
            evaluate(row)

    def test_censored(self):
        r = switched()
        ev = r["receivers"][0]["events"][1]
        for velocity, expected in [
            (None, "unmeasured"),
            ([[126, -1]], "censored_stopped"),
            ([[126, -2], [160, 1]], "censored_moving"),
            ([[126, 10]], "already_aligned"),
        ]:
            ev["velocity"] = velocity
            d = evaluate(r)["immediate"]["updates"][-1]
            self.assertEqual(d["turn"], expected)
            self.assertIsNone(d["turn_delay_sim"])

    def test_observed(self):
        rows = list(records())
        summary = aggregate(rows)
        self.assertEqual(summary["assignments"], 384)
        self.assertEqual(
            sum(g["receivers"]["now"]["counts"]["applied_before_cut"] for g in summary["groups"]),
            313,
        )
        self.assertEqual(
            sum(g["receivers"]["now"]["counts"]["motion_before_cut"] for g in summary["groups"]),
            308,
        )
        self.assertEqual(
            [g["receivers"]["now"]["score"] * 64 for g in summary["groups"]], [0, 0, 5, 57, 64, 64]
        )
        self.assertEqual([g["receivers"]["segment"]["score"] for g in summary["groups"]], [0] * 6)
        self.assertEqual(set(g["blocks"] for g in summary["groups"]), {32})

    def test_structure(self):
        # Exercise the small JSON Schema subset used in schema.json.
        schema = json.loads(Path("schema.json").read_text())

        def check(x, p):
            if "$ref" in p:
                return check(x, schema["$defs"][p["$ref"].split("/")[-1]])
            if "enum" in p:
                self.assertIn(x, p["enum"])
            if "const" in p:
                self.assertEqual(x, p["const"])
            if "type" in p:
                ts = p["type"] if isinstance(p["type"], list) else [p["type"]]
                self.assertIn(
                    {
                        type(None): "null",
                        list: "array",
                        dict: "object",
                        str: "string",
                        bool: "boolean",
                        int: "number",
                        float: "number",
                    }[type(x)],
                    ts,
                )
            if isinstance(x, dict):
                self.assertTrue(set(p.get("required", [])) <= set(x))
                for k, v in p["properties"].items():
                    if k in x:
                        check(x[k], v)
            if isinstance(x, list):
                self.assertTrue(p["minItems"] <= len(x) <= p.get("maxItems", len(x)))
                for i, v in enumerate(x):
                    check(v, p["items"] if "items" in p else p["prefixItems"][i])
            if isinstance(x, str):
                self.assertGreaterEqual(len(x), p.get("minLength", 0))
            if isinstance(x, (int, float)):
                self.assertGreaterEqual(x, p.get("minimum", -1e9))
                self.assertGreater(x, p.get("exclusiveMinimum", -1e9))

        for row in records():
            check(row, schema)
        for path in ["synthetic.jsonl"]:
            for row in map(json.loads, Path(path).read_text().splitlines()):
                check(row, schema)


if __name__ == "__main__":
    unittest.main()
