"""Unit tests for tools/sketch_math.py."""

import unittest

import sketch_math


class SketchMathTests(unittest.TestCase):
    def test_all_examples_render_cleanly_and_deterministically(self):
        for kind in sketch_math.MATH_TYPES:
            spec = sketch_math.EXAMPLES[kind]
            svg1, errs1 = sketch_math.render_spec(spec)
            svg2, errs2 = sketch_math.render_spec(spec)
            self.assertEqual(errs1, [], f"{kind} had lint errors: {errs1}")
            self.assertEqual(errs2, [])
            self.assertEqual(svg1, svg2, f"{kind} output must be byte-deterministic")
            self.assertIn("#FCFBF7", svg1)
            self.assertNotIn("<foreignObject", svg1)
            self.assertNotIn("<script", svg1)

    def test_heatmap_gridworld_mode(self):
        spec = {
            "type": "math_matrix",
            "mode": "heatmap",
            "badge": "MATH-17",
            "title": "最优状态值随到目标距离按折现因子 γ = 0.9 衰减",
            "subtitle": "3×3 Grid World 最优策略与状态值示意",
            "row_labels": ["r0", "r1", "r2"],
            "col_labels": ["c0", "c1", "c2"],
            "values": [[7.29, 8.1, 9.0], [8.1, 9.0, 10.0], [7.29, 8.1, 9.0]],
            "marks": [["→", "→", "↓"], ["→", "→", "★"], ["↑", "↑", "↑"]],
            "cell_tones": [
                [None, None, None],
                [None, "red", "green"],
                [None, None, None],
            ],
            "note": {
                "title": "Bellman 直观",
                "lines": ["远离目标每多走一步，价值乘以 γ = 0.9。"],
            },
        }
        svg, errs = sketch_math.render_spec(spec)
        self.assertEqual(errs, [], f"heatmap lint errors: {errs}")
        self.assertIn("★", svg)

    def test_unknown_type_fails(self):
        svg, errs = sketch_math.render_spec({"type": "not_a_type", "title": "x"})
        self.assertEqual(svg, "")
        self.assertTrue(errs)


if __name__ == "__main__":
    unittest.main()
