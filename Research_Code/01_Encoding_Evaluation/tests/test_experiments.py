import unittest

from encoding_eval import ObjectRelabeling
from encoding_eval.experiments import (
    enumeration_path_optimum,
    exact_optimum,
    generate_instance,
    run_direct,
    run_cma,
)


class ObjectiveAndExactSolverTests(unittest.TestCase):
    def test_ktsp_dynamic_program_against_exhaustive_enumeration(self):
        for n in range(1, 9):
            instance = generate_instance("ktsp", n, 900 + n)
            for k in sorted({1, max(1, n // 2), n}):
                with self.subTest(n=n, k=k):
                    dp_value, dp_witness = exact_optimum(instance, k)
                    enum_value, enum_witness = enumeration_path_optimum(instance, k)
                    self.assertAlmostEqual(dp_value, enum_value, places=14)
                    self.assertAlmostEqual(instance.objective(dp_witness), enum_value, places=14)
                    self.assertEqual(set(dp_witness), set(enum_witness))
    def test_path_singleton_uses_full_node_value(self):
        instance = generate_instance("path", 8, 702)
        for item in range(instance.n):
            with self.subTest(item=item):
                self.assertEqual(instance.objective((item,)), instance.node_values[item])

    def test_path_dynamic_program_against_full_enumeration_through_n8(self):
        for n in range(1, 9):
            instance = generate_instance("path", n, 700 + n)
            for k in range(1, n + 1):
                with self.subTest(n=n, k=k):
                    dp_value, dp_witness = exact_optimum(instance, k)
                    enum_value, enum_witness = enumeration_path_optimum(instance, k)
                    self.assertAlmostEqual(dp_value, enum_value, places=14)
                    self.assertAlmostEqual(instance.objective(dp_witness), enum_value, places=14)
                    self.assertEqual(dp_witness, enum_witness)

    def test_every_objective_is_preserved_by_consistent_relabeling(self):
        for family in ("subset", "order", "path", "ktsp"):
            instance = generate_instance(family, 8, 88)
            relabeling = ObjectRelabeling((5, 0, 7, 2, 4, 1, 6, 3))
            relabeled = instance.relabeled(relabeling)
            old_candidate = (7, 1, 5, 2)
            new_candidate = relabeling.candidate_to_new(old_candidate)
            with self.subTest(family=family):
                self.assertAlmostEqual(instance.objective(old_candidate),
                                       relabeled.objective(new_candidate), places=15)

    def test_control_optima_have_valid_witnesses(self):
        for family in ("subset", "order"):
            instance = generate_instance(family, 8, 19)
            for k in (2, 4, 8):
                value, witness = exact_optimum(instance, k)
                with self.subTest(family=family, k=k):
                    self.assertAlmostEqual(instance.objective(witness), value, places=15)
                    if family == "order":
                        self.assertEqual(value, 0.0)

    def test_direct_singleton_boundary_reevaluates_only_feasible_state(self):
        instance = generate_instance("subset", 1, 77)
        result, trace = run_direct(instance, 1, ObjectRelabeling((0,)), (0,),
                                   budget=5, seed=0, label_id=0,
                                   trace_points=(1, 5))
        self.assertEqual(result["objective_calls"], 5)
        self.assertEqual(result["unique_tuples"], 1)
        self.assertEqual(result["best_physical_tuple"], (0,))
        self.assertEqual([row["calls"] for row in trace], [1, 5])

    def test_reflected_cma_counts_raw_draws_without_rejection(self):
        instance = generate_instance("path", 4, 71)
        result, _trace = run_cma(
            "lex_cma", instance, 2, ObjectRelabeling(tuple(range(4))), (0, 1),
            sigma0=0.25, budget=25, seed=0, label_id=0,
            trace_points=(1, 25), boundary_policy="reflection")
        self.assertEqual(result["objective_calls"], 25)
        self.assertEqual(result["attempted_draws"], 25)
        self.assertEqual(result["rejected_draws"], 0)
        self.assertEqual(result["boundary_policy"], "reflection")


if __name__ == "__main__":
    unittest.main()
