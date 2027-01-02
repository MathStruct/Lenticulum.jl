from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import support_matrix

# A factor with a recorded failure and a skipped row for the same backend, one with a skipped row, a skip in a
# loop over types, and one whose captured data change.
FIXTURE = '''
const BROKEN = Dict{String,Tuple}(
    "factor_message/Both" => ("Mooncake",),
    "local_free_energy/Both" => ("Enzyme", "Mooncake"),
)
const MUTATES = Dict{String,Tuple}(
    "factor_message/Changes" => ("Enzyme",),
)
skipped = row == "factor_message/Both" ? ("Enzyme",) : ()
check_gradient("factor_message/Both", f, p)
check_gradient("local_free_energy/Both", f, p)
check_gradient("factor_message/Changes", f, p)
check_gradient("factor_message/Skips", f, p)
skip_row("local_free_energy/Skips")
for T in (Looped,)
    skip_row("energy/$(nameof(T))")
end
'''


class DerivativeTableTests(unittest.TestCase):
    def table(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            for package, body in (("Lenticulum", text), ("Mycelium", "")):
                test = Path(tmp) / f"lib/{package}.jl/test"
                test.mkdir(parents=True)
                (test / "ad_matrix.jl").write_text(body)
            with patch.object(support_matrix, "ROOT", Path(tmp)):
                lines = support_matrix.derivative_table().splitlines()[2:]
        rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
        return {r[0].strip("`"): dict(zip(support_matrix.BACKENDS, r[1:-1])) for r in rows}

    def test_a_skipped_row_does_not_pass(self):
        table = self.table(FIXTURE)
        for backend in support_matrix.BACKENDS:
            self.assertEqual(table["Skips"][backend], "not run: free energy; passes: message")
            self.assertEqual(table["Looped"][backend], "not run: energy")

    def test_a_recorded_failure_stays_beside_a_skipped_row(self):
        row = self.table(FIXTURE)["Both"]
        self.assertEqual(row["Enzyme"], "fails: free energy; not run: message")
        self.assertEqual(row["Mooncake"], "fails: message, free energy")
        self.assertEqual(row["Zygote"], "passes: message, free energy")

    def test_changed_captured_data(self):
        self.assertEqual(self.table(FIXTURE)["Changes"]["Enzyme"], "passes but changes captured data: message")

    def test_an_unread_row_name_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "other"):
            self.table('check_gradient("factor_message/$other", f, p)')


if __name__ == "__main__":
    unittest.main()
