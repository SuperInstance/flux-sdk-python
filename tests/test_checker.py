"""Tests for flux-sdk-python: FluxChecker and FluxProgram."""

import struct
import pytest
from flux.checker import FluxChecker, FluxProgram
from flux.guard_parser import parse_guard, constraints_to_tuples, GuardConstraint


class TestFluxCheckerBasic:
    """Single-value constraint checking."""

    def test_check_in_range(self):
        assert FluxChecker.check(5, 0, 10) is True

    def test_check_at_bounds(self):
        assert FluxChecker.check(0, 0, 10) is True
        assert FluxChecker.check(10, 0, 10) is True

    def test_check_below(self):
        assert FluxChecker.check(-1, 0, 10) is False

    def test_check_above(self):
        assert FluxChecker.check(11, 0, 10) is False

    def test_check_equal_bounds(self):
        assert FluxChecker.check(5, 5, 5) is True
        assert FluxChecker.check(4, 5, 5) is False


class TestCheckAll:
    """All-constraints must be satisfied."""

    def test_all_pass(self):
        assert FluxChecker.check_all(5, [(0, 10), (3, 7)]) is True

    def test_one_fails(self):
        assert FluxChecker.check_all(2, [(0, 10), (3, 7)]) is False

    def test_empty_constraints(self):
        assert FluxChecker.check_all(5, []) is True

    def test_single_constraint(self):
        assert FluxChecker.check_all(5, [(0, 10)]) is True


class TestCheckAny:
    """At least one constraint must be satisfied."""

    def test_none_pass(self):
        assert FluxChecker.check_any(15, [(0, 5), (6, 10)]) is False

    def test_one_passes(self):
        assert FluxChecker.check_any(3, [(0, 2), (4, 10)]) is False
        assert FluxChecker.check_any(3, [(0, 5), (4, 10)]) is True

    def test_all_pass(self):
        assert FluxChecker.check_any(5, [(0, 10), (3, 7)]) is True

    def test_empty_constraints(self):
        assert FluxChecker.check_any(5, []) is False


class TestGuardParser:
    """GUARD constraint syntax parsing."""

    def test_single_constraint(self):
        source = 'constraint temp with priority HIGH { t in [0, 100]; }'
        result = parse_guard(source)
        assert len(result) == 1
        c = result[0]
        assert c.name == "temp"
        assert c.lo == 0
        assert c.hi == 100
        assert c.priority == "HIGH"
        assert c.variable == "t"

    def test_multiple_constraints(self):
        source = """
        constraint a with priority LOW { x in [-10, 10]; }
        constraint b with priority HIGH { y in [0, 255]; }
        """
        result = parse_guard(source)
        assert len(result) == 2
        assert result[0].name == "a"
        assert result[1].name == "b"

    def test_negative_bounds(self):
        source = 'constraint neg with priority MED { v in [-50, -10]; }'
        result = parse_guard(source)
        assert result[0].lo == -50
        assert result[0].hi == -10

    def test_no_constraints_raises(self):
        with pytest.raises(ValueError, match="No valid GUARD"):
            parse_guard("nothing here")

    def test_constraints_to_tuples(self):
        source = 'constraint x with priority P { v in [1, 5]; }'
        result = parse_guard(source)
        tuples = constraints_to_tuples(result)
        assert tuples == [("x", 1, 5, "P")]


class TestFluxProgram:
    """Compiled program creation and structure."""

    def test_compile_single(self):
        source = 'constraint c1 with priority HIGH { x in [0, 10]; }'
        prog = FluxChecker.compile(source)
        assert isinstance(prog, FluxProgram)
        assert prog.source == source
        assert len(prog.bytecode) == 8  # one pair of int32

    def test_compile_multiple(self):
        source = """
        constraint a with priority A { x in [0, 10]; }
        constraint b with priority B { y in [-5, 5]; }
        """
        prog = FluxChecker.compile(source)
        assert len(prog.bytecode) == 16  # two pairs

    def test_bytecode_values(self):
        source = 'constraint c with priority P { v in [10, 20]; }'
        prog = FluxChecker.compile(source)
        lo, hi = struct.unpack_from("<ii", prog.bytecode)
        assert lo == 10
        assert hi == 20

    def test_compiled_at_timestamp(self):
        source = 'constraint c with priority P { v in [0, 1]; }'
        prog = FluxChecker.compile(source)
        assert prog.compiled_at is not None


class TestBatchCheck:
    """Batch validation against compiled programs."""

    def test_all_pass(self):
        fc = FluxChecker(use_gpu=False)
        source = 'constraint c with priority P { v in [0, 10]; }'
        prog = FluxChecker.compile(source)
        result = fc.batch_check([0, 5, 10], prog)
        assert result == [True, True, True]

    def test_some_fail(self):
        fc = FluxChecker(use_gpu=False)
        source = 'constraint c with priority P { v in [0, 10]; }'
        prog = FluxChecker.compile(source)
        result = fc.batch_check([-1, 5, 11], prog)
        assert result == [False, True, False]

    def test_empty_values(self):
        fc = FluxChecker(use_gpu=False)
        source = 'constraint c with priority P { v in [0, 10]; }'
        prog = FluxChecker.compile(source)
        result = fc.batch_check([], prog)
        assert result == []

    def test_multiple_constraints(self):
        fc = FluxChecker(use_gpu=False)
        source = """
        constraint a with priority A { x in [0, 10]; }
        constraint b with priority B { x in [5, 15]; }
        """
        prog = FluxChecker.compile(source)
        result = fc.batch_check([3, 7, 12], prog)
        # 3: in [0,10] but not [5,15] → False
        # 7: in both → True
        # 12: in [5,15] but not [0,10] → False
        assert result == [False, True, False]


class TestModuleMetadata:
    """Package-level checks."""

    def test_version(self):
        import flux
        assert flux.__version__ == "0.3.0"

    def test_exports(self):
        import flux
        assert "FluxChecker" in flux.__all__
        assert "FluxProgram" in flux.__all__
