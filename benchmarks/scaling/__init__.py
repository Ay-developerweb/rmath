"""Vector / Array scaling benchmark framework."""
from .backend import Backend, get_all_backends
from .registry import OpSpec, discover_ops
from .runner import run_benchmark, BenchGroup, BenchResult, SIZE_TIERS
from .html_report import generate_html
