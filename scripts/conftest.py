"""
Shared pytest configuration. Registers the --data-path option used by
tests that can optionally run against a real corpus file instead of
built-in fallback text.
"""


def pytest_addoption(parser):
    parser.addoption("--data-path", action="store", default=None,
                      help="path to a validation text file; if omitted, tests use built-in fallback text")
