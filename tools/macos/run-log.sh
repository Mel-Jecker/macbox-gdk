#!/bin/sh
# Run embedded Python with the shared MacBox log parser prepended to stdin.
run_log_python() {
    {
        cat <<'RUN_LOG_PYTHON'
"""Shared parsing for MacBox's plain or ANSI-coloured run logs."""

import re


ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")
NUMBER_FIELD = re.compile(r"\b(\w+)=(\d+(?:\.\d+)?)(?=$|[\s)])")


def log_lines(stream):
    for raw in stream:
        yield ANSI_STYLE.sub("", raw).strip()


def number_fields(line):
    return {
        key: float(value) if "." in value else int(value)
        for key, value in NUMBER_FIELD.findall(line)
    }


RUN_LOG_PYTHON
        cat
    } | python3 - "$@"
}
