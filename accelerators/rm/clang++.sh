#!/usr/bin/env bash
# Match the tested Linux core. Do not let another C++ runtime in the process
# override the standard library used for model compilation and simulation.
set -eu
compiler=clang++-20
flags=(--no-default-config -stdlib=libc++)
for arg in "$@"; do
    case "$arg" in
        -c|-E|-M|-MM|-S|-fsyntax-only|-###|--version|-dumpmachine|-dumpversion|-print-*)
            exec "$compiler" "${flags[@]}" "$@" ;;
    esac
done
lib=$("$compiler" -print-resource-dir)/../..
exec "$compiler" "${flags[@]}" "$@" -nostdlib++ \
    -Wl,--exclude-libs,libc++.a:libc++abi.a:libunwind.a -Wl,--start-group \
    "$lib/libc++.a" "$lib/libc++abi.a" "$lib/libunwind.a" -Wl,--end-group -lm -ldl
