#!/bin/zsh
set -u

script_directory=${0:A:h}
python_executable="${script_directory}/../../.venv/bin/python"

if [[ ! -x "${python_executable}" ]]; then
    echo "Python環境が見つかりません: ${python_executable}"
    echo "Enterキーを押すと終了します。"
    read
    exit 1
fi

exec "${python_executable}" "${script_directory}/server.py" "$@"

