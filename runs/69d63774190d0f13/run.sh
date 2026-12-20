#!/usr/bin/env bash
set -euo pipefail
D=runs/69d63774190d0f13
job(){ bash "$D/job.sh" "$@"; }
gpu(){ job gpu "$@"; }
cpu(){ job cpu "$@"; }
case ${1:-report} in
    all)
        gpu train pilot
        gpu train dev
        cpu predict dev
        gpu arms dev 131072 0
        cpu measure dev 131072 0
        cpu recount dev 131072 0 4
        gpu audit dev
        gpu train base
        gpu audit held
        for age in 131072 65536; do
            cpu predict run "$age"
            for rep in 0 1; do
                [[ $age == 65536 && $rep == 1 ]] && continue
                gpu arms main "$age" "$rep"
                cpu measure main "$age" "$rep"
                cpu recount main "$age" "$rep" 192
                if [[ $age == 131072 ]]; then
                    gpu arms bad "$age" "$rep"
                    cpu measure bad "$age" "$rep"
                    cpu recount bad "$age" "$rep" 192
                fi
                cpu pack "$age" "$rep"
            done
        done
        gpu history
        gpu derivative dev
        gpu clock lock
        gpu derivative audit
        gpu stresscheck dev
        gpu stresscheck audit
        gpu coupled pilot
        gpu coupled lock
        for rep in 0 1; do
            gpu clock run "$rep"
            cpu transition recount "$rep"
            cpu transition pack "$rep"
            gpu stress "$rep"
            cpu bad score "$rep"
            cpu bad pack "$rep"
            gpu coupled live "$rep"
            cpu coupling score "$rep"
            cpu coupling pack "$rep"
        done
        gpu late pilot
        for ((k=0;k<2;k++)); do
            gpu late train "$k"
            cpu late tally "$k"
        done
        cpu late pack 2
        gpu late_check
        ;;
    check)
        cpu verify
        ;;
    report) ;;
    *) echo "Usage: bash $D/run.sh [report|check|all]"; exit 2 ;;
esac
cpu summary
