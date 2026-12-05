#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Private-path guard for pushed ranges.
#
# Refuses a push whose commits carry private coordination or agent files. It
# reads every commit of the pushed range, not only the tip: a file that one
# commit adds and a later commit deletes is still published by the push. It
# also reads the full tree of each pushed tip, so a private file that is
# already tracked is refused as well.
#
# Refused paths:
#   * any path that is, or lies inside, a .coordination, .handovers,
#     session_logs, 04_ARCANE_SAPIENCE, agentic-shared, agentic_project_memory,
#     .claude, .codex or .gemini directory, or docs/internal, at any depth and in any
#     letter case; the last segment counts too, so a symlink or a submodule
#     with such a name is refused like the directory;
#   * agent instruction files: AGENTS.md, CLAUDE.md, CODEX.md, GEMINI.md,
#     GROK.md and KIMI.md, in any letter case at any depth; *_RULES.md and
#     *_INSTRUCTIONS.md at any depth when the name is written in capitals, as
#     agent rule files are (SHARED_RULES.md), and in any letter case at the
#     repository root; a lower-case document such as
#     docs/tutorials/28_learning_rules.md is an ordinary page and is allowed;
#   * coordination records: a name that starts with ACK_, AUDIT_INDEX_,
#     BACKLOG_, BROADCAST_, CROSSCHECK_, DECISION_, HANDOVER_, NOTE_, NOTICE_,
#     PICKUP_, READBACK_, REPLY_, REQUEST_, RESPONSE_, RETURN_, REVIEW_,
#     ROUTING_, RULING_, SESSION_, SIGN_OFF_ or SUPERSESSION_ and carries a
#     date and time (YYYY-MM-DDTHHMM or YYYYMMDDTHHMM, any precision after);
#   * session logs: a lower-case agent label, an underscore, then a date and
#     time in either form, as in <agent>_<YYYY-MM-DD>T<HHMM...>_* or
#     <agent>_<YYYYMMDD>T<HHMM...>_*.
#
# Usage:
#   check_push_private_paths.sh pre-push REMOTE [URL]   (pushed refs on stdin)
#   check_push_private_paths.sh check [--range REVS]... [--tree REV]...
#   check_push_private_paths.sh classify PATH...
#
# Exit status: 0 nothing refused, 1 a path refused, 2 git or the arguments
# failed. The guard never passes on an error.

set -euo pipefail
export LC_ALL=C

declare -a COMMITS=() TREES=() REFUSALS=()
# Bash 3.2 (the macOS /bin/bash) has no associative arrays: commits are then
# remembered in a newline-separated list instead.
if ((BASH_VERSINFO[0] >= 4)); then
    declare -A SEEN_COMMIT=()
fi
SEEN_COMMIT_LIST=$'\n'
RULE=""
LISTING=""
LOWERED=""
# The temporary listing files are removed on every exit path.
trap 'rm -f "${LISTING:-}" "${LOWERED:-}"' EXIT

# Report why the push cannot be checked and exit 2: the guard never passes on an error.
fail() {
    printf 'private-path guard: cannot check the push: %s\n' "$1" >&2
    exit 2
}

# Print ARG in ASCII lower case (LC_ALL=C); portable to Bash 3.2.
lower_case() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

# Set RULE to the reason PATH is refused, or to the empty string. LOWER is PATH in
# ASCII lower case, so that every comparison ignores letter case.
rule_for() {
    local path=$1 lower=$2 name lowered_name rest segment previous=""
    RULE=""
    name=${path##*/}
    lowered_name=${lower##*/}
    # Every segment counts, the last one too: git lists a symlink or a
    # submodule as a leaf path, so `.coordination` itself must be refused.
    rest=$lower
    while [[ -n $rest ]]; do
        segment=${rest%%/*}
        if [[ $rest == */* ]]; then
            rest=${rest#*/}
        else
            rest=""
        fi
        case $segment in
            .coordination | .handovers | session_logs | 04_arcane_sapience | agentic-shared | agentic_project_memory | .claude | .codex | .gemini)
                RULE="inside a private '$segment' directory"
                return 0
                ;;
        esac
        if [[ $previous == docs && $segment == internal ]]; then
            RULE="inside a private 'docs/internal' directory"
            return 0
        fi
        previous=$segment
    done
    case $lowered_name in
        agents.md | claude.md | codex.md | gemini.md | grok.md | kimi.md)
            RULE="an agent instruction or rules file"
            return 0
            ;;
        *_rules.md | *_instructions.md)
            local stem=${name%.*}
            # Written in capitals: the stem has no lower-case ASCII letter.
            if [[ $path != */* || $stem != *[a-z]* ]]; then
                RULE="an agent instruction or rules file"
                return 0
            fi
            ;;
    esac
    local record='^(ACK|AUDIT_INDEX|BACKLOG|BROADCAST|CROSSCHECK|DECISION|HANDOVER|NOTE|NOTICE|PICKUP|READBACK|REPLY|REQUEST|RESPONSE|RETURN|REVIEW|ROUTING|RULING|SESSION|SIGN_OFF|SUPERSESSION)_(.*[^0-9])?[0-9]{4}-?[0-9]{2}-?[0-9]{2}T[0-9]{4}'
    local session='^[a-z][a-z0-9-]*_[0-9]{4}-?[0-9]{2}-?[0-9]{2}T[0-9]{4}'
    if [[ $name =~ $record || $name =~ $session ]]; then
        RULE="named like a coordination record or session log"
    fi
    return 0
}

# Append the commits that git rev-list selects, oldest first, without repeats.
add_commits() {
    local listed commit
    listed=$(git rev-list --reverse "$@" </dev/null) || fail "git rev-list $* failed"
    for commit in $listed; do
        if ((BASH_VERSINFO[0] >= 4)); then
            [[ -n ${SEEN_COMMIT[$commit]:-} ]] && continue
            SEEN_COMMIT[$commit]=1
        else
            case $SEEN_COMMIT_LIST in
                *$'\n'"$commit"$'\n'*) continue ;;
            esac
            SEEN_COMMIT_LIST+="$commit"$'\n'
        fi
        COMMITS+=("$commit")
    done
}

# Read NUL-separated paths from FILE and record every refused one for WHERE. The
# whole listing is lowered once; Bash 3.2 lists a path that a merge brings in from
# two parents twice instead of skipping the repeat.
refuse_from() {
    local where=$1 file=$2 path lower
    tr '[:upper:]' '[:lower:]' <"$file" >"$LOWERED" || fail "cannot lower the path listing"
    if ((BASH_VERSINFO[0] >= 4)); then
        local -A seen=()
    fi
    while IFS= read -r -d '' path <&3 && IFS= read -r -d '' lower <&4; do
        if ((BASH_VERSINFO[0] >= 4)); then
            [[ -n ${seen[$path]:-} ]] && continue
            seen[$path]=1
        fi
        rule_for "$path" "$lower"
        if [[ -n $RULE ]]; then
            REFUSALS+=("  $where: $path — $RULE")
        fi
    done 3<"$file" 4<"$LOWERED"
}

# Record every refused path of each selected commit and of each pushed tree.
scan() {
    local commit tree
    LISTING=$(mktemp) || fail "cannot create a temporary file"
    LOWERED=$(mktemp) || fail "cannot create a temporary file"
    for commit in ${COMMITS[@]+"${COMMITS[@]}"}; do
        # -m compares a merge with each parent, so content that a merge brings in
        # is read too; --diff-filter=d drops deletions, which the guard welcomes.
        git diff-tree -r -z -m --root --no-commit-id --name-only --no-renames \
            --diff-filter=d "$commit" </dev/null >"$LISTING" ||
            fail "git diff-tree $commit failed"
        refuse_from "commit ${commit:0:12}" "$LISTING"
    done
    for tree in ${TREES[@]+"${TREES[@]}"}; do
        git ls-tree -r -z --name-only --full-tree "$tree" </dev/null >"$LISTING" ||
            fail "git ls-tree $tree failed"
        refuse_from "tree of ${tree:0:12}" "$LISTING"
    done
}

# Select the commits and trees of the refs git passes on standard input for REMOTE.
read_pre_push_input() {
    local remote=$1 local_ref local_oid remote_ref remote_oid extra
    local oid='^([0-9a-f]{40}|[0-9a-f]{64})$'
    while IFS=' ' read -r local_ref local_oid remote_ref remote_oid extra || [[ -n ${local_ref:-} ]]; do
        # A CRLF line ending (Git for Windows, or a text-mode writer that turns
        # every newline into CRLF, so one CRLF arrives as CR CR LF) leaves
        # carriage returns on the last field; no reference or object name has one.
        if [[ -n $extra ]]; then
            extra=${extra%%$'\r'*}
        else
            remote_oid=${remote_oid%%$'\r'*}
        fi
        if [[ -z $local_ref && -z $local_oid ]]; then
            continue
        fi
        if [[ -n $extra || -z $remote_ref || ! $local_oid =~ $oid || ! $remote_oid =~ $oid ]]; then
            fail "malformed pre-push input line"
        fi
        if [[ $local_oid =~ ^0+$ ]]; then
            continue # a deletion publishes nothing
        fi
        TREES+=("$local_oid")
        if [[ ! $remote_oid =~ ^0+$ ]] && git cat-file -e "$remote_oid^{commit}" </dev/null 2>/dev/null; then
            add_commits "$remote_oid..$local_oid"
        else
            # A new ref, or a remote tip this clone has not fetched: read every
            # commit that no remote-tracking ref of this remote already holds.
            add_commits "$local_oid" --not "--remotes=$remote"
        fi
    done
}

# List every refusal and exit 1, or confirm the clean commits and trees and exit 0.
report_and_exit() {
    if ((${#REFUSALS[@]} > 0)); then
        printf 'private-path guard: push refused.\n' >&2
        printf '%s\n' "${REFUSALS[@]}" >&2
        printf '%s\n' "Remove the path from every listed commit (rewrite the unpushed commits) before pushing. Private coordination and agent files never leave this machine." >&2
        exit 1
    fi
    printf 'private-path guard: %d commit(s) and %d tree(s) clean\n' "${#COMMITS[@]}" "${#TREES[@]}" >&2
    exit 0
}

# Dispatch the pre-push, check and classify commands; any other argument exits 2.
main() {
    local command=${1:-}
    shift || true
    case $command in
        pre-push)
            [[ $# -ge 1 && -n $1 ]] || fail "pre-push needs the remote name git passes"
            read_pre_push_input "$1"
            ;;
        check)
            local ranges=0
            while [[ $# -gt 0 ]]; do
                case $1 in
                    --range)
                        [[ $# -ge 2 && -n $2 ]] || fail "--range needs a value"
                        add_commits "$2"
                        ranges=$((ranges + 1))
                        shift 2
                        ;;
                    --tree)
                        [[ $# -ge 2 && -n $2 ]] || fail "--tree needs a value"
                        TREES+=("$2")
                        shift 2
                        ;;
                    *)
                        fail "unknown argument: $1"
                        ;;
                esac
            done
            ((ranges > 0 || ${#TREES[@]} > 0)) || fail "give at least one --range or --tree"
            ;;
        classify)
            local path
            for path in "$@"; do
                rule_for "$path" "$(lower_case "$path")"
                if [[ -n $RULE ]]; then
                    printf 'refused\t%s\t%s\n' "$path" "$RULE"
                else
                    printf 'allowed\t%s\n' "$path"
                fi
            done
            exit 0
            ;;
        *)
            fail "usage: check_push_private_paths.sh pre-push REMOTE [URL] | check [--range REVS]... [--tree REV]... | classify PATH..."
            ;;
    esac
    scan
    report_and_exit
}

main "$@"
