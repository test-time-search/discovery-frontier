validate_token_env_file() {
    local dotenv_path="$1"
    local raw_line line key
    local line_no=0

    while IFS= read -r raw_line || [ -n "$raw_line" ]; do
        line_no=$((line_no + 1))
        line="${raw_line%$'\r'}"

        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"

        if [ -z "$line" ] || [[ "$line" == \#* ]]; then
            continue
        fi

        if [[ "$line" == export\ * ]]; then
            line="${line#export }"
        fi

        if [[ "$line" != *=* ]]; then
            echo "ERROR: Invalid .env syntax at line $line_no"
            exit 1
        fi

        key="${line%%=*}"
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"

        case "$key" in
            WANDB_API_KEY|HUGGINGFACE_HUB_TOKEN)
                ;;
            *)
                echo "ERROR: Unsupported key in .env at line $line_no: $key"
                echo "Strict mode requires .env to be token-only. Move this key into YAML config."
                exit 1
                ;;
        esac
    done < "$dotenv_path"
}

load_token_env_file() {
    local dotenv_path="$1"
    local had_xtrace=0

    if [ -f "$dotenv_path" ]; then
        case "$-" in
            *x*)
                had_xtrace=1
                set +x
                ;;
        esac
        validate_token_env_file "$dotenv_path"
        set -a
        # shellcheck disable=SC1090
        source "$dotenv_path"
        set +a
        if [ "$had_xtrace" -eq 1 ]; then
            set -x
        fi
    fi
}

run_secret_command() {
    local had_xtrace=0
    local status=0

    case "$-" in
        *x*)
            had_xtrace=1
            set +x
            ;;
    esac

    "$@" || status=$?

    if [ "$had_xtrace" -eq 1 ]; then
        set -x
    fi

    return "$status"
}
