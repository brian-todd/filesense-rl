# Shared by the Lambda scripts (sourced). Output settings for logs that get piped and
# tailed: Python prints at once, no progress bars (stages print their own progress).
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1

# Each line of stdin with the date and time in front. A line that redraws itself with
# carriage returns (a progress bar) keeps only its final state.
stamp() {
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    printf '%(%Y-%m-%d %H:%M:%S)T %s\n' -1 "${line##*$'\r'}"
  done
}

say() { echo "$@" | stamp; }
